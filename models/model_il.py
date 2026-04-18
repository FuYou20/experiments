import torch.nn as nn
import torch
import torch.nn.functional as F
import math
from .conch import tokenize, get_tokenizer
import numpy as np
from utils import  get_loss_function
def build_2d_sincos_position_embedding(coords, embed_dim=512, temperature=10000.):
    """
    根据输入的 2D 坐标生成绝对的正余弦位置编码。
    【修复 2.1】：引入全局最大跨度等比例缩放，严格保持病理切片物理微环境的各向同性。
    
    参数:
    - coords: [N, 2] 形状的物理坐标
    - embed_dim: 特征维度 (必须能被 4 整除，比如 512)
    返回:
    - pe: [N, embed_dim] 形状的位置编码向量
    """
    assert embed_dim % 4 == 0, "特征维度必须能被 4 整除"
    
    # 1. 计算当前切片物理坐标的边界
    coords_min = coords.min(dim=0, keepdim=True)[0]
    coords_max = coords.max(dim=0, keepdim=True)[0]
    
    # 🟢 核心修复：计算 X 和 Y 方向上的最大物理跨度，作为全局统一的缩放尺
    max_range = (coords_max - coords_min).max() 
    
    # 2. 等比例归一化
    coords_norm = (coords - coords_min) / (max_range + 1e-5) 
    coords_norm = coords_norm * 2 * math.pi # 映射到 [0, 2π]
    
    x, y = coords_norm[:, 0], coords_norm[:, 1]
    
    # 3. 生成频率项
    dim_t = torch.arange(embed_dim // 4, dtype=torch.float32, device=coords.device)
    dim_t = temperature ** (2 * dim_t / (embed_dim // 2))
    
    # 4. 计算正余弦
    pos_x = x.unsqueeze(1) / dim_t
    pos_y = y.unsqueeze(1) / dim_t
    
    pos_x = torch.stack((pos_x.sin(), pos_x.cos()), dim=2).flatten(1) # [N, embed_dim // 2]
    pos_y = torch.stack((pos_y.sin(), pos_y.cos()), dim=2).flatten(1) # [N, embed_dim // 2]
    
    # 5. 拼接 x 和 y 的编码
    pe = torch.cat((pos_x, pos_y), dim=1) # [N, embed_dim]
    return pe


def get_top_indices_around_prototypes_plan_b(X_tensor, prototypes, top_percent_array, coords=None, spatial_weight=0.2, tau=1.0):
    """
    方案 B++ (Gumbel-Softmax 增强版)：互斥分配 + 独立 Top-K + 物理约束 + Max-Mean去噪 + 🌟梯度导通
    """
    if X_tensor.dim() > 2:
        X_tensor = X_tensor.reshape(X_tensor.shape[0], -1)
        
    N, D = X_tensor.shape
    K, D_p = prototypes.shape
    
    # 1. 动态处理和校验 top_percent_array
    if isinstance(top_percent_array, (list, tuple)):
        top_percent_array = torch.tensor(top_percent_array, device=X_tensor.device)
    elif isinstance(top_percent_array, np.ndarray):
        top_percent_array = torch.from_numpy(top_percent_array).to(X_tensor.device)
        
    top_percent_array = top_percent_array.view(-1) 
    
    # 坐标归一化
    if coords is not None:
        coords = coords.float()
        c_min = coords.min(dim=0, keepdim=True)[0]
        c_max = coords.max(dim=0, keepdim=True)[0]
        coords_norm = (coords - c_min) / (c_max - c_min + 1e-8) 
    
    # 2. 计算原始语义特征相似度
    X_normalized = F.normalize(X_tensor, p=2, dim=-1)
    prototypes_normalized = F.normalize(prototypes, p=2, dim=-1)
    raw_sim_matrix = torch.mm(X_normalized, prototypes_normalized.t())
    
    # 3. Max-Mean 去噪算法
    mean_noise_baseline = raw_sim_matrix.mean(dim=0, keepdim=True)
    adjusted_sim_matrix = raw_sim_matrix - mean_noise_baseline
    
    # ========================================================
    # 🌟 4. 核心改造：Gumbel-Softmax 替代 argmax 导通梯度
    # ========================================================
    # hard=True: 前向输出纯净 One-Hot，反向回传连续梯度 (STE)
    soft_assignments = F.gumbel_softmax(adjusted_sim_matrix, tau=tau, hard=True, dim=-1)
    
    # 获取离散索引用于后续的 Top-K 掩码切片（此步不可微，但梯度走 soft_assignments）
    patch_assignments = soft_assignments.argmax(dim=-1)
    
    all_top_indices_dict = {}
    
    for k in range(K):
        mask_k = (patch_assignments == k)
        indices_k = torch.nonzero(mask_k).squeeze(-1) 
        
        if len(indices_k) == 0:
            all_top_indices_dict[k] = np.array([], dtype=np.int64)
            continue
            
        # 注意：这里依然使用去噪后的 adjusted_sim_matrix 计算重心和排序
        sim_scores_k = adjusted_sim_matrix[indices_k, k]
        
        # 5. 引入空间距离惩罚
        if coords is not None and spatial_weight > 0.0:
            coords_k = coords_norm[indices_k] 
            
            weights = torch.clamp(sim_scores_k, min=0.0).unsqueeze(1) 
            if weights.sum() > 1e-6:
                centroid_k = (coords_k * weights).sum(dim=0, keepdim=True) / weights.sum()
            else:
                centroid_k = coords_k.mean(dim=0, keepdim=True) 
                
            dist_to_centroid = torch.norm(coords_k - centroid_k, dim=1)
            spatial_sim = torch.clamp(1.0 - dist_to_centroid, min=0.0)
            
            final_scores_k = (1.0 - spatial_weight) * sim_scores_k + spatial_weight * spatial_sim
        else:
            final_scores_k = sim_scores_k
        
        # 6. 取 Top-K 
        current_percent = top_percent_array[k].item() 
        num_top_k = max(1, int(N * current_percent))  
        actual_k = min(num_top_k, len(indices_k))
        
        _, local_top_idx = torch.topk(final_scores_k, k=actual_k, largest=True, sorted=False)
        
        global_top_idx = indices_k[local_top_idx]
        all_top_indices_dict[k] = global_top_idx.cpu().numpy()
        
    # ⚠️ 必须返回 soft_assignments！这是原型的计算图生命线
    return all_top_indices_dict, soft_assignments


def merge_parameter(cfg, param):
    if cfg['opt_name'] == 'adam':
        merged_param = torch.cat([param[i] for i in range(cfg['pool_size'])], dim=0)
    else:
        raise NotImplementedError('Invalid optimizer')

    return merged_param



class TunableVLearner(nn.Module):
    """
    Tunable Vector
    Adapted from TaskRes: https://github.com/geekyutao/TaskRes
    """
    def __init__(self, cfg, tunable_v):
        """
        :param cfg: the dict of configuration parameters.
        :param tunable_v: the trainable parameter, which is predefined at QPMIL-VL/manager/manager.py.
        """
        super().__init__()

        self.cfg = cfg
        self.alpha = cfg['alpha']
        self.tunable_v = tunable_v # Trainable parameters

    def forward(self, class_ensemble_feature):
        """
        :param class_ensemble_feature: Tensor(num_cls, C).
        :return: enhanced class feature: Tensor(num_cls, C).
        """
        return class_ensemble_feature + self.alpha * torch.cat([self.tunable_v[i] for i in range(self.cfg['task_num'])], dim=0) # [num_cls, C]


class CONCHPromptEncoder(nn.Module):
    """
    CONCH (CONCH custom API at github.com/mahmoodlab/CONCH)
    """
    def __init__(self, coca_model):
        super().__init__()
        # load text model and text projection
        coca_text_model = coca_model.text

        # Config of clip text model
        self.pad_id = coca_text_model.pad_id
        assert self.pad_id == 0, "Assume pad_id = 0 in CONCH to encode prompts as expected."
        self.heads = coca_text_model.heads

        # Embedding
        self.positional_embedding = coca_text_model.positional_embedding

        self.attn_mask = coca_text_model.attn_mask
        # Transformer
        self.transformer = coca_text_model.transformer
        self.ln_final = coca_text_model.ln_final

        self.cls_emb = coca_text_model.cls_emb

        # Text projection
        self.text_projection = coca_text_model.text_projection

        # Additional attributes used for downstream calls
        self.token_embedding = coca_text_model.token_embedding
        self.text_config = {
            'max_num_tokens': 127,
            'embedding_dim': self.token_embedding.embedding_dim,
            'embedding_dtype': self.token_embedding.weight.dtype
        }

    def build_cls_mask(self, text, cast_dtype: torch.dtype):
        cls_mask = (text != self.pad_id).unsqueeze(1)
        cls_mask = F.pad(cls_mask, (1, 0, cls_mask.shape[2], 0), value=1.0)
        additive_mask = torch.empty(cls_mask.shape, dtype=cast_dtype, device=cls_mask.device)
        additive_mask.fill_(0)
        additive_mask.masked_fill_(~cls_mask, float("-inf"))
        additive_mask = torch.repeat_interleave(additive_mask, self.heads, 0)
        return additive_mask

    def _repeat(self, t, N: int):
        return t.reshape(1, 1, -1).repeat(N, 1, 1)

    def forward(self, prompts_embedding, prompts_pseudo_tokens):
        """
        Adapted from CONCH API:
            https://github.com/mahmoodlab/CONCH/blob/main/conch/open_clip_custom/transformer.py#L418

        input:
            prompts_embedding: the embedding of ranking prompts, with shape [n_batch, length_ctx, dim_embedding].
                Note that this input differs from the text_encoder input of HuggingFace CLIP.
            prompts_pseudo_tokens: the pseudo-tokens of ranking prompts, with shape [n_batch, length_ctx].
        """
        cast_dtype = self.transformer.get_cast_dtype()
        device = prompts_embedding.device
        seq_len = prompts_embedding.shape[1] # max_length - 1 = 128 - 1
        x = prompts_embedding.to(cast_dtype)  # [batch_size, n_ctx, d_model]

        prompts_pseudo_tokens = prompts_pseudo_tokens.to(device)
        attn_mask = self.attn_mask.to(device)
        if self.cls_emb is not None:
            seq_len += 1
            x = torch.cat([x, self._repeat(self.cls_emb, x.shape[0])], dim=1)
            cls_mask = self.build_cls_mask(prompts_pseudo_tokens, cast_dtype)
            attn_mask = attn_mask[None, :seq_len, :seq_len] + cls_mask[:, :seq_len, :seq_len]

        x = x + self.positional_embedding[:seq_len].to(cast_dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x, attn_mask=attn_mask)
        x = x.permute(1, 0, 2)  # LND -> NLD

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        if self.cls_emb is not None:
            pooled, tokens = x[:, -1], x[:, :-1]
            pooled = self.ln_final(pooled)
        else:
            x = self.ln_final(x)
            pooled, tokens = x[torch.arange(x.shape[0]), prompts_pseudo_tokens.argmax(dim=-1)], x

        if self.text_projection is not None:
            pooled = pooled @ self.text_projection

        return pooled


class PromptLearner(nn.Module):
    """
    Learn the prompt by concatenating the prompt to the embedding and generate class ensemble feature.
    """
    def __init__(self, cfg, base_model, text_encoder, device, prompt, current_ensemble_classes):
        """
        :param cfg: the dict of configuration parameters.
        :param base_model: the basic pre-trained VL model, e.g., CONCH.
        :param text_encoder: the text encoder of basic pre-trained VL model.
        :param device: the used device (CPU or GPU).
        :param prompt: the trainable parameter, which is predefined at QPMIL-VL/manager/manager.py.
        :param current_ensemble_classes: {'count': list(), 'ensemble_classes': list()}, 'count' specifies the number of text descriptions for each subtype and 'ensemble_classes' contains all class text descriptions.
        """
        super().__init__()

        self.cfg = cfg
        if cfg['base_model_arch'] == 'CONCH':
            self.embedding_dim = base_model.text.ln_final.weight.shape[0] # D_e: embedding dimension of E_txt
        else:
            raise NotImplementedError("Please specify a valid architecture.")
        text_encoder.eval()

        # Trainable parameters
        self.prompt = prompt

        # prompt
        self.tokenized_prompts, embedding = self._get_embedding(base_model, device, cfg['prompt_length'])
        self.embedding_prefix = embedding[:, :1, :]
        self.embedding_suffix = embedding[:, 1 + cfg['prompt_length']:, :]

        # Class Ensemble: current_ensemble_classes
        count = current_ensemble_classes['count']
        tokenized_prompts, embedding = self._get_embedding(base_model, device, classes=current_ensemble_classes['ensemble_classes'])
        with torch.no_grad():
            class_feature_matrix = text_encoder(embedding, tokenized_prompts)
        self.class_ensemble_feature = self._get_ensemble_feature(class_feature_matrix, count) # [num_cls, C]

    def _get_ensemble_feature(self, class_feature_matrix, count):
        count_t = []
        t = 0
        for i in range(len(count)):
            t += count[i]
            count_t.append(t)

        index = 0
        feature_list = []
        for i in range(len(count)):
            feature = torch.mean(class_feature_matrix[index:count_t[i]], dim=0, keepdim=True)
            feature_list.append(feature)
            index = count_t[i]

        return torch.cat(feature_list, dim=0)

    def _get_embedding(self, base_model, device, num_placeholder=0, classes=None):
        prompt_prefix = ' '.join(['x'] * num_placeholder)
        if classes is None:
            prompts = [prompt_prefix + '.']
        elif prompt_prefix != '':
            prompts = [prompt_prefix + ' ' + name + '.' for name in classes]
        else:
            prompts = [name + '.' for name in classes]
        if self.cfg['base_model_arch'] == 'CONCH':
            tokenized_prompts = tokenize(get_tokenizer(), prompts)[:, :-1]
            with torch.no_grad():
                embedding = base_model.text.token_embedding(tokenized_prompts.to(device)).type(base_model.dtype)
        else:
            raise NotImplementedError("Please specify a valid architecture.")

        return tokenized_prompts, embedding

    def forward(self, indices, mini_batch):
        """
        :param indices: Tensor(MB, match_size), the matching indices.
        :param mini_batch: the mini-batch size.
        :return:
            embedding: Tensor(MB * match_size, X3, embedding_dim).
            tokenized prompts: Tensor(MB * match_size, X3).
        """
        merged_prompt = merge_parameter(self.cfg, self.prompt) # [pool_size, prompt_length, embedding_dim]
        embedding_core = merged_prompt[indices] # [MB, match_size, prompt_length, embedding_dim]

        embedding_prefix = self.embedding_prefix.unsqueeze(0).repeat(mini_batch, self.cfg['match_size'], 1, 1) # [MB, match_size, X1, embedding_dim]
        embedding_suffix = self.embedding_suffix.unsqueeze(0).repeat(mini_batch, self.cfg['match_size'], 1, 1) # [MB, match_size, X2, embedding_dim]
        embedding = torch.cat([embedding_prefix, embedding_core, embedding_suffix], dim=2).view(mini_batch * self.cfg['match_size'], -1, self.embedding_dim) # [MB * match_size, X3, embedding_dim]
        tokenized_prompts = self.tokenized_prompts.unsqueeze(0).repeat(mini_batch, self.cfg['match_size'], 1).view(mini_batch * self.cfg['match_size'], -1) # [MB * match_size, X3]

        return embedding, tokenized_prompts




class QPMIL_VL(nn.Module):
    """
    The first VL-based framework with Queryable Prototype MIL, QPMIL-VL, specially for incremental WSI classification.
    Paper: https://arxiv.org/abs/2410.10573
    """
    def __init__(self, cfg, base_model, device, key, prompt, tunable_v,learnable_prototypes, current_ensemble_classes, train_key_frequency,context_encoder,cross_attention):
        """
        :param cfg: the dict of configuration parameters.
        :param base_model: the basic pre-trained VL model, e.g., CONCH.
        :param device: the used device (CPU or GPU).
        :param key, prompt, tunable_v: the trainable parameters, which are predefined at QPMIL-VL/manager/manager.py.
        :param current_ensemble_classes: {'count': list(), 'ensemble_classes': list()}, 'count' specifies the number of text descriptions for each subtype and 'ensemble_classes' contains all class text descriptions.
        :param train_key_frequency: the matching frequency of prototype key on training sets of different data sets.
        """
        super().__init__()

        self.cfg = cfg
        self.dtype = base_model.dtype
        self.logit_scale = base_model.logit_scale
        self.device = device
        self.learnable_prototypes = learnable_prototypes
        K_num = learnable_prototypes.shape[0]
        # 🟢 注册全局信用分（Buffer不会被优化器更新，但会保存在模型权重中）
        # 初始大家都为 1.0 (满分)
        self.register_buffer('prototype_credit', torch.ones(K_num))
        self.credit_momentum = 0.95 # 信用分的平滑更新动量
        self.loss_function = get_loss_function(cfg['loss_function'])
        self.context_encoder = context_encoder
        self.cross_attention = cross_attention
        """
        Trainable parameters:
            - Vision branch: key-prompt pairs in Prototype Pool (key, prompt)
            - Language branch: Tunable Vector (tunable_v)
        """
        self.key = key
        self.tunable_v_learner = TunableVLearner(cfg, tunable_v) # Tunable Vector
        if cfg['base_model_arch'] == 'CONCH':
            self.text_encoder = CONCHPromptEncoder(base_model)
        else:
            raise NotImplementedError("Please specify a valid architecture.")
        self.prompt_learner = PromptLearner(cfg, base_model, self.text_encoder, device, prompt, current_ensemble_classes)

        if cfg['task_num'] > 1:
            self.penalty_table = self._get_penalty_table(train_key_frequency)
        else:
            self.penalty_table = None
        
    

    def _get_penalty_table(self, train_key_frequency):
        penalty_table = None
        train_key_frequency_v_list = list(train_key_frequency.values())
        for i in range(self.cfg['task_num'] - 1):
            one_task_frequency = train_key_frequency_v_list[i][-1]
            total_count = torch.sum(one_task_frequency)
            frequency_table = one_task_frequency / total_count
            if penalty_table is None:
                penalty_table = frequency_table
            else:
                penalty_table += frequency_table
        penalty_table = penalty_table / (self.cfg['task_num'] - 1)
        penalty_table = penalty_table.type(self.dtype).to(self.device)

        return penalty_table

    def _query_prototype_pool(self, x_list, mini_batch, is_eval):
        """
        Prototype Pool
        Adapted from L2P: https://github.com/JH-LEE-KR/l2p-pytorch

        :param x_list: [Tensor(B=1, N, C), ], list of multiple WSI samples.
        :param mini_batch: the mini-batch size.
        :param is_eval:
            True: evaluation mode.
            False: training mode.
        :return:
            matching indices: Tensor(MB, match_size).
            matching loss.
        """
        q_vec_list = []
        for i in range(mini_batch):
            x_list[i] = x_list[i].type(self.dtype)
            if self.cfg['pooling'] == 'max':
                q_vec, _ = torch.max(x_list[i], dim=1)  # [B, N, C] -> [B, C]: B = 1
            elif self.cfg['pooling'] == 'mean':
                q_vec = torch.mean(x_list[i], dim=1)  # [B, N, C] -> [B, C]: B = 1
            else:
                raise NotImplementedError('invalid pooling method')
            q_vec_list.append(q_vec)
        q_vecs = torch.cat(q_vec_list, dim=0) # [MB, C]
        q_vecs = q_vecs / q_vecs.norm(dim=-1, keepdim=True)

        merged_key = merge_parameter(self.cfg, self.key) # [pool_size, C]
        merged_key = merged_key / merged_key.norm(dim=-1, keepdim=True)
        cos_sim = q_vecs @ merged_key.t()  # Cosine similarity [MB, pool_size]
        if not is_eval and self.cfg['task_num'] > 1:
            cos_dist = 1 - cos_sim
            punished_cos_dist = cos_dist * self.penalty_table
            _, indices = punished_cos_dist.topk(k=self.cfg['match_size'], dim=1, largest=False) # [MB, match_size]
        else:
            _, indices = cos_sim.topk(k=self.cfg['match_size'], dim=1, largest=True) # [MB, match_size]
        key_id, id_counts = torch.unique(indices, return_counts=True, sorted=True)
        _, major_idx = torch.topk(id_counts, k=self.cfg['match_size'])
        indices = key_id[major_idx]  # minibatch-wise indices [match_size, ]
        indices = indices.expand(mini_batch, -1) # [MB, match_size]

        # matching loss
        if is_eval:
            matching_loss = None
        else:
            matched_key = merged_key[indices]
            matched_key = matched_key / matched_key.norm(dim=-1, keepdim=True)
            q_vecs = q_vecs.unsqueeze(1).repeat(1, self.cfg['match_size'], 1)
            matching_loss = 1 - ((q_vecs * matched_key) / (mini_batch * self.cfg['match_size'])).sum()

        return indices, matching_loss
    
    









 



    def _get_bag_feature(self, x_list, indices, mini_batch, coords, custer, is_eval):
        # 获取当前 Epoch，默认 0
        current_epoh = self.cfg.get('current_epoch', 0)
        
        """
        Prototype-guided Aggregation with Momentum Update & Attention Modulation
        """
        # ==========================================
        # 0. 提取文本原型特征 (主干网络用)
        # ==========================================
        embedding, tokenized_prompts = self.prompt_learner(indices, mini_batch)
        prototype_features = self.text_encoder(embedding, tokenized_prompts)
        prototype_features = F.normalize(prototype_features, dim=-1)
        prototype_features = prototype_features.view(mini_batch, self.cfg['match_size'], -1) # [MB, match_size, C]

        bag_feature_list = []
        
        for i, x in enumerate(x_list):
            if i >= mini_batch:
                break
                
            cluster_dict = custer[i]['grouped_indices']
            x = x.squeeze(0) 
            x_norm = F.normalize(x, dim=-1)

            transformed_features_list = []
            cluster_sizes = [] 
            cluster_ids = []   
            cluster_repr_list = [] # 记录簇的宏观表征

            # ==========================================
            # 1. 提取 Patch 特征并聚合簇特征
            # ==========================================
            for cluster_id, cluster_points in cluster_dict.items():
                if isinstance(cluster_points, tuple):
                    cluster_points = cluster_points[0]
                    
                if not isinstance(cluster_points, torch.Tensor):
                    valid_indices = torch.tensor([
                        p.item() if isinstance(p, torch.Tensor) else p for p in cluster_points
                    ], dtype=torch.long, device=x_norm.device)
                else:
                    valid_indices = cluster_points.to(torch.long).to(x_norm.device)

                cluster_input = x_norm[valid_indices].unsqueeze(0) 
                cluster_output = self.context_encoder(cluster_input) 
                out_feat = cluster_output.squeeze(0) # [Patch_Num, C]
                
                transformed_features_list.append(out_feat)
                cluster_sizes.append(out_feat.size(0))
                cluster_ids.append(cluster_id)
                
                # 聚合当前簇的均值特征 (保留给后续调制使用)
                cluster_repr = out_feat.mean(dim=0)
                cluster_repr_list.append(cluster_repr)

            if not transformed_features_list:
                bag_feature_list.append(torch.zeros((1, prototype_features.size(-1)), device=x.device))
                continue
                
            output_features = torch.cat(transformed_features_list, dim=0) # [Total_patches, C]
            cluster_features = torch.stack(cluster_repr_list, dim=0)      # [Num_clusters, C]
            
            # ==========================================
            # 2. 计算底层 Cross-Attention 的原始得分
            # ==========================================
            Q = prototype_features[i].unsqueeze(0)  
            K_V = output_features.unsqueeze(0)      
            
            _, attn_weights = self.cross_attention(query=Q, key=K_V, value=K_V)
            weights = attn_weights.squeeze(0)
            
            patch_scores = weights.mean(dim=0)
            if patch_scores.dim() > 1:
                patch_scores = patch_scores.mean(dim=0)
                
            # 计算每个簇的“原始平均判别力”
            scores_per_cluster = torch.split(patch_scores, cluster_sizes)
            cluster_target_scores = torch.stack([c_scores.mean() for c_scores in scores_per_cluster]) # [Num_clusters]
            
            # 找出当前样本中，底层 Attention 最看重的簇
            target_max_prob, target_max_idx = torch.max(cluster_target_scores, dim=0)

            # ==========================================
            # 3. 动量更新学习原型 (仅训练阶段)
            # ==========================================
            if not is_eval:
                with torch.no_grad(): # 彻底切断梯度
                    # 提取最高分簇的特征，作为真实的“高判别流形”锚点
                    top_cluster_feat = cluster_features[target_max_idx].detach() 
                    top_cluster_feat_norm = F.normalize(top_cluster_feat, dim=0)
                    
                    # 计算这个锚点和 4 个原型的相似度，实行“路由分配” (Routing)
                    # 让最相似的那个原型去学习它，促使 4 个原型学习不同类型的高判别特征
                    prototypes_norm = F.normalize(self.learnable_prototypes.to(x.device), dim=-1)
                    sim_to_protos = torch.matmul(prototypes_norm, top_cluster_feat_norm) # [4]
                    best_proto_idx = sim_to_protos.argmax()
                    
                    # EMA 动量更新 (m 越大，更新越平滑，推荐 0.9 ~ 0.99)
                    m = 0.99
                    updated_proto = m * self.learnable_prototypes[best_proto_idx] + (1 - m) * top_cluster_feat
                    self.learnable_prototypes[best_proto_idx].copy_(updated_proto)

            # ==========================================
            # 4. 基于原型的特征过滤与压制 (Epoch >= 1)
            # ==========================================
            with torch.no_grad():
                # 计算当前所有簇与 4 个判别原型的相似度
                prototypes_norm = F.normalize(self.learnable_prototypes.to(x.device), dim=-1)
                cluster_features_norm = F.normalize(cluster_features.detach(), dim=-1)
                
                # [Num_clusters, C] @ [C, 4] -> [Num_clusters, 4]
                sim_matrix = torch.matmul(cluster_features_norm, prototypes_norm.t())
                
                # 选出每个簇与“最接近的那个高判别原型”的相似度，作为该簇的“纯度得分”
                proto_cluster_scores = sim_matrix.max(dim=1)[0] # [Num_clusters]

            # 核心：根据 Epoch 决定是否进行权重压制
            # 这里 epoch >= 1 代表从第二个 epoch 开始 (0-indexed)
            if current_epoh >= 1:
                # 使用带温度系数的 Softmax 制造悬殊差距
                # temperature 越小，马太效应越强 (高分簇越强，低分簇被压得越狠)，推荐 0.1 - 0.5
                temperature = 0.2
                cluster_multiplier = F.softmax(proto_cluster_scores / temperature, dim=0)
                
                # 将最大乘数缩放到 1.0，保证最高判别簇的得分不受损，而其他簇被按比例压制（如 0.01）
                cluster_multiplier = cluster_multiplier / cluster_multiplier.max()
                
                # 将簇级的乘数“广播”到每个 Patch 上
                patch_multiplier_list = [c_mult.expand(c_size) for c_mult, c_size in zip(cluster_multiplier, cluster_sizes)]
                patch_multiplier = torch.cat(patch_multiplier_list, dim=0)
                
                # 🔴 核心操作：调制！用原型算出的纯度，去惩罚/奖励底层 Attention 得分
                modulated_patch_scores = patch_scores * patch_multiplier
                
                if not is_eval:
                    top_cluster_id = cluster_ids[proto_cluster_scores.argmax().item()]
                    print(f"  -> [Modulation] Epoch {current_epoh} 激活 | 原型选定最高判别簇: ID {top_cluster_id:<4}")
                    # print(f"     * 各簇压制乘数分布: {cluster_multiplier.cpu().numpy().round(3)}")
            else:
                # 第一个 Epoch，保持原样，让网络先热身学点基础特征
                modulated_patch_scores = patch_scores

            # ==========================================
            # 5. Bag-level 特征最终聚合
            # ==========================================
            # 使用调制后的得分进行归一化
            attn_weights_norm = (modulated_patch_scores / (modulated_patch_scores.sum() + 1e-8)).unsqueeze(-1)
            bag_feature = torch.sum(output_features * attn_weights_norm, dim=0, keepdim=True) # [1, C]
            bag_feature_list.append(bag_feature)
            
        # ==========================================
        # 6. 整合最终输出
        # ==========================================
        bag_feature = torch.cat(bag_feature_list, dim=0) 
        bag_feature = F.normalize(bag_feature, dim=-1)
        bag_feature = bag_feature.unsqueeze(1) # [MB, 1, C]
        
        # 彻底告别对齐 Loss，外部只需接收 bag_feature 即可！
        return bag_feature
    def _compute_class_sim_loss(self, enhanced_class_feature): # class similarity loss
        features = enhanced_class_feature[0]
        n_cls = features.shape[0]
        cos_sim = features @ features.permute(1, 0)
        cos_sim = cos_sim + 1
        class_sim_loss = cos_sim[~torch.eye(n_cls, dtype=torch.bool, device=self.device)].mean()

        return class_sim_loss
    def compute_prototype_separation_loss(self, prototypes, is_eval, use_l2=True):
        if is_eval:
            return None

        # 1. 在特征维度 (D) 上进行 L2 归一化
        p_norm = F.normalize(prototypes, p=2, dim=-1)

            # 2. 计算余弦相似度矩阵，并生成对角线掩码（忽略自己和自己的相似度）
        if p_norm.dim() == 2:
            # [K, K]
            sim_matrix = torch.mm(p_norm, p_norm.t())
            mask = torch.eye(sim_matrix.size(0), device=sim_matrix.device).bool()
        elif p_norm.dim() == 3:
            # [Batch, K, K]
            sim_matrix = torch.bmm(p_norm, p_norm.transpose(1, 2))
            mask = torch.eye(sim_matrix.size(1), device=sim_matrix.device).bool()
            mask = mask.unsqueeze(0).expand(sim_matrix.size(0), -1, -1)
        else:
            raise ValueError("Prototypes tensor must be 2D or 3D.")

        # 3. 提取非对角线元素（即不同原型之间的相似度）
        off_diag_sim = sim_matrix[~mask]

        # 4. 计算损失：惩罚非零的余弦相似度
        if use_l2:
            loss = torch.mean(off_diag_sim ** 2)
        else:
            loss = torch.mean(torch.abs(off_diag_sim))

        return loss

    def get_orthogonal_loss(self, prototype_features, is_eval):
        """
        计算原型特征的批量正交损失
        :param prototype_features: Tensor, 形状为 [mini_batch, match_size, 512]
        :return: scalar loss
        """
        if is_eval:
            return None
        B, M, D = prototype_features.shape

        # 1. 在特征维度 (dim=2) 上进行 L2 归一化
        # 这样计算出的点积才等价于余弦相似度
        normalized_features = F.normalize(prototype_features, p=2, dim=2)

        # 2. 计算每个 batch 样本内部的 Gram 矩阵 (相似度矩阵)
        # normalized_features: [B, M, D]
        # normalized_features.transpose(1, 2): [B, D, M]
        # 使用 bmm 后 sim_matrix 形状为: [B, M, M]
        sim_matrix = torch.bmm(normalized_features, normalized_features.transpose(1, 2))

        # 3. 构建目标单位矩阵 [M, M]
        identity = torch.eye(M, device=prototype_features.device, dtype=prototype_features.dtype)
        
        # 利用广播机制 (Broadcasting)，将 identity 扩展以匹配 [B, M, M]
        # PyTorch 在计算 sim_matrix - identity 时会自动将 [M, M] 广播到每个 Batch 上
        
        # 4. 计算正交惩罚
        diff = sim_matrix - identity
        
        # 【标准 Frobenius 范数写法】:
        # 先计算每个 M x M 矩阵的 Frobenius 范数，再对 Batch 求平均
        # 加上 1e-8 是为了防止全 0 矩阵在求导时产生 NaN (梯度爆炸)
        ortho_loss = torch.sqrt((diff ** 2).sum(dim=(1, 2)) + 1e-8).mean()

        # 【推荐替代写法 (均方误差 MSE)】:
        # 在实际深度学习训练中，直接使用均方误差通常梯度更平滑，且不需要开平方
        # ortho_loss = (diff ** 2).mean()

        return ortho_loss

    def forward(self, x_list, coords=None,custer=None, is_eval=False):
        """
        :param x_list: [Tensor(B=1, N, C), ], list of multiple WSI samples.
        :param is_eval:
            True: evaluation mode.
            False: training mode.
        :return:
            evaluate:
                classification logits: Tensor(MB, num_cls).
                matching indices: Tensor(MB, match_size).
            train:
                classification logits: Tensor(MB, num_cls).
                loss dict: the matching loss and class similarity loss.
                matching indices: Tensor(MB, match_size).
                feature dict: the image (bag-level) feature and text (enhanced class) feature.
        """
        mini_batch = len(x_list)

        # Vision Branch (QPMIL)
        indices, matching_loss = self._query_prototype_pool(x_list, mini_batch, is_eval) # Prototype Pool [MB, match_size]
        bag_feature = self._get_bag_feature(x_list, indices, mini_batch, coords=coords,custer=custer, is_eval=is_eval) # Prototype-guided Aggregation  [MB, 1, C]

        # Language Branch (CFE)
        enhanced_class_feature = self.tunable_v_learner(self.prompt_learner.class_ensemble_feature) # Tunable Vector [num_cls, C]
        enhanced_class_feature = enhanced_class_feature.unsqueeze(0).repeat(mini_batch, 1, 1) # [MB, num_cls, C]
        enhanced_class_feature = enhanced_class_feature / enhanced_class_feature.norm(dim=-1, keepdim=True)

        # compute logits
        logit_scale = self.logit_scale.exp()
        logits = logit_scale * (bag_feature * enhanced_class_feature).sum(-1) # [MB, num_cls]

        if is_eval:
            return logits.float(), indices
        else:
            
            print("--- 梯度健康检查 ---")
            print("原型是否有梯度:", self.learnable_prototypes.grad is not None,self.learnable_prototypes.grad is not None)
            if self.learnable_prototypes.grad is not None:
                print("梯度平均绝对值:", self.learnable_prototypes.grad.abs().mean().item())
            print("-------------------")
            class_sim_loss = self._compute_class_sim_loss(enhanced_class_feature)
            
            prototype_separation_loss = self.compute_prototype_separation_loss(self.learnable_prototypes, is_eval=is_eval)
            load_balance_loss = torch.tensor(0.0, device=self.device)
            loss_dict = {
                'class_sim_loss': class_sim_loss.float(),
                'prototype_separation_loss': prototype_separation_loss.float(),
                'load_balance_loss': load_balance_loss.float() * 0.1,
            }
            feature_dict = {
                'image': bag_feature.float().squeeze(1),
                'text': enhanced_class_feature.float()
            }
            return logits.float(), loss_dict, indices, feature_dict