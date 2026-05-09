import torch.nn as nn
import torch
import torch.nn.functional as F
import math
from .conch import tokenize, get_tokenizer
import numpy as np
import time
import os
import matplotlib.pyplot as plt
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
    def __init__(self, cfg, base_model, device, key, prompt, tunable_v, 
             learnable_prototypes, base_learnable_prototypes, # <--- 补上这里
             current_ensemble_classes, train_key_frequency, context_encoder, cross_attention):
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
        feature_dim = 512 # 你的真实特征维度
        bank_size = self.cfg.get('bank_size', 1024) 
        
        # 1. 原有的：存储簇平均特征 (Cluster Mean)
        self.register_buffer('memory_bank', torch.zeros(bank_size, feature_dim))
        
        # 2. 🟢 [新增] 同步队列：存储真实最高分样本 (Real Prototype Patch)
        self.register_buffer('patch_memory_bank', torch.zeros(bank_size, feature_dim))
        
        self.register_buffer('bank_ptr', torch.zeros(1, dtype=torch.long))
        self.register_buffer('bank_is_full', torch.zeros(1, dtype=torch.bool))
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
        # 🟢 [新增] 特征记忆库初始化
        bank_size = self.cfg.get('bank_size', 1024) # 设置记忆库最大容量
        embed_dim = 512
        
        # register_buffer 保证这些变量会被存入 state_dict 且随模型移动到 GPU，但不参与梯度计算
        self.register_buffer('memory_bank', torch.zeros(bank_size, embed_dim))
        self.register_buffer('bank_ptr', torch.zeros(1, dtype=torch.long))
        self.register_buffer('bank_is_full', torch.zeros(1, dtype=torch.bool))
    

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
    
    









 



    


    def _get_bag_feature(self, x_list, indices, mini_batch, coords, cluster, is_eval):
        # 🌟 阶段划分阈值 (可以写进 self.cfg 中动态配置)
        current_epoch = self.cfg.get('current_epoch', 0)
        warmup_epochs = self.cfg.get('warmup_epochs', 2) # 前期纯训练阶段的结束 epoch
        build_epochs = self.cfg.get('build_epochs', 4)   # 建库阶段的结束 epoch
        
        """
        Ultimate Memory-Bank Aggregation
        (Raw Features + Dual Memory Bank + Early Pruning + Curriculum Learning)
        """
        # ==========================================
        # 0. 提取文本原型特征
        # ==========================================
        embedding, tokenized_prompts = self.prompt_learner(indices, mini_batch)
        prototype_features = self.text_encoder(embedding, tokenized_prompts)
        prototype_features = F.normalize(prototype_features, dim=-1)
        prototype_features = prototype_features.view(mini_batch, self.cfg['match_size'], -1)

        bag_feature_list = []
        
        for i, x in enumerate(x_list):
            if i >= mini_batch:
                break
                
            cluster_dict = cluster[i]['grouped_indices']
            x = x.squeeze(0) 
            x_norm = F.normalize(x, dim=-1)
            c = coords[i]

            # ==========================================
            # 1. 🟢 底层注意力 (Text-to-Raw)：全图地毯式扫描打分
            # ==========================================
            Q = prototype_features[i].unsqueeze(0)  
            K_V_raw = x_norm.unsqueeze(0) 
            
            _, attn_weights_raw = self.cross_attention(query=Q, key=K_V_raw, value=K_V_raw)
            weights_raw = attn_weights_raw.squeeze(0)
            
            patch_scores_raw = weights_raw.mean(dim=0)
            if patch_scores_raw.dim() > 1:
                patch_scores_raw = patch_scores_raw.mean(dim=0)

            # 提前计算全局 PE
            c_tensor = torch.as_tensor(c, dtype=torch.float32, device=x_norm.device)
            if c_tensor.dim() == 3:
                c_tensor = c_tensor.squeeze(0)
            elif c_tensor.dim() > 2:
                c_tensor = c_tensor.view(-1, 2)
                
            embed_dim = x_norm.size(-1) 
            global_pe = build_2d_sincos_position_embedding(c_tensor, embed_dim=embed_dim)

            # ==========================================
            # 2. 🟢 准备原始特征 (提取每个簇的纯净形态学特征)
            # ==========================================
            raw_cluster_mean_list = []
            valid_indices_list = []
            cluster_target_scores_list = [] 

            for cluster_id, cluster_points in cluster_dict.items():
                if isinstance(cluster_points, tuple):
                    cluster_points = cluster_points[0]
                    
                if not isinstance(cluster_points, torch.Tensor):
                    valid_indices = torch.tensor([
                        p.item() if isinstance(p, torch.Tensor) else p for p in cluster_points
                    ], dtype=torch.long, device=x_norm.device)
                else:
                    valid_indices = cluster_points.to(torch.long).to(x_norm.device)

                valid_indices_list.append(valid_indices)
                
                # 记录原始特征的均值 (用于入库和初筛)
                raw_mean = x_norm[valid_indices].mean(dim=0)
                raw_cluster_mean_list.append(raw_mean)
                
                # 记录该簇的文本相似度得分
                cluster_raw_scores = patch_scores_raw[valid_indices]
                cluster_target_scores_list.append(cluster_raw_scores.mean())
                
            # [Num_Clusters, Embed_dim] 全图所有簇的原始特征均值
            raw_cluster_features = torch.stack(raw_cluster_mean_list, dim=0) 
            cluster_target_scores = torch.stack(cluster_target_scores_list)
            
            # 找出本张图里，文本得分最高（最像病灶）的冠军簇，备用入库
            target_max_prob, target_max_idx = torch.max(cluster_target_scores, dim=0)

            # ==========================================
            # 3. 🟢 硬注意力剪枝 (Early Token Pruning)：防止背景污染自注意力
            # ==========================================
            num_clusters = len(raw_cluster_mean_list)
            keep_indices = torch.arange(num_clusters, device=x.device) # 默认全保留

            if current_epoch >= build_epochs or is_eval:
                with torch.no_grad():
                    valid_size = self.memory_bank.size(0) if self.bank_is_full.item() else self.bank_ptr.item()
                    if valid_size > 0:
                        bank_feats = F.normalize(self.memory_bank[:valid_size].to(x.device), dim=-1)
                        bank_patch_feats = F.normalize(self.patch_memory_bank[:valid_size].to(x.device), dim=-1) 
                        
                        # 使用 原始特征 vs 原始记忆库 进行无损检索
                        raw_features_norm = F.normalize(raw_cluster_features, dim=-1)
                        
                        sim_matrix_mean_early = torch.matmul(raw_features_norm, bank_feats.t())
                        sim_matrix_patch_early = torch.matmul(raw_features_norm, bank_patch_feats.t())
                        sim_matrix_early = 0.5 * sim_matrix_mean_early + 0.5 * sim_matrix_patch_early
                        
                        early_scores = sim_matrix_early.topk(k=min(5, sim_matrix_early.size(1)), dim=1)[0].mean(dim=1)
                        
                        # ✂️ 剪枝策略：保留最像病理特征的前 60% 簇，剩下的直接物理删除
                        keep_ratio = 0.4 
                        k_keep = max(1, int(num_clusters * keep_ratio))
                        _, keep_indices = torch.topk(early_scores, k_keep)
                        keep_indices = keep_indices.sort()[0] # 保持空间顺序不变

            # ==========================================
            # 4. 🟢 提取幸存特征并进行深度编码 (重量级计算)
            # ==========================================
            transformed_features_list = []
            cluster_sizes = [] 
            aligned_coords_list = []
            aligned_patch_scores_list = [] 

            for idx in keep_indices:
                idx = idx.item()
                valid_indices = valid_indices_list[idx]
                
                cluster_input = x_norm[valid_indices].unsqueeze(0) 
                pe = global_pe[valid_indices].unsqueeze(0)
                
                aligned_coords_list.append(c_tensor[valid_indices])
                cluster_raw_scores = patch_scores_raw[valid_indices]
                aligned_patch_scores_list.append(cluster_raw_scores)
                
                # 🌟 只有逃过剪枝的精英簇，才能进入昂贵的上下文编码器
                cluster_output = self.context_encoder(cluster_input + 0.02*pe) 
                out_feat = cluster_output.squeeze(0) 
                
                transformed_features_list.append(out_feat)
                cluster_sizes.append(out_feat.size(0))

            # 防御机制：如果全图被剪空了，放一个零向量占位
            if not transformed_features_list:
                bag_feature_list.append(torch.zeros((1, prototype_features.size(-1)), device=x.device))
                if i == 0:
                    self.batch_candidates = []
                    self.batch_patch_candidates = []
                    self.batch_candidates.append(None)
                    self.batch_patch_candidates.append(None)
                continue
                
            output_features = torch.cat(transformed_features_list, dim=0) 
            aligned_coords = torch.cat(aligned_coords_list, dim=0)
            patch_scores = torch.cat(aligned_patch_scores_list, dim=0) 

            # ==========================================
            # 5. 🟢 第二阶段：构建纯正形态学字典 (字典入库)
            # ==========================================
            if i == 0:
                self.batch_candidates = [] 
                self.batch_patch_candidates = [] 
                
            total_patches = x_norm.size(0) 
            true_baseline = 1.0 / total_patches

            if not is_eval:
                if warmup_epochs <= current_epoch < build_epochs:
                    with torch.no_grad(): 
                        threshold = true_baseline * 1.01
                         
                        if target_max_prob > threshold:
                            # 1. 存入：纯原始均值特征
                            top_cluster_raw_feat = raw_cluster_features[target_max_idx].detach() 
                            top_cluster_feat_norm = F.normalize(top_cluster_raw_feat, dim=-1)
                            self.batch_candidates.append(top_cluster_feat_norm)
                            
                            # 2. 存入：真实 Patch 样本的原始特征
                            valid_indices_for_top = valid_indices_list[target_max_idx]
                            top_cluster_raw_patches = x_norm[valid_indices_for_top]
                            top_cluster_raw_scores = patch_scores_raw[valid_indices_for_top]
                            
                            max_patch_idx = torch.argmax(top_cluster_raw_scores)
                            top_patch_raw_feat = top_cluster_raw_patches[max_patch_idx].detach()
                            top_patch_feat_norm = F.normalize(top_patch_raw_feat, dim=-1)
                            self.batch_patch_candidates.append(top_patch_feat_norm)
                        else:
                            self.batch_candidates.append(None)
                            self.batch_patch_candidates.append(None)
                else:
                    self.batch_candidates.append(None)
                    self.batch_patch_candidates.append(None)
                    

            # ==========================================
            # 6. 🟢 第三阶段：基于幸存原始特征的双路协同调制
            # ==========================================
            cluster_mask_scores = None 

            if current_epoch >= build_epochs or is_eval:
                with torch.no_grad():
                    valid_size = self.memory_bank.size(0) if self.bank_is_full.item() else self.bank_ptr.item()
                    
                    if valid_size > 0:
                        bank_feats = F.normalize(self.memory_bank[:valid_size].to(x.device), dim=-1)
                        bank_patch_feats = F.normalize(self.patch_memory_bank[:valid_size].to(x.device), dim=-1) 
                        
                        # 提取幸存下来的精英簇的【原始特征】，用于完美的领域对齐检索
                        surviving_raw_features = raw_cluster_features[keep_indices]
                        current_raw_features_norm = F.normalize(surviving_raw_features.detach(), dim=-1)
                        
                        # 双路相似度计算
                        sim_matrix_mean = torch.matmul(current_raw_features_norm, bank_feats.t())
                        sim_matrix_patch = torch.matmul(current_raw_features_norm, bank_patch_feats.t())
                        
                        sim_matrix = 0.5 * sim_matrix_mean + 0.5 * sim_matrix_patch
                        
                        k_retrieval = min(5, sim_matrix.size(1)) 
                        cluster_memory_scores = sim_matrix.topk(k=k_retrieval, dim=1)[0].mean(dim=1)
                    else:
                        cluster_memory_scores = torch.zeros(len(cluster_sizes), device=x.device)

                # 生成调制权重 (Soft Modulation)
                top_k_ratio = 0.3
                k = max(1, int(len(cluster_sizes) * top_k_ratio))
                topk_values, topk_indices = torch.topk(cluster_memory_scores, k)
                cluster_multiplier = torch.zeros_like(cluster_memory_scores)
                
                temperature = 0.5
                topk_weights = F.softmax(topk_values / temperature, dim=0)
                topk_weights = topk_weights / topk_weights.max() 
                
                cluster_multiplier[topk_indices] = topk_weights
                patch_multiplier_list = [c_mult.expand(c_size) for c_mult, c_size in zip(cluster_multiplier, cluster_sizes)]
                patch_multiplier = torch.cat(patch_multiplier_list, dim=0)
                
                cluster_mask_scores = patch_multiplier 
                
                alpha = 0.5 
                soft_patch_multiplier = alpha * patch_multiplier + (1.0 - alpha)
                modulated_patch_scores = patch_scores * soft_patch_multiplier
            else:
                modulated_patch_scores = patch_scores

            # ==========================================
            # 绘图模块 (仅在非验证集的第一个 batch 采样保存)
            # ==========================================
            if not is_eval and i == 0:
                if not hasattr(self, 'last_plotted_epoch') or self.last_plotted_epoch != current_epoch:
                    self._plot_wsi_attention(
                        coords=aligned_coords,
                        raw_scores=patch_scores,                         
                        cluster_scores=cluster_mask_scores,              
                        final_scores=modulated_patch_scores if current_epoch >= build_epochs else None, 
                        epoch=current_epoch,
                        save_dir=os.path.join(self.cfg.get('save_result_dir', './'), 'attn_vis')
                    )
                    self.last_plotted_epoch = current_epoch

            # ==========================================
            # 7. 🟢 Bag-level 特征最终聚合
            # ==========================================
            attn_weights_norm = (modulated_patch_scores / (modulated_patch_scores.sum() + 1e-8)).unsqueeze(-1)
            # output_features 是包含上下文信息的深度特征，保留了空间语境
            bag_feature = torch.sum(output_features * attn_weights_norm, dim=0, keepdim=True) 
            bag_feature_list.append(bag_feature)
            
        # ==========================================
        # 8. 整合最终输出
        # ==========================================
        bag_feature = torch.cat(bag_feature_list, dim=0) 
        bag_feature = F.normalize(bag_feature, dim=-1)
        bag_feature = bag_feature.unsqueeze(1) 
        
        return bag_feature
    def _plot_wsi_attention(self, coords, raw_scores, cluster_scores, final_scores, epoch, save_dir):
        """
        绘制 WSI 的注意力热力图对比
        支持 Epoch < 3 时的单图模式，以及 Epoch >= 3 时的 1x3 对比图模式。
        """
        import os
        import matplotlib.pyplot as plt
        
        # 1. 确保保存目录存在
        os.makedirs(save_dir, exist_ok=True)
        
        # 2. 数据格式转换 (Tensor 转移到 CPU 并转为 Numpy)
        coords_np = coords.detach().cpu().numpy()
        raw_np = raw_scores.detach().cpu().numpy()
        
        # 3. Epoch < 3 时：原型调制尚未开启，只画出原始交叉注意力
        if cluster_scores is None or final_scores is None:
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # 🟢 核心修正：去掉了 vmin=0, vmax=1，让 matplotlib 自动适应 Softmax 后的极小分数色带
            sc = ax.scatter(coords_np[:, 0], coords_np[:, 1], c=raw_np, cmap='Reds', s=50, marker='s')
            ax.set_title(f'Raw Cross-Attention (Epoch {epoch})', fontsize=16)
            
            # 添加颜色条并反转 Y 轴（WSI 坐标系 Y 轴通常是向下的）
            fig.colorbar(sc, ax=ax)
            ax.invert_yaxis() 
            
            save_path = os.path.join(save_dir, f'epoch_{epoch}_attn_raw.png')
            plt.savefig(save_path, bbox_inches='tight', dpi=150)
            plt.close()
            # print(f"  -> [Vis] Saved single raw attention map to {save_path}")
            return

        # 4. Epoch >= 3 时：绘制 3 张对比图 (1 行 3 列布局)
        cluster_np = cluster_scores.detach().cpu().numpy()
        final_np = final_scores.detach().cpu().numpy()

        # 设置大画布，宽 28，高 8
        fig, axes = plt.subplots(1, 3, figsize=(28, 8))
        
        # ==========================================
        # 图 1：底层文本交叉注意力 (Raw Cross-Attention)
        # 目的：展示纯文本指导下的初始倾向。分数可能极低，使用自适应色带。
        # ==========================================
        sc0 = axes[0].scatter(coords_np[:, 0], coords_np[:, 1], c=raw_np, cmap='Reds', s=50, marker='s')
        axes[0].set_title(f'1. Raw Cross-Attention (Epoch {epoch})', fontsize=18)
        axes[0].invert_yaxis()
        # fraction 和 pad 用于控制 colorbar 的比例，使其和图片高度对齐
        fig.colorbar(sc0, ax=axes[0], fraction=0.046, pad=0.04)

        # ==========================================
        # 图 2：原型筛选出的纯簇热力图 (Selected Clusters)
        # 目的：展示哪些区域被原型网络选中。因为这里是我们自己生成的乘数权重，
        # 范围明确是 0 到 1，因此必须保留 vmin=0, vmax=1 固定标尺！并使用蓝色区分。
        # ==========================================
        sc1 = axes[1].scatter(coords_np[:, 0], coords_np[:, 1], c=cluster_np, cmap='Blues', s=50, marker='s', vmin=0, vmax=1)
        axes[1].set_title('2. Selected Clusters by Prototype', fontsize=18)
        axes[1].invert_yaxis()
        fig.colorbar(sc1, ax=axes[1], fraction=0.046, pad=0.04)

        # ==========================================
        # 图 3：最终协同调制后的注意力 (Final Modulated Attention)
        # 目的：展示图1和图2相乘后的真实分布。为了能看出调制后的高低起伏，
        # 同样不设 vmin 和 vmax，让色带自适应展现最高关注点。
        # ==========================================
        sc2 = axes[2].scatter(coords_np[:, 0], coords_np[:, 1], c=final_np, cmap='Reds', s=50, marker='s')
        axes[2].set_title('3. Final Modulated Attention', fontsize=18)
        axes[2].invert_yaxis()
        fig.colorbar(sc2, ax=axes[2], fraction=0.046, pad=0.04)

        # 紧凑布局并保存
        plt.tight_layout()
        save_path = os.path.join(save_dir, f'epoch_{epoch}_attn_comparison.png')
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close() # 必须 close() 防止内存溢出 OOM
        # print(f"  -> [Vis] Saved 3-panel attention comparison to {save_path}")





    def build_2d_sincos_position_embedding(coords, embed_dim=512, temperature=10000.):
        """
        根据输入的 2D 坐标生成绝对的正余弦位置编码。
        [当前上下文]：用于生成【局部微环境】的相对拓扑位置编码。
        
        参数:
        - coords: [N, 2] 形状的物理坐标 (此时传入的仅为当前簇的局部坐标)
        - embed_dim: 特征维度 (必须能被 4 整除)
        """
        assert embed_dim % 4 == 0, "特征维度必须能被 4 整除"
        
        # 1. 计算当前【局部簇】的物理坐标边界
        coords_min = coords.min(dim=0, keepdim=True)[0]
        coords_max = coords.max(dim=0, keepdim=True)[0]
        
        # 2. 计算当前簇 X 和 Y 方向上的最大物理跨度，作为局部统一的缩放尺
        max_range = (coords_max - coords_min).max() 
        
        # 3. 局部等比例归一化 (将当前微环境映射到 [0, 2π] 空间)
        # 加上 1e-5 防止 max_range 为 0 (例如簇内只有一个 Patch 时)
        coords_norm = (coords - coords_min) / (max_range + 1e-5) 
        coords_norm = coords_norm * 2 * math.pi 
        
        x, y = coords_norm[:, 0], coords_norm[:, 1]
        
        # 4. 生成频率项
        dim_t = torch.arange(embed_dim // 4, dtype=torch.float32, device=coords.device)
        dim_t = temperature ** (2 * dim_t / (embed_dim // 2))
        
        # 5. 计算正余弦
        pos_x = x.unsqueeze(1) / dim_t
        pos_y = y.unsqueeze(1) / dim_t
        
        pos_x = torch.stack((pos_x.sin(), pos_x.cos()), dim=2).flatten(1) # [N, embed_dim // 2]
        pos_y = torch.stack((pos_y.sin(), pos_y.cos()), dim=2).flatten(1) # [N, embed_dim // 2]
        
        # 6. 拼接 x 和 y 的编码
        pe = torch.cat((pos_x, pos_y), dim=1) # [N, embed_dim]
        return pe


    # def _get_bag_feature(self, x_list, indices, mini_batch, coords, cluster, is_eval):
    #     """
    #     Self-Modulated Global Aggregation
    #     无原型网络版本。完全聚焦于【局部微环境的相对拓扑结构】，独立计算各簇位置编码。
    #     配合温度 Softmax 制造乘数，对低分簇进行全图范围的注意力压制。
    #     """
    #     # ==========================================
    #     # 0. 提取文本原型特征 (主干网络用)
    #     # ==========================================
    #     embedding, tokenized_prompts = self.prompt_learner(indices, mini_batch)
    #     prototype_features = self.text_encoder(embedding, tokenized_prompts)
    #     prototype_features = F.normalize(prototype_features, dim=-1)
    #     prototype_features = prototype_features.view(mini_batch, self.cfg['match_size'], -1) # [MB, match_size, C]

    #     bag_feature_list = []
        
    #     for i, x in enumerate(x_list):
    #         if i >= mini_batch:
    #             break
                
    #         cluster_dict = cluster[i]['grouped_indices']
    #         x = x.squeeze(0) 
    #         x_norm = F.normalize(x, dim=-1)
    #         c = coords[i] # [N, 2]

    #         # ==========================================
    #         # 1. 坐标张量预处理
    #         # ==========================================
    #         c_tensor = torch.as_tensor(c, dtype=torch.float32, device=x_norm.device)
            
    #         # 消除 coords 可能附带的多余 Batch 维度
    #         if c_tensor.dim() == 3:
    #             c_tensor = c_tensor.squeeze(0)
    #         elif c_tensor.dim() > 2:
    #             c_tensor = c_tensor.view(-1, 2)

    #         transformed_features_list = []
    #         cluster_sizes = [] 
    #         cluster_ids = []   

    #         # ==========================================
    #         # 2. 提取 Patch 特征并聚合局部簇特征
    #         # ==========================================
    #         for cluster_id, cluster_points in cluster_dict.items():
    #             if isinstance(cluster_points, tuple):
    #                 cluster_points = cluster_points[0]
                    
    #             if not isinstance(cluster_points, torch.Tensor):
    #                 valid_indices = torch.tensor([
    #                     p.item() if isinstance(p, torch.Tensor) else p for p in cluster_points
    #                 ], dtype=torch.long, device=x_norm.device)
    #             else:
    #                 valid_indices = cluster_points.to(torch.long).to(x_norm.device)

    #             cluster_input = x_norm[valid_indices].unsqueeze(0) # [1, N_v, C]
    #             embed_dim = cluster_input.size(-1)
                
    #             # 🟢 核心变更：提取当前簇的局部坐标，并独立生成相对 PE
    #             cluster_coords = c_tensor[valid_indices] 
    #             cluster_pe = build_2d_sincos_position_embedding(cluster_coords, embed_dim=embed_dim)
    #             pe = cluster_pe.unsqueeze(0) # [1, N_v, C]
                
    #             # 将相对 PE 注入到当前簇的微环境特征中
    #             cluster_output = self.context_encoder(cluster_input + pe) 
    #             out_feat = cluster_output.squeeze(0) # [Patch_Num, C]
                
    #             transformed_features_list.append(out_feat)
    #             cluster_sizes.append(out_feat.size(0))
    #             cluster_ids.append(cluster_id)

    #         # 极端情况防范：如果当前样本没有提取出任何有效特征
    #         if not transformed_features_list:
    #             # 加上 1e-6 避免后续 normalize 时引发全零或 NaN 风险
    #             empty_feature = torch.zeros((1, prototype_features.size(-1)), device=x.device) + 1e-6
    #             bag_feature_list.append(empty_feature)
    #             continue
                
    #         output_features = torch.cat(transformed_features_list, dim=0) # [Total_patches, C]
            
    #         # ==========================================
    #         # 3. 计算底层 Cross-Attention 的原始得分
    #         # ==========================================
    #         Q = prototype_features[i].unsqueeze(0)  
    #         K_V = output_features.unsqueeze(0)      
            
    #         _, attn_weights = self.cross_attention(query=Q, key=K_V, value=K_V)
    #         weights = attn_weights.squeeze(0)
            
    #         patch_scores = weights.mean(dim=0)
    #         if patch_scores.dim() > 1:
    #             patch_scores = patch_scores.mean(dim=0)
                
    #         # ==========================================
    #         # 4. 自适应注意力调制 (Self-Modulation) - Top-3 版本
    #         # ==========================================
    #         scores_per_cluster = torch.split(patch_scores, cluster_sizes)
    #         cluster_target_scores = torch.stack([c_scores.mean() for c_scores in scores_per_cluster]) # [Num_clusters]
            
    #         # 🔴 1. 动态确定 K 值（防范极小切片簇数不足 3 个的情况）
    #         K = min(3, cluster_target_scores.size(0))
            
    #         # 🔴 2. 找到得分最高的 K 个簇的索引和值
    #         topk_vals, topk_indices = torch.topk(cluster_target_scores, k=K)
            
    #         # 🔴 3. 构建 Mask：将 Top-K 以外的簇的得分设为负无穷 (-inf)
    #         masked_scores = torch.full_like(cluster_target_scores, float('-inf'))
    #         masked_scores[topk_indices] = cluster_target_scores[topk_indices]
            
    #         # 🔴 4. 计算 Masked Softmax
    #         # 此时只有 Top-3 的簇会参与 Softmax 分配，其余 -inf 的 exp() 结果直接为 0
    #         temperature = 0.2
    #         cluster_multiplier = F.softmax(masked_scores / temperature, dim=0)
            
    #         # 让 Top-1 的乘数依然保持为 1.0，Top-2 和 Top-3 根据得分差按比例保留（比如 0.8, 0.4）
    #         cluster_multiplier = cluster_multiplier / cluster_multiplier.max()
            
    #         # 🟢 5. [强烈建议] 残差保底：防止非 Top-3 的簇发生“梯度断裂”
    #         # 给未入选的簇保留 5% 的微弱注意力，既压制了噪声，又保留了微环境上下文
    #         base_ratio = 0.05 
    #         cluster_multiplier = base_ratio + (1 - base_ratio) * cluster_multiplier
            
    #         # 将簇级的乘数“广播”到每个 Patch 上
    #         patch_multiplier_list = [c_mult.expand(c_size) for c_mult, c_size in zip(cluster_multiplier, cluster_sizes)]
    #         patch_multiplier = torch.cat(patch_multiplier_list, dim=0)
            
    #         # 调制原始得分
    #         modulated_patch_scores = patch_scores * patch_multiplier

    #         if not is_eval:
    #             print(f" [Self-Modulation] 样本 {i} | Top-{K} 簇 ID: {cluster_ids[topk_indices[0].item()]} (1st), {cluster_ids[topk_indices[1].item()] if K>1 else '-'} (2nd)")
    #             # print(f" 乘数分布: {cluster_multiplier.detach().cpu().numpy().round(3)}") # 调试时可开启

    #         # ==========================================
    #         # 5. 全局加权聚合 (Global Aggregation)
    #         # ==========================================
    #         attn_weights_norm = (modulated_patch_scores / (modulated_patch_scores.sum() + 1e-8)).unsqueeze(-1)
    #         bag_feature = torch.sum(output_features * attn_weights_norm, dim=0, keepdim=True) # [1, C]
            
    #         bag_feature_list.append(bag_feature)
            
    #     # ==========================================
    #     # 6. 整合最终输出
    #     # ==========================================
    #     bag_feature = torch.cat(bag_feature_list, dim=0) 
    #     bag_feature = F.normalize(bag_feature, dim=-1)
    #     bag_feature = bag_feature.unsqueeze(1) # [MB, 1, C]
        
    #     return bag_feature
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
    def commit_to_memory_bank(self, is_correct_list):
        """
        在获得预测结果并与标签比对后调用，双队列同步入库。
        """
        if not hasattr(self, 'batch_candidates') or not self.batch_candidates:
            return

        added_count = 0  # 🟢 [新增] 记录本次真正成功入库的特征数量

        with torch.no_grad():
            # 🟢 增加打包：同时遍历预测结果、均值候选、真实Patch候选
            for is_correct, feat_mean, feat_patch in zip(is_correct_list, self.batch_candidates, self.batch_patch_candidates):
                
                if is_correct and feat_mean is not None and feat_patch is not None:
                    ptr = self.bank_ptr.item()
                    
                    # 同步写入双库
                    self.memory_bank[ptr] = feat_mean
                    self.patch_memory_bank[ptr] = feat_patch # 🟢 写入真实样本库
                    
                    self.bank_ptr[0] = (ptr + 1) % self.memory_bank.size(0)
                    if ptr + 1 == self.memory_bank.size(0):
                        self.bank_is_full[0] = True
                        
                    added_count += 1  # 入库成功，计数加1
                        
        # ==========================================
        # 🟢 [新增] 打印队列状态信息 (仅在有数据入库时打印，防止刷屏)
        # ==========================================
        if True:
            total_capacity = self.memory_bank.size(0)
            current_ptr = self.bank_ptr.item()
            is_full = self.bank_is_full.item()
            
            # 计算当前实际有效的数据量 (如果满了就是满容量，没满就是指针位置)
            valid_size = total_capacity if is_full else current_ptr
            fill_ratio = (valid_size / total_capacity) * 100
            
            print(f"[Memory Bank] 本次批次入库 {added_count} 组精英特征.")
            print(f"  -> 当前库容量: {valid_size}/{total_capacity} ({fill_ratio:.1f}%) | 指针位置: {current_ptr} | 是否已满: {is_full}")

        # 结算完毕，清空候选区
        self.batch_candidates.clear()
        self.batch_patch_candidates.clear()
    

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

        # 1. 在执行前同步 GPU
        torch.cuda.synchronize()
        start_pool = time.perf_counter()

        # 执行原型池匹配
        indices, matching_loss = self._query_prototype_pool(x_list, mini_batch, is_eval)

        # 2. 在操作完成后同步 GPU，确保计算已完成
        torch.cuda.synchronize()
        end_pool = time.perf_counter()

        # 3. 测量包特征提取
        start_bag = time.perf_counter()
        bag_feature = self._get_bag_feature(x_list, indices, mini_batch, coords=coords, cluster=custer, is_eval=is_eval)
        torch.cuda.synchronize()
        end_bag = time.perf_counter()

        print(f"--- Vision Branch 耗时分析 ---")
        print(f"原型池匹配耗时: {end_pool - start_pool:.4f} 秒")
        print(f"包特征聚合耗时: {end_bag - start_bag:.4f} 秒")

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