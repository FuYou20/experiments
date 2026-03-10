import torch.nn as nn
import torch
import torch.nn.functional as F
import math
from .conch import tokenize, get_tokenizer
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

def visualize_and_extract_multi_cluster_batch_indices(
    all_coords_batch,
    cluster_dict_batch,
    density_threshold=98,
    bw_method=0.3,
    min_region_points=8
):
    """
    批处理版本的区域提取函数。
    【修改】：现在返回的是原始 all_coords 中的【下标 (Indices)】，而不是坐标本身。
    """
    
    batch_results_list = []
    viz_fig = None 

    for batch_idx, (all_coords, cluster_dict) in enumerate(zip(all_coords_batch, cluster_dict_batch)):
        
        # ======================================================
        # 1. 维度与数据清洗
        # ======================================================
        all_coords = np.asarray(all_coords)
        if all_coords.ndim == 3: all_coords = all_coords.squeeze(0)
        if all_coords.shape[0] == 2 and all_coords.shape[1] > 2: all_coords = all_coords.T
        
        # 🟢 【新增】生成全局索引数组 [0, 1, 2, ..., N-1]
        # 这是为了追踪每个点在原始 all_coords 中的位置
        global_indices = np.arange(len(all_coords))
            
        # ======================================================
        # 2. 可视化设置 (逻辑不变)
        # ======================================================
        is_viz_sample = False

        if is_viz_sample:
            fig, ax = plt.subplots(figsize=(12, 10), dpi=100)
            viz_fig = fig 
            ax.scatter(all_coords[:, 0], all_coords[:, 1], c="#E0E0E0", s=2, alpha=0.4, label="Background", zorder=1)
            ax.set_title(f"Sample {batch_idx} Visualization")
        else:
            fig, ax = plt.subplots() 
        
        colors = plt.cm.tab10.colors
        
        # 结果容器：{ 'cluster_id': [index_array_1, index_array_2], ... }
        expanded_indices_dict = {}

        for i, (cluster_id, coords) in enumerate(cluster_dict.items()):
            # 处理 Cluster 坐标格式
            if isinstance(coords, dict) and 'coords' in coords: coords = np.asarray(coords['coords'])
            else: coords = np.asarray(coords)
            if coords.ndim == 3: coords = coords.squeeze(0)
            
            if len(coords) == 0: continue

            color = colors[i % len(colors)]

            if is_viz_sample:
                ax.scatter(coords[:, 0], coords[:, 1], color=color, s=6, alpha=0.8, label=f"Cluster {cluster_id}", zorder=3)

            region_indices_list = [] # 🟢 存储的是下标 list

            if len(coords) > 3:
                try:
                    # KDE 计算
                    kde = gaussian_kde(coords.T, bw_method=bw_method)
                    xmin, ymin = coords.min(axis=0); xmax, ymax = coords.max(axis=0)
                    w, h = xmax - xmin, ymax - ymin
                    pad_x, pad_y = w * 0.2, h * 0.2

                    grid_size = 200
                    xi, yi = np.mgrid[xmin-pad_x : xmax+pad_x : grid_size*1j, ymin-pad_y : ymax+pad_y : grid_size*1j]
                    zi = kde(np.vstack([xi.ravel(), yi.ravel()])).reshape(xi.shape)
                    level = np.percentile(zi, density_threshold)

                    if is_viz_sample:
                        ax.contourf(xi, yi, zi, levels=[level, zi.max()], colors=[color], alpha=0.2, zorder=2)

                    cs = ax.contour(xi, yi, zi, levels=[level], colors=[color], linewidths=2, zorder=2)

                    # --- 区域提取 (提取下标) ---
                    for path in cs.collections[0].get_paths():
                        if len(path.vertices) < 10: continue
                        
                        # 1. Bounding Box 预筛选
                        poly_xmin, poly_ymin = path.vertices.min(axis=0)
                        poly_xmax, poly_ymax = path.vertices.max(axis=0)
                        
                        bbox_mask = (
                            (all_coords[:, 0] >= poly_xmin) & (all_coords[:, 0] <= poly_xmax) &
                            (all_coords[:, 1] >= poly_ymin) & (all_coords[:, 1] <= poly_ymax)
                        )
                        
                        candidate_points = all_coords[bbox_mask]
                        # 🟢 【新增】同步筛选下标
                        candidate_indices = global_indices[bbox_mask]

                        if len(candidate_points) == 0: continue

                        # 2. 精细判定 (Point in Polygon)
                        inside_mask = path.contains_points(candidate_points)
                        
                        # 🟢 【修改】提取的是下标，而不是坐标
                        # region_coords = candidate_points[inside_mask] # 旧逻辑
                        final_indices = candidate_indices[inside_mask]  # 新逻辑

                        if len(final_indices) >= min_region_points:
                            region_indices_list.append(final_indices)

                except Exception as e:
                    print(f"⚠️ Batch {batch_idx} {cluster_id} KDE error: {e}")
            
            expanded_indices_dict[cluster_id] = region_indices_list

        batch_results_list.append(expanded_indices_dict)

        if is_viz_sample:
            if len(all_coords) > 0 and all_coords[:, 1].max() > 0: ax.invert_yaxis()
            ax.set_aspect("equal")
            ax.legend(loc='upper right', fontsize='small')
        else:
            plt.close(fig)

    return viz_fig, batch_results_list

def merge_parameter(cfg, param):
    if cfg['opt_name'] == 'adam':
        merged_param = torch.cat([param[i] for i in range(cfg['pool_size'])], dim=0)
    else:
        raise NotImplementedError('Invalid optimizer')

    return merged_param
class SelfAttentionModule(nn.Module):
    def __init__(self, feature_dim, num_heads=1, dropout=0.1, has_residual=True, has_norm=True):
        """
        初始化自注意力模块
        
        Args:
            feature_dim (int): 输入特征的维度 (C)。如果是 Multi-head，需确保能被 num_heads 整除。
            num_heads (int): 注意力头的数量。
            dropout (float): Attention weights 的 dropout 概率。
            has_residual (bool): 是否包含残差连接 (x + attn(x))。
            has_norm (bool): 是否包含 LayerNorm (通常在残差之前或之后，这里采用 Pre-Norm 或 Post-Norm 均可，默认 Post-Norm)。
        """
        super(SelfAttentionModule, self).__init__()
        
        self.feature_dim = feature_dim
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads
        self.has_residual = has_residual
        self.has_norm = has_norm
        
        assert feature_dim % num_heads == 0, "feature_dim must be divisible by num_heads"
        
        # --- 可学习参数 (Q, K, V 投影) ---
        # 这些参数会在 .to(device) 或 .cuda() 调用时自动跟随模块移动
        self.q_proj = nn.Linear(feature_dim, feature_dim, bias=False)
        self.k_proj = nn.Linear(feature_dim, feature_dim, bias=False)
        self.v_proj = nn.Linear(feature_dim, feature_dim, bias=False)
        
        # 输出投影 (Multi-head 拼接后映射回原维度)
        self.out_proj = nn.Linear(feature_dim, feature_dim, bias=False)
        
        # Dropout 和 LayerNorm
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        if has_norm:
            self.layer_norm = nn.LayerNorm(feature_dim)
        else:
            self.layer_norm = None
            
        # 缩放系数 (sqrt(d_k))
        self.scale = math.sqrt(self.head_dim)

    def forward(self, x, mask=None):
        """
        前向传播
        
        Args:
            x (Tensor): 输入张量，形状为 [Batch, Seq_Len, Dim] 或 [Seq_Len, Dim] (会自动 unsqueeze)
            mask (Tensor, optional): 注意力掩码，形状广播至 [Batch, Heads, Seq_Len, Seq_Len]
            
        Returns:
            Tensor: 输出张量，形状与输入 x 相同
        """
        # 1. 确保输入维度为 3D [B, N, C]
        original_shape = x.shape
        if x.dim() == 2:
            x = x.unsqueeze(0)  # [N, C] -> [1, N, C]
        
        # 🔴 关键：确保参数在与输入相同的设备上
        # 虽然 PyTorch 通常自动处理，但在动态设备切换场景下显式确认更安全
        target_device = x.device
        if self.q_proj.weight.device != target_device:
            self.to(target_device)
        
        B, N, C = x.shape
        
        # 2. 线性投影
        q = self.q_proj(x)  # [B, N, C]
        k = self.k_proj(x)  # [B, N, C]
        v = self.v_proj(x)  # [B, N, C]
        
        # 3. 多头拆分 (如果 num_heads > 1)
        if self.num_heads > 1:
            # [B, N, C] -> [B, N, num_heads, head_dim] -> [B, num_heads, N, head_dim]
            q = q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
            v = v.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        else:
            # 单头保持 [B, N, C]，为了统一计算，增加一个维度视为 [B, 1, N, C]
            q = q.unsqueeze(1)
            k = k.unsqueeze(1)
            v = v.unsqueeze(1)
            # 此时 head_dim 等同于 C
        
        # 4. 计算 Attention Scores: (Q @ K^T) / sqrt(d_k)
        # [B, H, N, D] @ [B, H, D, N] -> [B, H, N, N]
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        
        # 5. 应用 Mask (如果有)
        if mask is not None:
            # 假设 mask 是 0 (保留) 和 -inf (屏蔽)，或者 boolean
            if mask.dtype == torch.bool:
                # 将 True 的位置设为 -inf
                scores = scores.masked_fill(~mask.unsqueeze(1), float('-inf'))
            else:
                scores = scores + mask
                
        # 🔴 关键修复：数值稳定性 (Softmax Stability)
        # 减去每一行的最大值，防止 exp 溢出
        scores = scores - torch.max(scores, dim=-1, keepdim=True)[0]
        
        # 6. Softmax & Dropout
        attn_weights = F.softmax(scores, dim=-1)
        if self.dropout is not None:
            attn_weights = self.dropout(attn_weights)
            
        # 7. 加权求和: Attn @ V
        # [B, H, N, N] @ [B, H, N, D] -> [B, H, N, D]
        out = torch.matmul(attn_weights, v)
        
        # 8. 多头合并
        if self.num_heads > 1:
            # [B, H, N, D] -> [B, N, H, D] -> [B, N, C]
            out = out.transpose(1, 2).contiguous().view(B, N, C)
        else:
            # 去掉添加的头维度 [B, 1, N, C] -> [B, N, C]
            out = out.squeeze(1)
            
        # 9. 输出投影
        out = self.out_proj(out)
        
        # 10. 残差连接 & 层归一化
        if self.has_residual:
            out = out + x
            
        if self.has_norm:
            out = self.layer_norm(out)
            
        # 恢复原始形状 (如果输入是 2D)
        if len(original_shape) == 2:
            out = out.squeeze(0)
            
        return out

from sklearn.metrics import silhouette_score
def simple_kmeans_torch(X, k, max_iters=100, tol=1e-4):
    """
    一个简单的 PyTorch GPU 版 K-Means 实现。
    """
    # X: [N, Dim]
    n_samples, n_features = X.shape
    
    # 1. 随机初始化质心 (K-Means++)
    # 这里为了速度使用随机选择，数据量大时效果差别不大
    random_indices = torch.randperm(n_samples, device=X.device)[:k]
    centroids = X[random_indices].clone()
    
    for i in range(max_iters):
        # 2. 计算距离矩阵 (利用广播机制)
        # centroids: [K, C], X: [N, C] -> dists: [N, K]
        dists = torch.cdist(X, centroids)
        
        # 3. 分配标签
        labels = torch.argmin(dists, dim=1)
        
        # 4. 更新质心
        new_centroids = torch.zeros_like(centroids)
        unique_labels, counts = torch.unique(labels, return_counts=True)
        
        # 这是一个scatter_add的高效实现
        # 注意：这里需要处理可能有空簇的情况
        for l in unique_labels:
            mask = (labels == l)
            new_centroids[l] = X[mask].mean(dim=0)
            
        # 5. 检查收敛
        shift = torch.norm(new_centroids - centroids)
        centroids = new_centroids
        if shift < tol:
            break
            
    return labels, centroids
import torch
import torch.nn.functional as F
from sklearn.metrics import silhouette_score

def process_wsi_clustering_v2(x_list, coords, min_k=2, max_k=5, top_k_percent=0.05):
    """
    针对 CONCH 特征优化的聚类函数（基于余弦相似度）
    改动：返回 Top-K 的物理坐标 (Coordinates) 而非下标 (Indices)
    """
    results = []
    
    for idx, (feat_tensor, coord_tensor) in enumerate(zip(x_list, coords)):
        # 1. 预处理与 L2 归一化
        X = feat_tensor.squeeze(0)  # [N, 512]
        # 【新增】处理坐标张量，去除 Batch 维度，变成 [N, 2]
        C = coord_tensor.squeeze(0) 
        
        # 对每一个 Patch 向量进行归一化，使其模长为 1
        X_norm = F.normalize(X, p=2, dim=1) 
        
        N = X_norm.shape[0]
        
        # 2. 寻找最佳 K 值 (逻辑保持不变)
        best_k = min_k
        if min_k < max_k:
            sample_n = min(5000, N)
            # 随机采样
            rand_idx = torch.randperm(N, device=X.device)[:sample_n]
            X_subset = X_norm[rand_idx]
            X_subset_np = X_subset.cpu().numpy()
            
            best_score = -1
            for k in range(min_k, max_k + 1):
                # 注意：simple_kmeans_torch 需要你之前定义好的函数
                labels_tmp, _ = simple_kmeans_torch(X_subset, k) 
                # 计算轮廓系数
                try:
                    score = silhouette_score(X_subset_np, labels_tmp.cpu().numpy())
                except:
                    score = -1
                
                if score > best_score:
                    best_score, best_k = score, k
        
        # 3. 全量聚类
        # 在 L2 归一化空间做 K-means，等价于余弦聚类
        final_labels, final_centroids = simple_kmeans_torch(X_norm, best_k)
        
        wsi_result = {}
        for k_idx in range(best_k):
            mask = (final_labels == k_idx)
            cluster_indices = torch.nonzero(mask).squeeze(1)
            
            if cluster_indices.numel() == 0: continue
                
            # 4. 计算 Top-K：筛选余弦相似度最高的样本
            cluster_feats = X_norm[cluster_indices]
            centroid = final_centroids[k_idx].unsqueeze(0)
            
            # 计算余弦相似度 (矩阵乘法)
            cos_sim = torch.mm(cluster_feats, centroid.t()).squeeze()
            
            num_top = max(1, int(cluster_indices.numel() * top_k_percent))
            
            # 取相似度最高的 (descending=True)
            _, sorted_local_idx = torch.sort(cos_sim, descending=True)
            
            # 获取在当前 WSI 中的全局下标
            top_global_indices = cluster_indices[sorted_local_idx[:num_top]]
            
            # ==========================================================
            # 【核心修改】将下标转换为坐标
            # ==========================================================
            # 1. 确保下标和坐标张量在同一个设备上 (通常 coords 在 CPU)
            indices_on_device = top_global_indices.to(C.device)
            
            # 2. 使用下标从坐标张量中切片提取
            top_coords = C[indices_on_device] # Shape: [num_top, 2]
            
            # 3. 存入结果 (转为 CPU Tensor，方便后续保存或可视化)
            wsi_result[f'c{k_idx}'] = top_coords.cpu()
            
        results.append(wsi_result)
        
        
    return results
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
def replace_indices_with_coords(cluster_dict, all_coords):
    """
    将字典中的下标索引替换为实际坐标。
    
    Args:
        cluster_dict (dict): {'c0': tensor([idx1, idx2...]), ...}
        all_coords (Tensor): 形状为 [N, 2] 的全部坐标张量
        
    Returns:
        dict: {'c0': tensor([[x1, y1], [x2, y2]...]), ...}
    """
    coords_dict = {}
    
    # 确保 all_coords 是 Tensor
    if not isinstance(all_coords, torch.Tensor):
        all_coords = torch.tensor(all_coords)

    for cluster_key, indices in cluster_dict.items():
        # 1. 确保下标是 Long 类型 (int64)
        indices = indices.long()
        
        # 2. 设备对齐：将下标移动到与 coords 相同的设备上 (CPU 或 GPU)
        # 这是为了防止 coords 在 CPU 而 indices 在 GPU 导致的报错
        indices = indices.to(all_coords.device)
        
        # 3. 核心步骤：高级索引 (Advanced Indexing)
        # 直接使用 indices 数组从 all_coords 中提取对应行
        selected_coords = all_coords[indices]
        
        # 4. 存入新字典
        coords_dict[cluster_key] = selected_coords
        
    return coords_dict

import torch
import numpy as np

import torch
import numpy as np

import torch.nn.functional as F

import torch
import torch.nn.functional as F

def concat_region_tokens_1(x_list, batch_cluster_indices, pool_ratio=2):

    new_x_list = []

    for i in range(len(x_list)):

        feat = x_list[i]                 # [1, N, 512]
        clusters = batch_cluster_indices[i]

        feat_squeezed = feat.squeeze(0) # [N, 512]
        feat_len = feat_squeezed.shape[0]

        # -------- 1 平均池化原始 token --------
        N, C = feat_squeezed.shape

        if pool_ratio > 1:

            pad = (pool_ratio - (N % pool_ratio)) % pool_ratio
            if pad > 0:
                padding = torch.zeros(pad, C, device=feat.device)
                feat_squeezed = torch.cat([feat_squeezed, padding], dim=0)

            feat_pooled = feat_squeezed.view(-1, pool_ratio, C).mean(dim=1)

        else:
            feat_pooled = feat_squeezed

        feat_pooled = feat_pooled.unsqueeze(0)  # [1, N_pool, 512]

        # -------- 2 提取 region token (不做池化) --------
        region_tokens = []

        for cluster_name, region_list in clusters.items():

            for region_indices in region_list:

                idx_tensor = torch.as_tensor(
                    region_indices,
                    dtype=torch.long,
                    device=feat.device
                )

                idx_tensor = idx_tensor[idx_tensor < feat_len]

                if idx_tensor.numel() == 0:
                    continue

                region_feats = feat.squeeze(0)[idx_tensor]  # [k, 512]

                region_tokens.append(region_feats)

        # -------- 3 拼接 --------
        if len(region_tokens) > 0:

            all_regions = torch.cat(region_tokens, dim=0).unsqueeze(0)

            combined_feat = torch.cat(
                [feat_pooled, all_regions],
                dim=1
            )
            # combined_feat = all_regions

            new_x_list.append(combined_feat)

        else:

            new_x_list.append(feat_pooled)

    return new_x_list

def concat_region_tokens(x_list, batch_cluster_indices, enhancement_factor=2.0):
    new_x_list = []
    
    for i in range(len(x_list)):
        feat = x_list[i]  # [1, N, 512]
        clusters = batch_cluster_indices[i]
        region_tokens = []
        feat_squeezed = feat.squeeze(0) 
        feat_len = feat_squeezed.shape[0]

        for cluster_name, region_list in clusters.items():
            for region_indices in region_list:
                idx_tensor = torch.as_tensor(region_indices, dtype=torch.long, device=feat.device)
                idx_tensor = idx_tensor[idx_tensor < feat_len]
                
                count = idx_tensor.numel()
                if count == 0: continue
                
                # 提取该区域的所有 Patch 特征 [count, 512]
                region_feats = feat_squeezed[idx_tensor]
                
                # --- 核心增强逻辑 ---
                # 1. 平均特征 (Mean): 代表区域的整体背景
                mean_token = region_feats.mean(dim=0, keepdim=True)
                
                # 2. 最大值特征 (Max): 代表区域内最具显著性的病理信号
                max_token, _ = region_feats.max(dim=0, keepdim=True)
                
                # 3. 混合与增强: 
                # 我们将 Mean 和 Max 融合，并乘以增强因子，让其模长在向量空间中更突出
                combined_token = (mean_token + max_token) / 2.0
                
                # 4. 信号加成 (Scalar Multiplication)
                # 这会改变该 Token 在 Attention 计算时的归一化权重
                enhanced_token = combined_token * enhancement_factor
                
                region_tokens.append(enhanced_token)

        if len(region_tokens) > 0:
            all_regions = torch.cat(region_tokens, dim=0).unsqueeze(0)
            
            # 在拼接处，我们可以插入一个微小的“边界标识”（可选）
            # 或者直接拼接
            combined_feat = torch.cat([feat, all_regions], dim=1)
            new_x_list.append(combined_feat)
        else:
            new_x_list.append(feat)
            
    return new_x_list
def inspect_x_list(x_list, stage_name="Before"):
    print(f"\n{'='*20} {stage_name} Concat {'='*20}")
    print(f"List Length (Batch Size): {len(x_list)}")
    
    if len(x_list) > 0:
        # 获取第一项和最后一项作为样本
        for i in [0, -1]:
            sample = x_list[i]
            print(f"Sample [{i}] -> Shape: {sample.shape}, Device: {sample.device}, Dtype: {sample.dtype}")
        
        # 检查是否所有 Tensor 的特征维度 (dim=1) 都是一致的
        all_dim1 = [t.shape[1] for t in x_list]
        print(f"Feature dims (dim 1) in batch: {set(all_dim1)}")
        
        # 统计总的 Patch 数量（所有样本加起来）
        total_patches = sum([t.shape[0] for t in x_list])
        print(f"Total patches in this batch: {total_patches}")
    print(f"{'='*50}\n")

# --- 使用方法 ---
# inspect_x_list(x_list, "Before")
# x_list = concat_region_tokens(x_list=x_list, batch_cluster_indices=final_results)
# inspect_x_list(x_list, "After")
class QPMIL_VL(nn.Module):
    """
    The first VL-based framework with Queryable Prototype MIL, QPMIL-VL, specially for incremental WSI classification.
    Paper: https://arxiv.org/abs/2410.10573
    """
    def __init__(self, cfg, base_model, device, key, prompt, tunable_v, current_ensemble_classes, train_key_frequency,context_encoder):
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
        self.self_model = SelfAttentionModule(
        feature_dim=512, 
        num_heads=8, 
        dropout=0.1,
        has_residual=True,
        has_norm=True
    ).to(device)
        self.context_encoder = context_encoder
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

    def _query_prototype_pool(self, x_list, mini_batch, eval):
        """
        Prototype Pool
        Adapted from L2P: https://github.com/JH-LEE-KR/l2p-pytorch

        :param x_list: [Tensor(B=1, N, C), ], list of multiple WSI samples.
        :param mini_batch: the mini-batch size.
        :param eval:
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
        if not eval and self.cfg['task_num'] > 1:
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
        if eval:
            matching_loss = None
        else:
            matched_key = merged_key[indices]
            matched_key = matched_key / matched_key.norm(dim=-1, keepdim=True)
            q_vecs = q_vecs.unsqueeze(1).repeat(1, self.cfg['match_size'], 1)
            matching_loss = 1 - ((q_vecs * matched_key) / (mini_batch * self.cfg['match_size'])).sum()

        return indices, matching_loss

    def _get_bag_feature(self, x_list, indices, mini_batch):
        """
        Prototype-guided Aggregation
        Adapted from TOP: https://github.com/miccaiif/TOP

        :param x_list: [Tensor(B=1, N, C), ], list of multiple WSI samples.
        :param indices: Tensor(MB, match_size), the matching indices.
        :param mini_batch: the mini-batch size.
        :return: bag-level feature: Tensor(MB, 1, C).
        """
        embedding, tokenized_prompts = self.prompt_learner(indices, mini_batch)
        prototype_features = self.text_encoder(embedding, tokenized_prompts)
        prototype_features = prototype_features / prototype_features.norm(dim=-1, keepdim=True)
        prototype_features = prototype_features.view(mini_batch, self.cfg['match_size'], -1) # [MB, match_size, C]

        bag_feature_list = []
        K_pooling = 1000

        # 设定 K
        TARGET_K = 1000 
        for i, x in enumerate(x_list):
            x = x.squeeze()
            x_norm = x / x.norm(dim=-1, keepdim=True)
            scaled_cos_sim_matrix = self.cfg['csm_logit_scale'] * x_norm @ prototype_features[i].t() # [N, match_size]
            weighted_aggregation_matrix = torch.softmax(scaled_cos_sim_matrix, dim=0)
            bag_feature = torch.mean(weighted_aggregation_matrix.t() @ x, dim=0, keepdim=True) # [1, C]
            bag_feature_list.append(bag_feature)
        bag_feature = torch.cat(bag_feature_list, dim=0) # [MB, C]
        bag_feature = bag_feature / bag_feature.norm(dim=-1, keepdim=True)
        bag_feature = bag_feature.unsqueeze(1) # [MB, 1, C]

        return bag_feature

        # for i, x in enumerate(x_list):
        #     # ================= [维度修复核心] =================
        #     # 原始 x 可能是 [1, N, C] 或 [N, C]
            
        #     # 1. 安全降维：只去掉第0个维度（Batch维度）
        #     if x.dim() == 3 and x.shape[0] == 1:
        #         x = x.squeeze(0) # [N, C]
            
        #     # 2. 形状保护：如果 N=1，squeeze可能会把它变成 [C]，必须恢复成 [1, C]
        #     if x.dim() == 1:
        #         x = x.unsqueeze(0)
                
        #     # 3. 再次确认：必须是 [N, C]
        #     if x.dim() != 2:
        #         # 最后的防线：打印调试信息
        #         print(f"Error Shape: {x.shape}") 
        #         raise ValueError("x shape is weird!")
        #     # ================================================

        #     # 获取当前 Patch 数量 N
        #     num_patches = x.shape[0]
            
        #     # 动态 K：如果 N < 10，就取 N
        #     # current_k = len(x) * 0.05
        #     # current_k = int(current_k)
        #     current_k = min(TARGET_K, num_patches)
            
        #     # 归一化
        #     x_norm = x / x.norm(dim=-1, keepdim=True)
            
        #     # 计算相似度 [N, match_size]
        #     # 这里必须保证结果是二维的
        #     proto = prototype_features[i] # [match_size, C]
        #     scaled_cos_sim_matrix = self.cfg['csm_logit_scale'] * (x_norm @ proto.t())
            
        #     # 调试打印 (如果还报错，把这行注释打开，看看是不是变成了 [8])
        #     # if scaled_cos_sim_matrix.dim() != 2:
        #     #     print(f"Sim Matrix collapsed! Shape: {scaled_cos_sim_matrix.shape}")
            

        #     # Top-K Pooling
        #     # 在 dim=0 (Patch维度) 上取 topk
        #     topk_logits, topk_indices = torch.topk(scaled_cos_sim_matrix, k=current_k, dim=0)

        #     # 取特征 [K, match_size, C]
        #     topk_features = x[topk_indices] 
        #     feat_seq = topk_features.permute(1, 0, 2)
        #     feat_seq_enhanced = self.context_encoder(feat_seq)
        #     topk_features_enhanced = feat_seq_enhanced.permute(1, 0, 2)
            

        #     # Softmax & 聚合
        #     topk_weights = torch.softmax(topk_logits, dim=0) # [K, match_size]
        #     # proto_specific_features = (topk_features * topk_weights.unsqueeze(-1)).sum(dim=0) # [match_size, C]
        #     proto_specific_features = (topk_features_enhanced * topk_weights.unsqueeze(-1)).sum(dim=0)

        #     # 全局平均
        #     bag_feature = torch.mean(proto_specific_features, dim=0, keepdim=True) # [1, C]

        #     bag_feature_list.append(bag_feature)
        # bag_feature = torch.cat(bag_feature_list, dim=0) # [MB, C]
        # bag_feature = bag_feature / bag_feature.norm(dim=-1, keepdim=True)
        # bag_feature = bag_feature.unsqueeze(1) # [MB, 1, C]

        # return bag_feature

    def _compute_class_sim_loss(self, enhanced_class_feature): # class similarity loss
        features = enhanced_class_feature[0]
        n_cls = features.shape[0]
        cos_sim = features @ features.permute(1, 0)
        cos_sim += 1
        class_sim_loss = cos_sim[~torch.eye(n_cls, dtype=torch.bool, device=self.device)].mean()

        return class_sim_loss

    def forward(self, x_list, coords=None,eval=False):
        """
        :param x_list: [Tensor(B=1, N, C), ], list of multiple WSI samples.
        :param eval:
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
        print(x_list[0].device,coords[0].device)
        
        # 聚类，获得 zhixin
    #     clustered_indices = process_wsi_clustering_v2(
    #     x_list, coords, 
    #     min_k=4, max_k=6, 
    #     top_k_percent=0.05
    # )
    
        
        
    # 打印结果查看
       
        # 2. 调用函数
        # fig, final_results = visualize_and_extract_multi_cluster_batch_indices(
        #     all_coords_batch=coords,  # 列表，每个元素是 (N, 2)
        #     cluster_dict_batch=clustered_indices,  # 列表，每个元素是 dict
        #     density_threshold=98
        # )
        
        # print("Type:", type(final_results))
        # if len(final_results) > 0:
        #     sample = final_results[0]
        #     # print("Sample Type:", type(sample))
        #     # print("Sample Keys:", sample.keys())
            
        #     # 打印第一个 key 的值类型
        #     first_key = list(sample.keys())[0]
        #     first_val = sample[first_key]
        #     # print(f"Value type for {first_key}:", type(first_val))
        #     # print(f"Content for {first_key}:", first_val)
        # # for w in final_results:
        # #     print('wsi')
        # #     for c in w:
        # #         print('簇',w[c])
        # #         rs =  w[c]
        # #         for r in rs:
        # #             print(len(r))
        # inspect_x_list(x_list, "Before")
        # x_list = concat_region_tokens(x_list=x_list, batch_cluster_indices=final_results)
        # inspect_x_list(x_list, "After")

                
        
        
        
        
        

        # Vision Branch (QPMIL)
        indices, matching_loss = self._query_prototype_pool(x_list, mini_batch, eval) # Prototype Pool [MB, match_size]
        bag_feature = self._get_bag_feature(x_list, indices, mini_batch) # Prototype-guided Aggregation  [MB, 1, C]

        # Language Branch (CFE)
        enhanced_class_feature = self.tunable_v_learner(self.prompt_learner.class_ensemble_feature) # Tunable Vector [num_cls, C]
        enhanced_class_feature = enhanced_class_feature.unsqueeze(0).repeat(mini_batch, 1, 1) # [MB, num_cls, C]
        enhanced_class_feature = enhanced_class_feature / enhanced_class_feature.norm(dim=-1, keepdim=True)

        # compute logits
        logit_scale = self.logit_scale.exp()
        logits = logit_scale * (bag_feature * enhanced_class_feature).sum(-1) # [MB, num_cls]

        if eval: # eval
            return logits.float(), indices
        else: # train
            # class similarity loss
            class_sim_loss = self._compute_class_sim_loss(enhanced_class_feature)
            loss_dict = {
                'matching_loss': matching_loss.float(),
                'class_sim_loss': class_sim_loss.float()
            }

            feature_dict = {
                'image': bag_feature.float().squeeze(1),
                'text': enhanced_class_feature.float()
            }

            return logits.float(), loss_dict, indices, feature_dict