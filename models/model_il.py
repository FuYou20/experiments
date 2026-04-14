import torch.nn as nn
import torch
import torch.nn.functional as F
import math
from .conch import tokenize, get_tokenizer
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

import os
from fast_pytorch_kmeans import KMeans as PyTorchKMeans
from sklearn.metrics import silhouette_score


import math
import torch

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


def get_top_indices_around_prototypes_plan_b(X_tensor, prototypes, top_percent_array):
    """
    方案 B：互斥分配 + 独立 Top-K 提取 (Hard Assignment)
    支持为每个聚类簇单独设置提取比例 (例如传入 1x4 的数组)。
    
    参数:
    - X_tensor: [N, D] 实例特征张量
    - prototypes: [K, D] 原型张量
    - top_percent_array: 长度为 K 的数组 (List/Tensor/Numpy)，例如 [0.01, 0.02, 0.005, 0.008]
    """
    if X_tensor.dim() > 2:
        X_tensor = X_tensor.reshape(X_tensor.shape[0], -1)
        
    N, D = X_tensor.shape
    K, D_p = prototypes.shape
    
    # ==========================================
    # 1. 动态处理和校验 top_percent_array
    # ==========================================
    # 无论传入的是 list 还是 numpy，统一转为 PyTorch Tensor 并放到同一设备上
    if isinstance(top_percent_array, (list, tuple)):
        top_percent_array = torch.tensor(top_percent_array, device=X_tensor.device)
    elif isinstance(top_percent_array, np.ndarray):
        top_percent_array = torch.from_numpy(top_percent_array).to(X_tensor.device)
        
    # .view(-1) 可以无视 1x4 还是 4 的形状，统一拍平为长度为 4 的一维向量
    top_percent_array = top_percent_array.view(-1) 
    
    # 确保设定的比例数量与原型的数量严丝合缝
    assert top_percent_array.numel() == K, f"设定的比例数量 ({top_percent_array.numel()}) 必须等于原型簇的数量 K ({K})！"
    # ==========================================
    
    X_normalized = F.normalize(X_tensor, p=2, dim=-1)
    prototypes_normalized = F.normalize(prototypes, p=2, dim=-1)
    
    # 计算全局相似度 [N, K]
    sim_matrix = torch.mm(X_normalized, prototypes_normalized.t())
    
    # Hard Assignment (互斥分配核心)
    # 找到每个 Patch 最匹配的原型 ID
    patch_assignments = torch.argmax(sim_matrix, dim=1)
    
    all_top_indices_dict = {}
    
    for k in range(K):
        # 找出分配给当前原型 k 的所有 Patch 的局部索引
        mask_k = (patch_assignments == k)
        indices_k = torch.nonzero(mask_k).squeeze(-1) 
        
        if len(indices_k) == 0:
            # 如果极端情况下这个原型没有抢到任何 Patch
            all_top_indices_dict[k] = np.array([], dtype=np.int64)
            continue
            
        # 获取这些候选 Patch 对当前原型的相似度得分
        sim_scores_k = sim_matrix[indices_k, k]
        
        # ==========================================
        # 2. 计算当前簇专属的提取数量
        # ==========================================
        current_percent = top_percent_array[k].item() # 取出第 k 个簇的专属比例
        num_top_k = max(1, int(N * current_percent))  # 基于当前比例计算数量
        
        # 动态调整：如果分给这个簇的候选 Patch 数量不足 num_top_k，就全拿
        actual_k = min(num_top_k, len(indices_k))
        # ==========================================
        
        # 在专属领地内取 Top-K
        _, local_top_idx = torch.topk(sim_scores_k, k=actual_k, largest=True, sorted=False)
        
        # 将局部索引映射回全局索引
        global_top_idx = indices_k[local_top_idx]
        all_top_indices_dict[k] = global_top_idx.cpu().numpy()
        
    return all_top_indices_dict



def get_top_indices_around_prototypes_sinkhorn(X_tensor, prototypes, top_percent_array, eps=0.05, iterations=3):
    """
    方案 Sinkhorn：基于最优传输的互斥分配 + 独立 Top-K 提取
    
    参数:
    - X_tensor: [N, D] 实例特征
    - prototypes: [K, D] 原型
    - top_percent_array: [K] 设定的每个簇的提取比例
    - eps: Sinkhorn 熵正则化系数 (越小越接近硬分配，越大越平滑)
    - iterations: Sinkhorn 迭代次数 (通常 3-10 次即可收敛)
    """
    if X_tensor.dim() > 2:
        X_tensor = X_tensor.reshape(X_tensor.shape[0], -1)
    
    N, D = X_tensor.shape
    K, _ = prototypes.shape

    # 1. 处理 top_percent_array 并计算目标边际分布 (Target Marginals)
    if isinstance(top_percent_array, (list, tuple)):
        top_percent_array = torch.tensor(top_percent_array, device=X_tensor.device)
    elif isinstance(top_percent_array, np.ndarray):
        top_percent_array = torch.from_numpy(top_percent_array).to(X_tensor.device).float()
    
    top_percent_array = top_percent_array.view(-1)
    
    # 每个原型期望占据的权重比例 (作为列边际分布)
    # 我们希望列之和等于 top_percent_array 占总提取比例的分配
    target_c = top_percent_array / top_percent_array.sum() 

    # 2. 计算余弦相似度矩阵 [N, K]
    X_normalized = F.normalize(X_tensor, p=2, dim=-1)
    prototypes_normalized = F.normalize(prototypes, p=2, dim=-1)
    sim_matrix = torch.mm(X_normalized, prototypes_normalized.t()) # 范围 [-1, 1]

    # 3. Sinkhorn-Knopp 迭代
    # 将相似度转化为“指派代价”的指数形式
    # Q 是传输矩阵，初始为 exp(sim/eps)
    Q = torch.exp(sim_matrix / eps).t() # 转置为 [K, N] 方便处理计算
    sum_Q = torch.sum(Q)
    Q /= sum_Q

    for _ in range(iterations):
        # 行归一化 (强制满足每个原型的目标比例)
        sum_rows = torch.sum(Q, dim=1, keepdim=True)
        Q /= sum_rows
        Q *= target_c.view(-1, 1)

        # 列归一化 (强制每个 Patch 的总权重相等)
        sum_cols = torch.sum(Q, dim=0, keepdim=True)
        Q /= sum_cols
        Q /= N # 每个 Patch 分配 1/N 的权重

    # 此时 Q 的形状是 [K, N]，表示每个 Patch 分配给每个簇的“优化后得分”
    # 我们将其转回 [N, K]
    Q = Q.t() 

    # 4. 基于 Sinkhorn 结果进行硬分配
    # 尽管 Sinkhorn 是软分配，但在提取索引时，我们通常取概率最大的那个
    patch_assignments = torch.argmax(Q, dim=1)
    
    all_top_indices_dict = {}

    for k in range(K):
        # 找出经过 Sinkhorn 优化后归属于原型 k 的 Patch
        mask_k = (patch_assignments == k)
        indices_k = torch.nonzero(mask_k).squeeze(-1)
        
        if len(indices_k) == 0:
            all_top_indices_dict[k] = np.array([], dtype=np.int64)
            continue

        # 在该簇领地内，根据 Sinkhorn 得分 Q 取 Top-K
        # 注意：这里用 Q[indices_k, k] 而不是原始 sim_matrix，因为 Q 包含了全局分布的优化
        val_k = Q[indices_k, k]
        
        current_percent = top_percent_array[k].item()
        num_top_k = max(1, int(N * current_percent))
        actual_k = min(num_top_k, len(indices_k))

        _, local_top_idx = torch.topk(val_k, k=actual_k, largest=True, sorted=False)
        
        global_top_idx = indices_k[local_top_idx]
        all_top_indices_dict[k] = global_top_idx.cpu().numpy()
        
    return all_top_indices_dict
def gpu_clustering_core_centroid_auto_cosine(X_tensor, min_k=4, max_k=5, top_percent=0.008, text_centroids=None):
    """
    修改版：支持纯数据驱动(自动找K) 和 文本先验引导(固定K) 两种模式
    (设备自适应版：不再强行移动设备，直接使用输入 Tensor 所在的 Device)
    
    参数:
    - X_tensor: 传入的特征张量 (PyTorch Tensor, shape: [N, D] 或更高维)
    - min_k: 最小聚类数 (Auto Mode)
    - max_k: 最大聚类数 (Auto Mode)
    - top_percent: 用于计算Core Centroid时，选取的Top比例
    - text_centroids: 文本引导的初始质心 (PyTorch Tensor, shape: [K, D])
    
    返回:
    1. X_plot (numpy.ndarray): 降维到2D后的样本坐标 [N, 2]
    2. labels_plot (numpy.ndarray): 样本对应的聚类标签 [N]
    3. centroids_plot (numpy.ndarray): 降维到2D后的核心质心坐标 [K, 2]
    4. cluster_info (dict): 包含每个簇的统计信息的字典 
    5. all_top_indices_dict (dict): 每个簇最靠近质心的 Top 样本的全局索引
    6. score_history (list): Auto模式下的轮廓系数得分记录
    7. core_centroids_high_dim (torch.Tensor): 重新计算后的高维“核心质心”特征向量 [K, D]
    """
    # 1. Check Data
    if not isinstance(X_tensor, torch.Tensor):
        raise TypeError("⚠️ Input X_tensor must be a PyTorch Tensor.")
        
    # [修改点] 动态获取设备，不再重新分配
    device = X_tensor.device 
    

    # 直接使用传入的 Tensor
    X = X_tensor 

    # Flatten and [CRITICAL] L2 Normalize
    if X.dim() > 2: X = X.reshape(X.shape[0], -1)
    X = F.normalize(X, p=2, dim=1) 
   

    score_history = []

    # ======================================================
    # 分支 A：使用文本引导初始化 (Text-Guided Initialization)
    # ======================================================
    if text_centroids is not None:
   
        # 将 text_centroids 同步到 X 所在的相同设备
        text_centroids = text_centroids.to(device)
        # 确保文本向量也进行了归一化
        text_centroids = F.normalize(text_centroids, p=2, dim=1) 
        
        best_k = text_centroids.shape[0]
       

        # --- 手写 PyTorch 余弦 K-Means 迭代过程 ---
        centroids = text_centroids.clone()
        max_iters = 100
        for iteration in range(max_iters):
            sim_matrix = torch.mm(X, centroids.t())
            labels = torch.argmax(sim_matrix, dim=1)
            
            new_centroids = torch.zeros_like(centroids)
            for k in range(best_k):
                mask = (labels == k)
                if mask.sum() > 0:
                    new_centroids[k] = X[mask].mean(dim=0)
                else:
                    new_centroids[k] = centroids[k] # 处理空簇情况
            
            new_centroids = F.normalize(new_centroids, p=2, dim=1)
            
            if torch.allclose(centroids, new_centroids, atol=1e-4):
                
                break
            centroids = new_centroids
            
        original_centroids = centroids
        
    # ======================================================
    # 分支 B：原来的全自动寻找最佳 K 值逻辑
    # ======================================================
    else:
        print(f"🔍 [Auto Mode] Searching for optimal K (range {min_k}-{max_k})...")
        n_samples = X.shape[0]
        X_subset = X[torch.randperm(n_samples)[:5000]] if n_samples > 5000 else X
        best_k, best_score = min_k, -1

        for k in range(min_k, max_k + 1):
            kmeans_temp = PyTorchKMeans(n_clusters=k, mode='euclidean', verbose=0)
            labels_temp = kmeans_temp.fit_predict(X_subset)
            score = silhouette_score(X_subset.cpu().numpy(), labels_temp.cpu().numpy())
            score_history.append(score)
            
            if score > best_score:
                best_score = score
                best_k = k

       
        kmeans = PyTorchKMeans(n_clusters=best_k, mode='euclidean', verbose=0)
        labels = kmeans.fit_predict(X) 
        original_centroids = kmeans.centroids

    # ======================================================
    # 计算 Core Centroids 和 PCA
    # ======================================================
    X_mean = X.mean(dim=0)
    X_centered = X - X_mean
    U, S, V = torch.pca_lowrank(X_centered, q=2, center=False, niter=2)
    X_pca = torch.matmul(X_centered, V[:, :2]) 

    
    core_centroids_high_dim, cluster_info, all_top_indices_dict = [], {}, {}

    for i in range(best_k):
        mask = (labels == i)
        indices = torch.nonzero(mask).squeeze()
        
        if indices.dim() == 0:
            indices = indices.unsqueeze(0)
            
        if indices.numel() == 0: continue
            
        features = X[indices] 
        curr_centroid = F.normalize(original_centroids[i].unsqueeze(0), p=2, dim=1) 
        
        cos_sims = torch.mm(features, curr_centroid.t()).squeeze() 
        if cos_sims.dim() == 0:
            cos_sims = cos_sims.unsqueeze(0)
        
        num_top = max(1, int(indices.numel() * top_percent))
        sorted_sim, sorted_indices = torch.sort(cos_sims, descending=True)
        
        top_k_rel_indices = sorted_indices[:num_top]
        top_k_global_indices = indices[top_k_rel_indices]
        
        all_top_indices_dict[i] = top_k_global_indices.cpu().numpy()
        
        top_features = features[top_k_rel_indices]
        if top_features.dim() == 1:
            top_features = top_features.unsqueeze(0)
            
        new_core_centroid = top_features.mean(dim=0)
        new_core_centroid = F.normalize(new_core_centroid.unsqueeze(0), p=2, dim=1).squeeze()
        
        core_centroids_high_dim.append(new_core_centroid)
        cluster_info[i] = {
            'count': num_top,
            'total': indices.numel(),
            'avg_sim': sorted_sim[:num_top].mean().item() 
        }

    core_centroids_high_dim = torch.stack(core_centroids_high_dim)
    core_centroids_centered = core_centroids_high_dim - X_mean
    core_centroids_2d = torch.matmul(core_centroids_centered, V[:, :2])

    # 将用于绘图的数据转回 CPU 和 Numpy
    X_plot = X_pca.cpu().numpy()
    labels_plot = labels.cpu().numpy()
    centroids_plot = core_centroids_2d.cpu().numpy()
    
    return X_plot, labels_plot, centroids_plot, cluster_info, all_top_indices_dict, score_history, core_centroids_high_dim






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
def visualize_and_extract_multi_cluster(
    all_coords,
    cluster_dict,
    density_threshold=98,
    bw_method=0.3,
    ax=None,
    min_region_points=1
):
    """
    可视化 KDE 区域并从 all_coords 中提取落在高密度区域内的所有点（实现标签扩充）。
    """
    # 确保输入是 numpy 数组
    all_coords = np.asarray(all_coords)

    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 10), dpi=100)

    # 1. 绘制背景 (zorder=1, 放在最底层)
    ax.scatter(
        all_coords[:, 0],
        all_coords[:, 1],
        c="#E0E0E0", # 稍微调浅一点灰色，突出前景
        s=2,
        alpha=0.4,
        label="Background",
        zorder=1
    )

    colors = plt.cm.tab10.colors
    expanded_coords_dict = {}

    for i, (cluster_id, coords) in enumerate(cluster_dict.items()):
        coords = np.asarray(coords)
        # 循环使用颜色
        color = colors[i % len(colors)]

        # 2. 绘制该簇的原始散点 (zorder=3, 放在最上层)
        ax.scatter(
            coords[:, 0],
            coords[:, 1],
            color=color,
            s=6,
            alpha=0.8,
            label=f"Cluster {cluster_id}",
            zorder=3
        )

        region_coords_list = []

        # 只有点数足够多才计算 KDE
        if len(coords) > 3:
            try:
                # --- KDE 计算 ---
                kde = gaussian_kde(coords.T, bw_method=bw_method)

                xmin, ymin = coords.min(axis=0)
                xmax, ymax = coords.max(axis=0)
                w, h = xmax - xmin, ymax - ymin
                # 外扩 20% 以防边缘截断
                pad_x, pad_y = w * 0.2, h * 0.2

                grid_size = 200
                xi, yi = np.mgrid[
                    xmin-pad_x : xmax+pad_x : grid_size*1j,
                    ymin-pad_y : ymax+pad_y : grid_size*1j
                ]
                
                positions = np.vstack([xi.ravel(), yi.ravel()])
                zi = kde(positions).reshape(xi.shape)

                # 确定密度阈值
                level = np.percentile(zi, density_threshold)

                # 3. 绘制填充 (zorder=2, 中间层)
                ax.contourf(
                    xi, yi, zi,
                    levels=[level, zi.max()],
                    colors=[color],
                    alpha=0.2,
                    zorder=2
                )

                # 4. 绘制轮廓线 (zorder=2)
                cs = ax.contour(
                    xi, yi, zi,
                    levels=[level],
                    colors=[color],
                    linewidths=2,
                    zorder=2
                )

                # --- 核心改进：区域提取 ---
                # cs.collections[0] 对应 levels=[level] 这一层的所有路径
                for path in cs.collections[0].get_paths():
                    
                    # 过滤掉过于细碎的噪点区域
                    if len(path.vertices) < 10:
                        continue
                    
                    # --- 性能优化：Bounding Box 预筛选 ---
                    # 这一步非常关键！如果在 10万个 all_coords 里直接跑 contains_points 会很慢
                    # 先算出多边形的矩形边界，筛掉 99% 的无关点
                    poly_xmin, poly_ymin = path.vertices.min(axis=0)
                    poly_xmax, poly_ymax = path.vertices.max(axis=0)
                    
                    # 稍微外扩一点点 bounding box 增加容错
                    bbox_mask = (
                        (all_coords[:, 0] >= poly_xmin) &
                        (all_coords[:, 0] <= poly_xmax) &
                        (all_coords[:, 1] >= poly_ymin) &
                        (all_coords[:, 1] <= poly_ymax)
                    )
                    
                    # 只有落在矩形框内的点，才去进行精细的多边形判定
                    candidate_points = all_coords[bbox_mask]
                    
                    if len(candidate_points) == 0:
                        continue

                    # 精细判定：点是否在多边形内
                    inside_mask = path.contains_points(candidate_points)
                    
                    # 获取真正的区域内坐标
                    region_coords = candidate_points[inside_mask]

                    # 只有当区域内点数达到阈值才保留
                    if len(region_coords) >= min_region_points:
                        region_coords_list.append(region_coords)

            except Exception as e:
                print(f"⚠️ Cluster {cluster_id} KDE error: {e}")
                # 如果计算失败，可以选择跳过或保留原始点（此处选择跳过）
        
        # 存入结果字典
        expanded_coords_dict[cluster_id] = region_coords_list

    # 图表修饰
    ax.set_title(f"Cluster Regions (Threshold: {density_threshold}%)")
    
    # 只有当数据存在且Y轴确实为正时才反转（病理图像通常需要）
    if len(all_coords) > 0 and all_coords[:, 1].max() > 0:
        ax.invert_yaxis()

    ax.set_aspect("equal")
    ax.legend(loc='upper right', fontsize='small')

    return ax, expanded_coords_dict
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
        K_num = 4 # 假设你的原型数量是 8
        # 🟢 注册全局信用分（Buffer不会被优化器更新，但会保存在模型权重中）
        # 初始大家都为 1.0 (满分)
        self.register_buffer('prototype_credit', torch.ones(K_num))
        self.credit_momentum = 0.95 # 信用分的平滑更新动量
        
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

    def _query_prototype_pool(self, x_list, mini_batch,eval):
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
    
    # def _get_bag_feature(self, x_list, indices, mini_batch, coords=None):
    #     embedding, tokenized_prompts = self.prompt_learner(indices, mini_batch)
    #     prototype_features = self.text_encoder(embedding, tokenized_prompts)
    #     prototype_features = prototype_features / prototype_features.norm(dim=-1, keepdim=True)
    #     prototype_features = prototype_features.view(mini_batch, self.cfg['match_size'], -1)

    #     bag_feature_list = []
    #     TARGET_K = 400 

    #     for i, x in enumerate(x_list):
    #         # 获取当前切片的坐标
    #         coords_current = coords[i] if isinstance(coords, list) else coords
            
    #         # ================= [维度修复核心] =================
    #         if x.dim() == 3 and x.shape[0] == 1:
    #             x = x.squeeze(0) # [N, C]
    #         if x.dim() == 1:
    #             x = x.unsqueeze(0)
    #         if x.dim() != 2:
    #             print(f"Error Shape: {x.shape}") 
    #             raise ValueError("x shape is weird!")
    #         # ================================================

    #         num_patches = x.shape[0]
    #         current_k = min(TARGET_K, num_patches)
            
    #         x_norm = x / x.norm(dim=-1, keepdim=True)
    #         proto = prototype_features[i]
    #         scaled_cos_sim_matrix = self.cfg['csm_logit_scale'] * (x_norm @ proto.t())
            
    #         # 原始 Top-K 提取 (保留二维结构 [K, match_size])
    #         topk_logits, topk_indices = torch.topk(scaled_cos_sim_matrix, k=current_k, dim=0)
            
    #         # =================================================================
    #         # 🛑 调试与可视化模块 (仅在推理/测试时执行，不干扰正常训练梯度)
    #         # =================================================================
    #         if  i != -1:
    #             try:
    #                 coords_2d = coords_current.squeeze(0)
    #                 idx_tensor = topk_indices.to(coords_2d.device).long()
    #                 topk_coords = coords_2d[idx_tensor]
    #                 coords_by_prototype = topk_coords.permute(1, 0, 2)

    #                 result_dict = {
    #                     p_idx: tensor_slice.detach().cpu().numpy().astype(np.int32) 
    #                     for p_idx, tensor_slice in enumerate(coords_by_prototype)
    #                 }

    #                 # 画图并获取过滤后的点
    #                 threshold = 98
    #                 if len(x) > 15000:
    #                     threshold = 99.5
    #                 ax, result = visualize_and_extract_multi_cluster(
    #                     cluster_dict=result_dict,  
    #                     all_coords=coords_2d.detach().cpu().numpy(),
    #                     density_threshold=threshold
    #                 )
                    
    #                 # 统计去重坐标
    #                 all_points_list = []
    #                 for cluster_id, region_list in result.items():
    #                     if region_list:
    #                         all_points_list.extend(region_list)

    #                 if all_points_list:
    #                     # 1. 合并并去重坐标
    #                     merged_array = np.vstack(all_points_list)
    #                     unique_coords_2d = np.unique(merged_array, axis=0)
    #                     num_core_points = len(unique_coords_2d)
    #                     print(f"✅ KDE 聚类完成，去重后的核心坐标点数量: {num_core_points}")

    #                     # ================= [模块 A：条件可视化控制流] =================
    #                     import matplotlib.pyplot as plt
    #                     if num_core_points > 10000:
    #                         print(f"📈 核心点数量({num_core_points}) > 10000，原始点数量({len(x)})执行图像保存...")
    #                         save_path = f"high_density_cluster_{num_core_points}_pts.png"
    #                         ax.figure.savefig(save_path, dpi=300, bbox_inches='tight')
    #                         print(f"💾 图像已保存至: {save_path}")
                        
    #                     # 无论是否保存图像，只要走到这里，就必须关闭画布释放内存！
    #                     plt.close(ax.figure)
                        
    #                     # ================= [模块 B：找回原始下标并提取特征] =================
    #                     # 将 NumPy 数组转回与 coords_2d 同设备、同类型的 Tensor
    #                     unique_coords_tensor = torch.tensor(
    #                         unique_coords_2d, 
    #                         device=coords_2d.device, 
    #                         dtype=coords_2d.dtype
    #                     )
                        
    #                     # 利用广播机制进行批量精确匹配
    #                     is_match = (coords_2d.unsqueeze(1) == unique_coords_tensor.unsqueeze(0)).all(dim=-1)
                        
    #                     # 获取所有匹配成功的原始下标
    #                     original_indices = torch.where(is_match.any(dim=1))[0]
                        
    #                     # 提取对应的原始特征 x
    #                     core_features = x[original_indices] # 形状: [num_core_points, C]
                        
    #                     print(f"🎯 成功提取 KDE 过滤后的核心特征，形状为: {core_features.shape}")

    #                 else:
    #                     print("⚠️ 没有提取到任何高密度坐标点。")
    #                     import matplotlib.pyplot as plt
    #                     if ax is not None:
    #                         plt.close(ax.figure) # 没有点也要释放后台画布
                            
    #             except Exception as e:
    #                 print(f"⚠️ 聚类可视化运行失败，跳过: {e}")
    #                 import matplotlib.pyplot as plt
    #                 if 'ax' in locals() and ax is not None:
    #                     plt.close(ax.figure) # 报错了也要防止内存泄漏

    #         # =================================================================
    #         # 🚀 主干网络计算流 (严格保持形状为 [K, match_size, C])
    #         # =================================================================
            
    #         # 必须使用原始的 topk_indices，否则维度会崩塌！
    #         # 1. 维度扩充以适配 Transformer (batch_first=True)
    #         # 将 [N_core, C] 变为 [1, N_core, C]
    #         feat_seq = core_features.unsqueeze(0) 
            
    #         # 2. 上下文增强：让所有高价值 Patch 互相通信，重构全局拓扑！
    #         feat_seq_enhanced = self.context_encoder(feat_seq) # 形状保持 [1, N_core, C]
            
    #         # 3. 降维恢复
    #         core_features_enhanced = feat_seq_enhanced.squeeze(0) # [N_core, C]
            
            
            
    #         # 7. 原型级别平均，生成最终切片特征
    #         bag_feature = torch.mean(core_features_enhanced, dim=0, keepdim=True) # [1, C]
    #         bag_feature_list.append(bag_feature)

    #     bag_feature = torch.cat(bag_feature_list, dim=0) # [MB, C]
    #     bag_feature = bag_feature / bag_feature.norm(dim=-1, keepdim=True)
    #     bag_feature = bag_feature.unsqueeze(1) # [MB, 1, C]

    #     return bag_feature

    # def _get_bag_feature(self, x_list, indices, mini_batch):
    #     """
    #     Prototype-guided Aggregation
    #     Adapted from TOP: https://github.com/miccaiif/TOP

    #     :param x_list: [Tensor(B=1, N, C), ], list of multiple WSI samples.
    #     :param indices: Tensor(MB, match_size), the matching indices.
    #     :param mini_batch: the mini-batch size.
    #     :return: bag-level feature: Tensor(MB, 1, C).
    #     """
    #     embedding, tokenized_prompts = self.prompt_learner(indices, mini_batch)
    #     prototype_features = self.text_encoder(embedding, tokenized_prompts)
    #     prototype_features = prototype_features / prototype_features.norm(dim=-1, keepdim=True)
    #     prototype_features = prototype_features.view(mini_batch, self.cfg['match_size'], -1) # [MB, match_size, C]

    #     bag_feature_list = []
    #     K_pooling = 1000

    #     # 设定 K
    #     TARGET_K = 1000 
       

    #     for i, x in enumerate(x_list):
    #         # ================= [维度修复核心] =================
    #         # 原始 x 可能是 [1, N, C] 或 [N, C]
            
    #         # 1. 安全降维：只去掉第0个维度（Batch维度）
    #         if x.dim() == 3 and x.shape[0] == 1:
    #             x = x.squeeze(0) # [N, C]
            
    #         # 2. 形状保护：如果 N=1，squeeze可能会把它变成 [C]，必须恢复成 [1, C]
    #         if x.dim() == 1:
    #             x = x.unsqueeze(0)
                
    #         # 3. 再次确认：必须是 [N, C]
    #         if x.dim() != 2:
    #             # 最后的防线：打印调试信息
    #             print(f"Error Shape: {x.shape}") 
    #             raise ValueError("x shape is weird!")
    #         # ================================================

    #         # 获取当前 Patch 数量 N
    #         num_patches = x.shape[0]
            
    #         # 动态 K：如果 N < 10，就取 N
    #         # current_k = len(x) * 0.05
    #         # current_k = int(current_k)
    #         current_k = min(TARGET_K, num_patches)
            
    #         # 归一化
    #         x_norm = x / x.norm(dim=-1, keepdim=True)
            
    #         # 计算相似度 [N, match_size]
    #         # 这里必须保证结果是二维的
    #         proto = prototype_features[i] # [match_size, C]
    #         scaled_cos_sim_matrix = self.cfg['csm_logit_scale'] * (x_norm @ proto.t())
            
    #         # 调试打印 (如果还报错，把这行注释打开，看看是不是变成了 [8])
    #         # if scaled_cos_sim_matrix.dim() != 2:
    #         #     print(f"Sim Matrix collapsed! Shape: {scaled_cos_sim_matrix.shape}")
            

    #         topk_logits, topk_indices = torch.topk(scaled_cos_sim_matrix, k=current_k, dim=0)

    #         # 1. 获取特征 [K, match_size, C]
    #         topk_features = x[topk_indices] 

    #         # 2. 变形、连续化并展平 [1, match_size * K, C]
    #         feat_seq = topk_features.permute(1, 0, 2).contiguous().reshape(1, -1, topk_features.size(-1))

    #         # 3. 全局自注意力交互 (5000个Patch在一个大池子里交互)
    #         feat_seq_enhanced = self.context_encoder(feat_seq)

    #         # 4. 精准还原形状 [K, match_size, C]
    #         match_size = topk_features.size(1) # 5
    #         current_k = topk_features.size(0)  # 1000
    #         topk_features_enhanced = feat_seq_enhanced.reshape(match_size, current_k, -1).permute(1, 0, 2).contiguous()

    #         # 5. Softmax & 加权聚合
    #         topk_weights = torch.softmax(topk_logits, dim=0) # [K, match_size]
    #         # 结果: [match_size, C] (即 [5, 512])
    #         proto_specific_features = (topk_features_enhanced * topk_weights.unsqueeze(-1)).sum(dim=0) 

    #         # 6. 核心修改：保留原型特征，展平以保留全量信息
    #         # [match_size, C] -> [1, match_size * C] (即 [1, 2560])
    #         bag_feature = torch.mean(proto_specific_features, dim=0, keepdim=True)

    #         bag_feature_list.append(bag_feature)
            
            
    #     bag_feature = torch.cat(bag_feature_list, dim=0) # [MB, C]
    #     bag_feature = bag_feature / bag_feature.norm(dim=-1, keepdim=True)
    #     bag_feature = bag_feature.unsqueeze(1) # [MB, 1, C]

    #     return bag_feature
    # def _get_bag_feature(self, x_list, indices, mini_batch,coords=None):
    #     """
    #     Prototype-guided Aggregation
    #     Adapted from TOP: https://github.com/miccaiif/TOP

    #     :param x_list: [Tensor(B=1, N, C), ], list of multiple WSI samples.
    #     :param indices: Tensor(MB, match_size), the matching indices.
    #     :param mini_batch: the mini-batch size.
    #     :return: bag-level feature: Tensor(MB, 1, C).
    #     """
    #     embedding, tokenized_prompts = self.prompt_learner(indices, mini_batch)
    #     prototype_features = self.text_encoder(embedding, tokenized_prompts)
    #     prototype_features = prototype_features / prototype_features.norm(dim=-1, keepdim=True)
    #     prototype_features = prototype_features.view(mini_batch, self.cfg['match_size'], -1) # [MB, match_size, C]

    #     bag_feature_list = []
    #     K_pooling = 1000

    #     # 设定 K
    #     TARGET_K = 1000 
       

    #     for i, x in enumerate(x_list):
    #         # ================= [维度修复核心] =================
    #         # 原始 x 可能是 [1, N, C] 或 [N, C]
            
    #         # 1. 安全降维：只去掉第0个维度（Batch维度）
    #         if x.dim() == 3 and x.shape[0] == 1:
    #             x = x.squeeze(0) # [N, C]
            
    #         # 2. 形状保护：如果 N=1，squeeze可能会把它变成 [C]，必须恢复成 [1, C]
    #         if x.dim() == 1:
    #             x = x.unsqueeze(0)
                
    #         # 3. 再次确认：必须是 [N, C]
    #         if x.dim() != 2:
    #             # 最后的防线：打印调试信息
    #             print(f"Error Shape: {x.shape}") 
    #             raise ValueError("x shape is weird!")
    #         # ================================================

    #         # 获取当前 Patch 数量 N
    #         num_patches = x.shape[0]
            
    #         # 动态 K：如果 N < 10，就取 N
    #         # current_k = len(x) * 0.05
    #         # current_k = int(current_k)
    #         current_k = min(TARGET_K, num_patches)
            
    #         # 归一化
    #         x_norm = x / x.norm(dim=-1, keepdim=True)
            
    #         # 计算相似度 [N, match_size]
    #         # 这里必须保证结果是二维的
    #         proto = prototype_features[i] # [match_size, C]
    #         scaled_cos_sim_matrix = self.cfg['csm_logit_scale'] * (x_norm @ proto.t())
            
    #         # 调试打印 (如果还报错，把这行注释打开，看看是不是变成了 [8])
    #         # if scaled_cos_sim_matrix.dim() != 2:
    #         #     print(f"Sim Matrix collapsed! Shape: {scaled_cos_sim_matrix.shape}")
            

    #         # Top-K Pooling
    #         # 在 dim=0 (Patch维度) 上取 topk
    #         topk_logits, topk_indices = torch.topk(scaled_cos_sim_matrix, k=current_k, dim=0)

    #         # 取特征 [K, match_size, C]
    #         topk_features = x[topk_indices] 
    #         feat_seq = topk_features.permute(1, 0, 2)
    #         feat_seq_enhanced = self.context_encoder(feat_seq)
    #         topk_features_enhanced = feat_seq_enhanced.permute(1, 0, 2)
            

    #         # Softmax & 聚合
    #         topk_weights = torch.softmax(topk_logits, dim=0) # [K, match_size]
    #         # proto_specific_features = (topk_features * topk_weights.unsqueeze(-1)).sum(dim=0) # [match_size, C]
    #         proto_specific_features = (topk_features_enhanced * topk_weights.unsqueeze(-1)).sum(dim=0)

    #         # 全局平均
    #         bag_feature = torch.mean(proto_specific_features, dim=0, keepdim=True) # [1, C]

    #         bag_feature_list.append(bag_feature)
    #     bag_feature = torch.cat(bag_feature_list, dim=0) # [MB, C]
    #     bag_feature = bag_feature / bag_feature.norm(dim=-1, keepdim=True)
    #     bag_feature = bag_feature.unsqueeze(1) # [MB, 1, C]

    #     return bag_feature
    
    # def _get_bag_feature(self, x_list, indices, mini_batch, coords=None):
    #     embedding, tokenized_prompts = self.prompt_learner(indices, mini_batch)
    #     prototype_features = self.text_encoder(embedding, tokenized_prompts)
    #     prototype_features = prototype_features / prototype_features.norm(dim=-1, keepdim=True)
    #     prototype_features = prototype_features.view(mini_batch, self.cfg['match_size'], -1)

    #     bag_feature_list = []
        
    #     # ================= [新增：核心超参数] =================
    #     ANCHOR_K = 600    # 核心锚点数量（高置信度的高密度语义中心）
    #     NEIGHBOR_M = 8   # 每个锚点向外扩张的物理邻居数量（25代表大约 5x5 的微环境区块）
    #     # ======================================================

    #     for i, x in enumerate(x_list):
    #         # 获取当前切片的坐标，并确保其形状为 [N, 2]
    #         coords_current = coords[i] if isinstance(coords, list) else coords
    #         coords_2d = coords_current.view(-1, 2) 

    #         # ================= [维度修复核心] =================
    #         if x.dim() == 3 and x.shape[0] == 1:
    #             x = x.squeeze(0) # [N, C]
    #         if x.dim() == 1:
    #             x = x.unsqueeze(0)
    #         if x.dim() != 2:
    #             print(f"Error Shape: {x.shape}") 
    #             raise ValueError("x shape is weird!")
    #         # ================================================

    #         num_patches = x.shape[0]
    #         current_anchor_k = min(ANCHOR_K, num_patches)
    #         current_neighbor_m = min(NEIGHBOR_M, num_patches)
            
    #         # 计算全图的语义相似度
    #         x_norm = x / x.norm(dim=-1, keepdim=True)
    #         proto = prototype_features[i]
    #         scaled_cos_sim_matrix = self.cfg['csm_logit_scale'] * (x_norm @ proto.t()) # [N, match_size]

    #         # =================================================================
    #         # 🚀 模块 A: 锚点驱动的拓扑邻域扩张 (全 GPU 张量计算)
    #         # =================================================================
            
    #         # 1. 确立语义锚点 (取所有原型中响应最高的得分作为该 Patch 的代表分)
    #         max_sim_scores, _ = torch.max(scaled_cos_sim_matrix, dim=-1) # [N]
    #         _, anchor_indices = torch.topk(max_sim_scores, k=current_anchor_k, dim=0) # [ANCHOR_K]
            
    #         # 2. 提取物理坐标
    #         anchor_coords = coords_2d[anchor_indices].float() # [ANCHOR_K, 2]
    #         all_coords_float = coords_2d.float()              # [N, 2]
            
    #         # 3. 计算物理距离矩阵：锚点到全图所有 Patch 的真实欧氏距离
    #         # cdist 高度优化，瞬间完成 [ANCHOR_K, N] 的矩阵计算
    #         dist_matrix = torch.cdist(anchor_coords, all_coords_float, p=2)
            
    #         # 4. 检索微环境：为每个锚点找到最近的 M 个物理邻居
    #         # largest=False 表示距离越小越好
    #         _, neighbor_indices = torch.topk(dist_matrix, k=current_neighbor_m, dim=-1, largest=False) 
            
    #         # 5. 展平并去重：得到"核心锚点 + 周围微环境"的综合索引集合
    #         context_indices = torch.unique(neighbor_indices.view(-1))
            
    #         # =================================================================
    #         # 🛡️ 模块 B: 轻量级噪声过滤 (剔除被卷入的纯白底/伪影)
    #         # =================================================================
    #         context_scores = max_sim_scores[context_indices]
            
    #         # 动态剔除该集合中得分排在最末尾 5% 的极度无关点（通常是纯背景）
    #         # 注意：如果你预处理已经完全切干净了白底，这一步可以不要，直接 core_indices = context_indices
    #         threshold_val = torch.quantile(context_scores, 0.05)
    #         valid_mask = context_scores > threshold_val
    #         core_indices = context_indices[valid_mask]
            
    #         # 极小概率的安全兜底：如果过滤太狠导致为空，就退回锚点
    #         if len(core_indices) == 0:
    #             core_indices = anchor_indices

    #         # 提取最终用于 Transformer 的干净、且具备拓扑连贯性的特征
    #         core_features = x[core_indices] # [N_core, C]
            
    #         # 打印监控日志 (仅在调试时查看)
    #         # print(f"🎯 锚点: {current_anchor_k} 个 -> 拓扑扩张去重: {len(context_indices)} 个 -> 过滤底噪最终保留: {len(core_indices)} 个")

    #         # =================================================================
    #         # 🚀 模块 C: 主干网络计算流 (Transformer 全局视野交互)
    #         # =================================================================
            
    #         # 1. 维度扩充以适配 Transformer (batch_first=True)
    #         feat_seq = core_features.unsqueeze(0) # [1, N_core, C]
            
    #         # 2. 上下文增强：让锚点和它的微环境邻居们在同一个空间内相互通信
    #         feat_seq_enhanced = self.context_encoder(feat_seq) # [1, N_core, C]
            
    #         # 3. 降维恢复
    #         core_features_enhanced = feat_seq_enhanced.squeeze(0) # [N_core, C]
            
    #         # 4. 全局聚合生成切片级特征 (Global Average Pooling)
    #         bag_feature = torch.mean(core_features_enhanced, dim=0, keepdim=True) # [1, C]
            
    #         bag_feature_list.append(bag_feature)

    #     # 合并当前 Mini-batch 内的所有切片特征
    #     bag_feature = torch.cat(bag_feature_list, dim=0) # [MB, C]
    #     bag_feature = bag_feature / bag_feature.norm(dim=-1, keepdim=True)
    #     bag_feature = bag_feature.unsqueeze(1) # [MB, 1, C]

    #     return bag_feature
    
    def _get_bag_feature(self, x_list, indices, mini_batch, eval=False, coords=None):
        """
        Prototype-guided Aggregation 
        (防塌陷终极版：信用守门 + 严格的 3 扩 4 动态机制)
        """
        embedding, tokenized_prompts = self.prompt_learner(indices, mini_batch)
        prototype_features = self.text_encoder(embedding, tokenized_prompts)
        prototype_features = prototype_features / prototype_features.norm(dim=-1, keepdim=True)
        prototype_features = prototype_features.view(mini_batch, self.cfg['match_size'], -1) 
        
        batch_attention_distribution = []
        bag_feature_list = []
        
        K_num = self.learnable_prototypes.shape[0] 
        assert K_num >= 4, "当前 3扩4 策略要求初始原型数量至少为 4 个！"
        
        total_budget = 0.90            
        min_c = 0.03                   
        
        if not hasattr(self, 'prototype_credit'):
            self.register_buffer('prototype_credit', torch.ones(K_num, device=x_list[0].device))
            self.credit_momentum = 0.95

        for i, x in enumerate(x_list):
            
            if x.dim() == 3 and x.shape[0] == 1:
                x = x.squeeze(0) 
            elif x.dim() == 1:
                x = x.unsqueeze(0)
                
            x_norm = x / x.norm(dim=-1, keepdim=True)
            c = coords[i].squeeze(0).to(x.device) if coords is not None else None
            
            # ========================================================
            # 🚀 [阶段 1]：信用守门 + 3 扩 4 逻辑
            # ========================================================
            with torch.no_grad(): 
                p_norm = F.normalize(self.learnable_prototypes, p=2, dim=-1)
                sim_matrix = torch.mm(x_norm, p_norm.t()) 
                
                tau = 0.1 
                soft_assign = torch.softmax(sim_matrix / tau, dim=1) 
                wsi_natural_pref = soft_assign.mean(dim=0) # [4]
                
                # 获取底线保护的信用分
                min_credit_floor = 0.05 
                credit_on_device = torch.clamp(self.prototype_credit.to(x.device), min=min_credit_floor)
                
                # ----------------------------------------------------
                # 🌟 [核心改变] 计算“有效价值” (面积 x 语言模型信用)
                # ----------------------------------------------------
                adjusted_pref = wsi_natural_pref * credit_on_device
                
                # 对有效价值进行排序
                sorted_adj, sorted_indices = torch.sort(adjusted_pref, descending=True)
                
                # 获取第3名和第4名的“有效价值”
                p_3rd_adj = sorted_adj[2]
                p_4th_adj = sorted_adj[3]
                
                # ----------------------------------------------------
                # 🌟 [核心改变] 扩张评估：基础是 3 个。
                # 只有第 4 名的有效价值超过第 3 名的 50% (可调)，才允许扩展到 4 个
                # ----------------------------------------------------
                expansion_threshold = 0.50 
                
                # 防除零保护
                if p_3rd_adj > 1e-6 and p_4th_adj > (p_3rd_adj * expansion_threshold):
                    dynamic_K = 4
                    mode_str = "高价值特征溢出，从 3 扩展至 4"
                else:
                    dynamic_K = 3
                    mode_str = "第4名有效价值不足，保持为 3"
                
                active_indices = sorted_indices[:dynamic_K]
                
                # 重新进行预算分配 (只分配给激活的原型)
                current_cluster_c_array = torch.zeros(K_num, device=x.device)
                active_pref = adjusted_pref[active_indices]
                active_pref_normalized = active_pref / (active_pref.sum() + 1e-8)
                
                current_dynamic_budget = total_budget - (dynamic_K * min_c)
                current_cluster_c_array[active_indices] = min_c + current_dynamic_budget * active_pref_normalized
                
                target_clusters = active_indices.tolist() 

                if i == 0 and not eval:
                    pref_log = [f"{v.item()*100:>5.1f}%" for v in wsi_natural_pref]
                    credit_log = [f"{v.item():>6.3f}" for v in credit_on_device]
                    adj_log = [f"{v.item()*100:>5.2f}%" for v in adjusted_pref] # 打印有效价值
                    budget_log = [f"{v.item()*100:>5.1f}%" for v in current_cluster_c_array]
                    
                    ratio_val = (p_4th_adj / (p_3rd_adj + 1e-8)).item() * 100
                    print(f"🔥 [信用守门 3扩4] 第4/第3名有效价值比: {ratio_val:.1f}% -> {mode_str}个原型")
            # ========================================================
            
            all_top_indices = get_top_indices_around_prototypes_plan_b(
                X_tensor=x_norm, 
                prototypes=self.learnable_prototypes, 
                top_percent_array=current_cluster_c_array
            )

            result_dict = {}
            for cluster_id, val in all_top_indices.items():
                result_dict[cluster_id] = torch.as_tensor(val, device=x.device)
            
            transformed_features_list = [] 
            cluster_lengths = {} 
            cluster_order = []

            for cid in target_clusters:
                if cid in result_dict and result_dict[cid].numel() > 0:
                    cluster_indices = result_dict[cid].long()
                    cluster_features = x[cluster_indices]  
                    
                    if c is not None:
                        cluster_coords = c[cluster_indices]    
                        pe = build_2d_sincos_position_embedding(
                            cluster_coords, embed_dim=x.shape[-1]
                        ).to(x.device)
                        cluster_features_with_pe = cluster_features + pe 
                    else:
                        cluster_features_with_pe = cluster_features
                    
                    transformer_input = cluster_features_with_pe.unsqueeze(0) 
                    cluster_output = self.context_encoder(transformer_input)  
                    out_feat = cluster_output.squeeze(0)
                    
                    transformed_features_list.append(out_feat)
                    cluster_lengths[cid] = out_feat.size(0)
                    cluster_order.append(cid)

            if len(transformed_features_list) > 0:
                output_features = torch.cat(transformed_features_list, dim=0) 
            else:
                output_features = self.context_encoder(x.unsqueeze(0)).squeeze(0)

            Q = prototype_features[i].unsqueeze(0) 
            K_V = output_features.unsqueeze(0)
            
            attn_output, attn_weights = self.cross_attention(
                query=Q,
                key=K_V,
                value=K_V
            )

            out_features = attn_output.squeeze(0) 
            weights = attn_weights.squeeze(0) 
            
            # ========================================================
            # 🚀 [阶段 2]：收集真实反馈与更新信用
            # ========================================================
            prototype_cluster_preference = {} 
            start_idx = 0
            
            for cid in cluster_order:
                length = cluster_lengths[cid]
                end_idx = start_idx + length
                cluster_attn = weights[:, start_idx:end_idx]
                prototype_cluster_preference[cid] = cluster_attn.sum().item() 
                start_idx = end_idx
                
            if not eval:
                max_score = max(prototype_cluster_preference.values()) if prototype_cluster_preference else 1.0
                max_score = max(max_score, 1e-5) 
                
                activation_log = [] 
                pref_tensor = torch.zeros(K_num, device=x.device)
                
                for cid in range(K_num):
                    if cid in prototype_cluster_preference:
                        current_activation = prototype_cluster_preference[cid] / max_score
                        pref_tensor[cid] = prototype_cluster_preference[cid]
                    else:
                        current_activation = 0.0
                        
                    activation_log.append(f"{current_activation:>6.3f}")
                        
                    old_credit = self.prototype_credit[cid]
                    new_credit = (self.credit_momentum * old_credit) + ((1.0 - self.credit_momentum) * current_activation)
                    self.prototype_credit[cid] = max(new_credit, min_credit_floor)
                    
                pref_prob = pref_tensor / (pref_tensor.sum() + 1e-8)
                batch_attention_distribution.append(pref_prob)
                    
                if i == 0:
                    print("-" * 70)
                    print(f"👁️  1. 视觉天然偏好 (看面积): [{', '.join(pref_log)}]")
                    print(f"🏦  2. 全局信用评分 (看质量): [{', '.join(credit_log)}]")
                    print(f"⚖️  *. 最终有效价值 (1 x 2): [{', '.join(adj_log)}]")
                    print(f"🎯  3. 最终分配预算 (带保底): [{', '.join(budget_log)}]")
                    print("-" * 70)
                    print(f"🧠  4. 语言层真实反馈(唤醒度): [{', '.join(activation_log)}]")
                    print("="*70 + "\n")
            # ========================================================

            patch_scores = torch.mean(weights, dim=-1) 
            N_final = out_features.size(0)
            
            topk_values, topk_indices = torch.topk(patch_scores, k=N_final, dim=0)
            topk_features = out_features[topk_indices] 

            bag_feature = torch.mean(topk_features, dim=0, keepdim=True) 
            bag_feature_list.append(bag_feature)
            
        if not eval and len(batch_attention_distribution) > 0:
            batch_pref_probs = torch.stack(batch_attention_distribution, dim=0)
        else:
            batch_pref_probs = None
            
        bag_feature = torch.cat(bag_feature_list, dim=0) 
        bag_feature = bag_feature / bag_feature.norm(dim=-1, keepdim=True)
        bag_feature = bag_feature.unsqueeze(1) 

        return bag_feature, prototype_features, batch_pref_probs

        
    def _compute_class_sim_loss(self, enhanced_class_feature): # class similarity loss
        features = enhanced_class_feature[0]
        n_cls = features.shape[0]
        cos_sim = features @ features.permute(1, 0)
        cos_sim += 1
        class_sim_loss = cos_sim[~torch.eye(n_cls, dtype=torch.bool, device=self.device)].mean()

        return class_sim_loss
    def compute_prototype_separation_loss(self,prototypes, eval,use_l2=True):
            if eval:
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

    def get_orthogonal_loss(self,prototype_features,eval):
        """
        计算原型特征的批量正交损失
        :param prototype_features: Tensor, 形状为 [mini_batch, match_size, 512]
        :return: scalar loss
        """
        if eval:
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

    def forward(self, x_list, coords=None,eval=False,momentum = 0.99999999999):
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
        # print(x_list[0].device,coords[0].device)
        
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
        indices, matching_loss = self._query_prototype_pool(x_list, mini_batch,eval) # Prototype Pool [MB, match_size]
        bag_feature,prototype_features,batch_pref_probs = self._get_bag_feature(x_list, indices, mini_batch,coords=coords,eval=eval) # Prototype-guided Aggregation  [MB, 1, C]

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
            orthogonal_loss = self.get_orthogonal_loss(prototype_features,eval)
            prototype_separation_loss = self.compute_prototype_separation_loss(self.learnable_prototypes,eval=eval)
            load_balance_loss = torch.tensor(0.0, device=self.device)
            if batch_pref_probs is not None:
                # 1. 计算整个 Batch 对各个原型的平均唤醒率 [K_num]
                mean_routing_prob = batch_pref_probs.mean(dim=0)
                
                # 2. MoE 标准均衡公式： K * sum(P_i^2)
                # 这个值域在 [1.0, K] 之间。如果完全均匀，值为 1.0；如果完全坍缩到一个簇，值为 K。
                K_num = self.learnable_prototypes.shape[0]
                load_balance_loss = K_num * torch.sum(mean_routing_prob ** 2)
                
                # 因为最小值是 1.0，我们减去 1.0 使得最理想情况的 Loss 为 0
                load_balance_loss = load_balance_loss - 1.0
            loss_dict = {
                'orthogonal_loss': orthogonal_loss.float(),
                'class_sim_loss': class_sim_loss.float(),
                'prototype_separation_loss': prototype_separation_loss.float(),
                'load_balance_loss': load_balance_loss.float() * 0.1
            }

            feature_dict = {
                'image': bag_feature.float().squeeze(1),
                'text': enhanced_class_feature.float()
            }
            

            return logits.float(), loss_dict, indices, feature_dict
        
        
        
        