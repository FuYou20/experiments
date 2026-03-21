import torch
import torch.nn.functional as F
import numpy as np
import os
import matplotlib.pyplot as plt
from fast_pytorch_kmeans import KMeans as PyTorchKMeans
from sklearn.metrics import silhouette_score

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
    print(f"🚀 Detected device from input: {device} | Mode: Cosine Similarity")

    # 直接使用传入的 Tensor
    X = X_tensor 

    # Flatten and [CRITICAL] L2 Normalize
    if X.dim() > 2: X = X.reshape(X.shape[0], -1)
    X = F.normalize(X, p=2, dim=1) 
    print(f"Data shape: {X.shape}")

    score_history = []

    # ======================================================
    # 分支 A：使用文本引导初始化 (Text-Guided Initialization)
    # ======================================================
    if text_centroids is not None:
        print("🌟 [VLM Mode] Detected Text Centroids. Overriding Auto-K selection.")
        # 将 text_centroids 同步到 X 所在的相同设备
        text_centroids = text_centroids.to(device)
        # 确保文本向量也进行了归一化
        text_centroids = F.normalize(text_centroids, p=2, dim=1) 
        
        best_k = text_centroids.shape[0]
        print(f"🌟 [VLM Mode] K is fixed to {best_k} (based on number of prompts).")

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
                print(f"🌟 [VLM Mode] K-Means converged at iteration {iteration+1}.")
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
            print(f"  -> K={k}: Silhouette Score = {score:.4f}")
            if score > best_score:
                best_score = score
                best_k = k

        print(f"✅ Found Best K: {best_k} (Score: {best_score:.4f})")
        print(f"⚡ Executing Full K-Means (K={best_k})...")
        kmeans = PyTorchKMeans(n_clusters=best_k, mode='euclidean', verbose=0)
        labels = kmeans.fit_predict(X) 
        original_centroids = kmeans.centroids

    # ======================================================
    # 计算 Core Centroids 和 PCA
    # ======================================================
    print("⚡ Calculating PCA Projection...")
    X_mean = X.mean(dim=0)
    X_centered = X - X_mean
    U, S, V = torch.pca_lowrank(X_centered, q=2, center=False, niter=2)
    X_pca = torch.matmul(X_centered, V[:, :2]) 

    print(f"⚡ Finding Most Representative Samples (Top {top_percent*100}% Cosine Sim)...")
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