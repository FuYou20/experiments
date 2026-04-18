from torch.utils.data import Dataset
import torch
import os.path as osp
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.spatial import cKDTree

import torch
import numpy as np
from scipy.spatial import cKDTree

def spatial_neighbor_aggregation(features, coords, k=8, method='mean'):
    """
    Args:
        features: [N, D]  Tensor, 所有 Patch 的特征
        coords:   [N, 2]  Tensor/Numpy, 所有 Patch 的 (x, y) 坐标
        k:        int,    聚合周围多少个邻居
        method:   str,    'mean' (平均) 或 'max' (最大值)
    Returns:
        aggregated_features: [N, D] 聚合后的特征
    """
    # 1. 数据准备：cKDTree 需要 numpy 格式的坐标
    if isinstance(coords, torch.Tensor):
        coords_np = coords.detach().cpu().numpy()
    else:
        coords_np = coords
    
    # 2. 构建 KD-Tree (这是最快的方法，比暴力计算距离快得多)
    tree = cKDTree(coords_np)
    
    # 3. 查询最近邻
    # k+1 是因为查询结果的第1个点永远是该点自己 (距离为0)
    # n_jobs=-1 表示使用所有 CPU 核并行计算
    dists, idxs = tree.query(coords_np, k=k + 1, workers=-1)
    
    # 4. 去掉自己，只保留 K 个邻居的索引
    # idxs shape: [N, k+1] -> [N, k]
    neighbor_idxs = idxs[:, 1:]
    
    # 5. 将 numpy 索引转回 tensor，准备在 GPU 上取特征
    device = features.device
    neighbor_idxs_tensor = torch.from_numpy(neighbor_idxs).long().to(device)
    
    # 6. 特征收集 (Gathering)
    # [N, k] -> [N, k, D]
    # 这里利用 PyTorch 的高级索引机制，把所有邻居的特征一次性抓出来
    neighbor_feats = features[neighbor_idxs_tensor]
    
    # 7. 聚合 (Aggregation)
    if method == 'mean':
        # 将邻居特征取平均
        agg_feats = torch.mean(neighbor_feats, dim=1) # [N, D]
    elif method == 'max':
        agg_feats, _ = torch.max(neighbor_feats, dim=1)
    else:
        # 如果不做操作，直接返回邻居特征供后续 Attention 使用
        return neighbor_feats 
        
    # 可选：残差连接 (原特征 + 邻居特征)
    output = features + 0.5 * agg_feats
    
    return output

class WSIClf(Dataset):
    # 1. 修改：增加 coord_path 参数
    def __init__(self, patient_ids: list, feat_path: str, table_path: str, feat_format: str, coord_path: str,path_culster:str):
        super(WSIClf, self).__init__()

        self.read_path = feat_path
        self.read_format = feat_format
        self.coord_path = coord_path  # 2. 保存坐标文件夹路径
        self.path_cluster = path_culster

        info = ['sid', 'sid2pid', 'sid2label', 'pid2label']
        from .data_utils import retrieve_from_table_clf
        self.sids, self.sid2pid, self.sid2label, self.pid2label = retrieve_from_table_clf(
            patient_ids, table_path, ret=info, level='slide')

    def __len__(self):
        return len(self.sids)

    def __getitem__(self, index):
        sid = self.sids[index]
        pid = self.sid2pid[sid]
        label = self.sid2label[sid]
        
        index = torch.Tensor([index]).to(torch.int)
        label = torch.Tensor([label]).to(torch.long)

        full_path = osp.join(self.read_path, sid + '.' + self.read_format)
        from .data_utils import read_patch_data
        feats = read_patch_data(full_path, dtype='torch').to(torch.float)
        
        # ==========================================
        # 3. 新增：读取对应 .h5 坐标
        # ==========================================
       
        # 拼接路径：coord_path/slide_id.h5
        # 如果你的文件名是 slide_id.svs.h5，请改为: sid + '.svs.h5'
        h5_path = osp.join(self.coord_path, sid + '.h5')
        cluster_path = osp.join(self.path_cluster, sid + '_cluster.pt')
        with h5py.File(h5_path, 'r') as f:
            # CLAM 生成的 key 固定为 'coords'
            coords = torch.from_numpy(f['coords'][:]).float()
        # feats = spatial_neighbor_aggregation(feats,coords=coords)
        cluster = read_patch_data(cluster_path, dtype='torch')

        # 4. 修改：返回 4 个值
        return index, feats, label, coords,cluster