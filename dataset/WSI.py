from torch.utils.data import Dataset
import torch
import os.path as osp
import h5py
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.spatial import cKDTree
import time
import random
import pandas as pd
from scipy.spatial import cKDTree
from torch import Tensor
def retrieve_from_table_clf(patient_ids, table_path, ret=None, level='slide', shuffle=False,
    processing_table=None, pid_column='patient_id'):
    """Get info from table, oriented to classification tasks"""
    assert level in ['slide', 'patient']
    if ret is None:
        if level == 'patient':
            ret = ['pid', 'pid2sid', 'pid2label']  # for patient-level task
        else:
            ret = ['sid', 'sid2pid', 'sid2label']  # for slide-level task
    for r in ret:
        assert r in ['pid', 'sid', 'pid2sid', 'sid2pid', 'pid2label', 'sid2label']

    df = pd.read_csv(table_path, dtype={pid_column: str})
    assert_columns = [pid_column, 'pathology_id', 'label']
    for c in assert_columns:
        assert c in df.columns
    if processing_table is not None and callable(processing_table):
        df = processing_table(df)

    pid2loc = dict()
    for i in df.index:
        _p = df.loc[i, pid_column]
        if _p in patient_ids:
            if _p in pid2loc:
                pid2loc[_p].append(i)
            else:
                pid2loc[_p] = [i]

    pid, sid = list(), list()
    pid2sid, pid2label, sid2pid, sid2label = dict(), dict(), dict(), dict()
    for p in patient_ids:
        if p not in pid2loc:
            print('[Warning] Patient ID {} is not found in table {}.'.format(p, table_path))
            continue
        pid.append(p)
        for _i in pid2loc[p]:
            _pid, _sid, _label = df.loc[_i, assert_columns].to_list()
            if _pid in pid2sid:
                pid2sid[_pid].append(_sid)
            else:
                pid2sid[_pid] = [_sid]
            if _pid not in pid2label:
                pid2label[_pid] = _label

            sid.append(_sid)
            sid2pid[_sid] = _pid
            sid2label[_sid] = _label

    if shuffle:
        if level == 'patient':
            pid = random.shuffle(pid)
        else:
            sid = random.shuffle(sid)

    res = []
    for r in ret:
        res.append(eval(r))
    return res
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
def read_patch_data_1(path: str, dtype: str='torch', key='features'):
    r"""Read patch data from path.

    Args:
        path (string): Read data from path.
        dtype (string): Type of return data, default `torch`.
        key (string): Key of return data, default 'features'.
    """
    assert dtype in ['numpy', 'torch']
    ext = osp.splitext(path)[1]

    if ext == '.h5':
        with h5py.File(path, 'r') as hf:
            pdata = hf[key][:]
    elif ext == '.pt':
        pdata = torch.load(path, map_location=torch.device('cpu'))
    elif ext == '.npy':
        pdata = np.load(path)
    else:
        raise ValueError(f'Not support {ext}')
    
    if isinstance(pdata, np.ndarray) and dtype == 'torch':
        return torch.from_numpy(pdata)
    elif isinstance(pdata, Tensor) and dtype == 'numpy':
        return pdata.numpy()
    else:
        return pdata
def read_patch_data_2(path: str, dtype: str='torch', key='features'):
    r"""Read patch data from path.

    Args:
        path (string): Read data from path.
        dtype (string): Type of return data, default `torch`.
        key (string): Key of return data, default 'features'.
    """
    assert dtype in ['numpy', 'torch']
    ext = osp.splitext(path)[1]

    if ext == '.h5':
        with h5py.File(path, 'r') as hf:
            pdata = hf[key][:]
    elif ext == '.pt':
        pdata = torch.load(path, map_location=torch.device('cpu'))
    elif ext == '.npy':
        pdata = np.load(path)
    else:
        raise ValueError(f'Not support {ext}')
    
    if isinstance(pdata, np.ndarray) and dtype == 'torch':
        return torch.from_numpy(pdata)
    elif isinstance(pdata, Tensor) and dtype == 'numpy':
        return pdata.numpy()
    else:
        return pdata

class WSIClf(Dataset):
    # 1. 修改：增加 coord_path 参数
    def __init__(self, patient_ids: list, feat_path: str, table_path: str, feat_format: str, coord_path: str,path_culster:str):
        super(WSIClf, self).__init__()

        self.read_path = feat_path
        self.read_format = feat_format
        self.coord_path = coord_path  # 2. 保存坐标文件夹路径
        self.path_cluster = path_culster
       

        info = ['sid', 'sid2pid', 'sid2label', 'pid2label']
        
        self.sids, self.sid2pid, self.sid2label, self.pid2label = retrieve_from_table_clf(
            patient_ids, table_path, ret=info, level='slide')

    def __len__(self):
        return len(self.sids)

    def __getitem__(self, index):
        start_t = time.perf_counter()

        sid = self.sids[index]
        label = self.sid2label[sid]

        index_t = torch.tensor([index], dtype=torch.int)
        label_t = torch.tensor([label], dtype=torch.long)

        # 1. Read features
        t1 = time.perf_counter()
        full_path = osp.join(self.read_path, sid + '.' + self.read_format)
        feats = read_patch_data_1(full_path, dtype='torch').float()
        t2 = time.perf_counter()

        # 2. Read cluster first
        cluster_path = osp.join(self.path_cluster, sid + '_cluster_graph_v2.pt')
        cluster = torch.load(cluster_path, map_location=torch.device('cpu'))
        t3 = time.perf_counter()

        # 3. New cluster format already contains region coords.
        # Do not read h5 coords in this case.
        has_precomputed_regions = (
            isinstance(cluster, dict)
            and 'regions' in cluster
            and len(cluster['regions']) > 0
        )

        if has_precomputed_regions:
            coords = torch.empty((0, 2), dtype=torch.float32)
        else:
            h5_path = osp.join(self.coord_path, sid + '.h5')
            with h5py.File(h5_path, 'r') as f:
                coords = torch.from_numpy(f['coords'][:]).float()

        t4 = time.perf_counter()

        print(
            f"[Slide {sid}] GetItem total: {t4-start_t:.4f}s | "
            f"Feats: {t2-t1:.4f}s | "
            f"Cluster: {t3-t2:.4f}s | "
            f"Coords: {t4-t3:.4f}s | "
            f"Use h5 coords: {not has_precomputed_regions}"
        )

        return index_t, feats, label_t, coords, cluster