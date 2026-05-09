import numpy as np
import pandas as pd
import random
from torch.utils.data import DataLoader
import torch
from torch.utils.data.dataloader import default_collate
import os.path as osp
import h5py
from torch import Tensor
import torch.nn.functional as F
import os
import torch.nn.functional as F
from fast_pytorch_kmeans import KMeans as PyTorchKMeans
from sklearn.metrics import silhouette_score
from .WSI import WSIClf


def read_datasplit_npz(path: str):
    data_npz = np.load(path, allow_pickle=True)

    pids_train = [str(s) for s in data_npz['train_patients']]
    if 'val_patients' in data_npz:
        pids_val = [str(s) for s in data_npz['val_patients']]
    else:
        pids_val = None
    if 'test_patients' in data_npz:
        pids_test = [str(s) for s in data_npz['test_patients']]
    else:
        pids_test = None
    return pids_train, pids_val, pids_test


def seed_worker(worker_id):
   
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def seed_generator(seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def get_data_loaders(cfg):
    print('[infor] Loading data...')
    data_loaders = {}

    for dataset_name in cfg['dataset_names']:
        print('*' * 10, dataset_name.upper(), '*' * 10)
        data_loader = {}

        # Prepare data splitting
        path_split = cfg['path_split'].format(dataset_name, cfg['data_split_seed'])
        pids_train, pids_val, pids_test = read_datasplit_npz(path_split)
        print('pids_train: count:', len(pids_train), 'value:', pids_train)
        print('pids_val: count:', len(pids_val), 'value:', pids_val)
        print('pids_test: count:', len(pids_test), 'value:', pids_test)
        print('pids: total:', len(pids_train) + len(pids_val) + len(pids_test))

        # Prepare dataset and dataloader
        if cfg['base_model_arch'] == 'CONCH':
            path_feat = cfg['path_feat'].format(dataset_name, cfg['conch_path_feat'])
        else:
            raise NotImplementedError("Please specify a valid architecture.")
        path_table = cfg['path_table'].format(dataset_name, dataset_name.upper())
        import time
        t_start = time.perf_counter()

        train_set = WSIClf(pids_train, path_feat, path_table, cfg['feat_format'],cfg['path_coords'],cfg['path_culster'])
        t_end = time.perf_counter()
        print(f'[infor] Finished loading dataset. Time taken: {t_end - t_start:.2f} seconds')
        print(f'[infor] Time to load dataset: {t_end - t_start:.2f} seconds')
        print('sids_train: count:', len(train_set), 'value:', train_set.sids)
        train_loader = DataLoader(train_set, batch_size=cfg['batch_size'],
                                  generator=seed_generator(cfg['data_split_seed']), num_workers=cfg['num_workers'],
                                  shuffle=True, worker_init_fn=seed_worker, collate_fn=default_collate,pin_memory=True
                                  )
        data_loader['train'] = train_loader

        val_set = WSIClf(pids_val, path_feat, path_table, cfg['feat_format'],cfg['path_coords'],cfg['path_culster'])
        print('sids_val: count:', len(val_set), 'value:', val_set.sids)
        val_loader = DataLoader(val_set, batch_size=cfg['batch_size'],
                                  generator=seed_generator(cfg['data_split_seed']), num_workers=cfg['num_workers'],
                                  shuffle=False, worker_init_fn=seed_worker, collate_fn=default_collate
                                  )
        data_loader['val'] = val_loader

        test_set = WSIClf(pids_test, path_feat, path_table, cfg['feat_format'],cfg['path_coords'],cfg['path_culster']) 
        print('sids_test: count:', len(test_set), 'value:', test_set.sids)
        test_loader = DataLoader(test_set, batch_size=cfg['batch_size'],
                                  generator=seed_generator(cfg['data_split_seed']), num_workers=cfg['num_workers'],
                                  shuffle=False, worker_init_fn=seed_worker, collate_fn=default_collate
                                  )
        data_loader['test'] = test_loader

        print('sids: total:', len(train_set) + len(val_set) + len(test_set))

        pids_train_label_count = {}
        for label in train_set.pid2label.values():
            if label not in pids_train_label_count:
                pids_train_label_count[label] = 1
            else:
                pids_train_label_count[label] += 1
        print('pids_train_label_count:', pids_train_label_count)
        pids_val_label_count = {}
        for label in val_set.pid2label.values():
            if label not in pids_val_label_count:
                pids_val_label_count[label] = 1
            else:
                pids_val_label_count[label] += 1
        print('pids_val_label_count:', pids_val_label_count)
        pids_test_label_count = {}
        for label in test_set.pid2label.values():
            if label not in pids_test_label_count:
                pids_test_label_count[label] = 1
            else:
                pids_test_label_count[label] += 1
        print('pids_test_label_count:', pids_test_label_count)
        sids_train_label_count = {}
        for label in train_set.sid2label.values():
            if label not in sids_train_label_count:
                sids_train_label_count[label] = 1
            else:
                sids_train_label_count[label] += 1
        print('sids_train_label_count:', sids_train_label_count)
        sids_val_label_count = {}
        for label in val_set.sid2label.values():
            if label not in sids_val_label_count:
                sids_val_label_count[label] = 1
            else:
                sids_val_label_count[label] += 1
        print('sids_val_label_count:', sids_val_label_count)
        sids_test_label_count = {}
        for label in test_set.sid2label.values():
            if label not in sids_test_label_count:
                sids_test_label_count[label] = 1
            else:
                sids_test_label_count[label] += 1
        print('sids_test_label_count:', sids_test_label_count)

        data_loaders[dataset_name] = data_loader

    return data_loaders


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



def clustering_and_filter_topk(X, min_k=2, max_k=5, top_percent=0.01):
    """
    输入: X (pdata, 形状为 [N, Dim])
    输出: 
        X_topk: 仅包含每个簇前 top_percent 核心样本的特征 [M, Dim]
        top_indices: 这些样本在原始 pdata 中的全局索引
        best_k: 自动选择的最佳簇数
    """
   

    # 1. 归一化 (确保聚类在单位球面上进行，对余弦相似度友好)
    if X.dim() > 2: X = X.reshape(X.shape[0], -1)
    X_normalized = F.normalize(X, p=2, dim=1)

    # 2. 自动寻找最佳 K 值
    
    n_samples = X.shape[0]
    X_subset = X_normalized[torch.randperm(n_samples)[:5000]] if n_samples > 5000 else X_normalized

    best_k = min_k
    best_score = -1
    for k in range(min_k, max_k + 1):
        kmeans_temp = PyTorchKMeans(n_clusters=k, mode='euclidean', verbose=0)
        labels_temp = kmeans_temp.fit_predict(X_subset)
        score = silhouette_score(X_subset.cpu().numpy(), labels_temp.cpu().numpy())
        
        if score > best_score:
            best_score, best_k = score, k

    

    # 3. 执行全量聚类
    kmeans = PyTorchKMeans(n_clusters=best_k, mode='euclidean', verbose=0)
    labels = kmeans.fit_predict(X_normalized)
    centroids = kmeans.centroids

    # 4. 【核心提取逻辑】筛选每个簇的 Top-K 特征
 
    
    all_top_indices = {}
    
    for i in range(best_k):
        # A. 找出属于当前簇的所有索引
        mask = (labels == i)
        cluster_indices = torch.nonzero(mask).squeeze()
        if cluster_indices.numel() == 0: continue
            
        # B. 计算该簇内所有点到其质心的距离
        cluster_feats = X_normalized[cluster_indices]
        dists = torch.norm(cluster_feats - centroids[i], dim=1)
        
        # C. 排序并取前 Top-K 个
        num_top = max(1, int(cluster_indices.numel() * top_percent))
        _, sorted_rel_idx = torch.sort(dists)
        top_global_idx = cluster_indices[sorted_rel_idx[:num_top]]
        
        all_top_indices['c_'+i] = top_global_idx

    # 5. 合并索引并过滤原始特征
    # 将所有簇的 top 索引合并为一个 Tensor
    final_top_indices = torch.cat(all_top_indices)
    
    # 从原始 pdata (X) 中提取对应特征
    X_topk = X[final_top_indices]
    
    print(f"✨ 处理完成: 原始 {X.shape[0]} -> 剩余 {X_topk.shape[0]}")
    
    return X_topk, final_top_indices, best_k

# === 使用场景示例 ===
# pdata = read_patch_data(pt_file, dtype='torch') # 你的读取函数
# pdata_filtered, indices, k = gpu_clustering_and_filter_topk(pdata)
def read_patch_data(path: str, dtype: str='torch', key='features'):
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


def get_sids(data_loader):
    sids = {}
    for key, value in data_loader.items():
        sids[key] = {}
        for k, v in value.items():
            sids[key][k] = v.dataset.sids
    return sids