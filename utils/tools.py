import argparse
import yaml
import os.path as osp
import errno
import os
import random
import numpy as np
import torch
from torch.nn import functional as F
import json
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
import wandb

from .logger import *


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-f', required=True, type=str, help="path to the config file")
    parser.add_argument("--seed", '-s', type=int, default=1, help="random number seed and data fold")
    parser.add_argument("--time", '-t', required=True, type=str, help="the current time")
    args = vars(parser.parse_args())
    return args


def get_config(config_path):
    with open(config_path, "r") as setting:
        config = yaml.load(setting, Loader=yaml.FullLoader)
    return config

def mkdir_if_missing(dirname):
    """Create dirname if it is missing."""
    if not osp.exists(dirname):
        try:
            os.makedirs(dirname)
        except OSError as e:
            if e.errno != errno.EEXIST:
                raise


def create_result_dir(result_dir, cfg):
    result_dir = osp.join(result_dir, osp.splitext(osp.basename(cfg['config']))[0], cfg['time'].replace(':', '-'), 'train-data_split_seed_' + str(cfg['seed']))
    mkdir_if_missing(result_dir)
    return result_dir


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print('[setup] seed: {}'.format(seed))


def set_config(config, cfg, save_result_dir):
    config['path_split'] = config['dataset_root_dir'] + config['path_split']
    config['path_feat'] = config['dataset_root_dir'] + config['path_feat']
    config['path_table'] = config['dataset_root_dir'] + config['path_table']

    config['config_file'] = cfg['config']
    config['seed'] = cfg['seed']
    config['time'] = cfg['time']

    config['data_split_seed'] = cfg['seed']
    config['save_result_dir'] = save_result_dir


def init(cfg, config):
    save_result_dir = create_result_dir(config['result_dir'], cfg)
    setup_logger(save_result_dir)
    set_random_seed(cfg['seed'])
    set_config(config, cfg, save_result_dir)


def print_config(config):
    print("**************** MODEL CONFIGURATION ****************")
    for key in config:
        val = config[key]
        keystr = "{}".format(key) + (" " * (24 - len(key)))
        print("{} -->   {}".format(keystr, val))
    print("**************** MODEL CONFIGURATION ****************")


def get_device(gpu_id):
    return torch.device('cuda:' + str(gpu_id) if torch.cuda.is_available() else 'cpu')

def focal_loss(logits, targets, alpha=None, gamma=2.0, reduction='mean'):
    """
    Focal Loss 的函数式实现。
    
    参数:
    - logits: 模型的原始输出 (未经过 Softmax)，形状为 [Batch_size, Num_classes]
    - targets: 真实的标签索引，形状为 [Batch_size]
    - alpha: 类别权重，用于处理类别不平衡 (List 或 Tensor)。默认为 None。
    - gamma: 聚焦参数，控制对简单样本的打压力度。通常设为 2.0。
    - reduction: 'mean', 'sum', 或 'none'。
    """
    # 1. 计算标准的交叉熵损失 (此时不进行 reduction，保留每个样本的独立 loss)
    # ce_loss = -log(p_t)
    ce_loss = F.cross_entropy(logits, targets, weight=alpha, reduction='none')
    
    # 2. 获取目标类别的预测概率 p_t
    # 这是一个非常高效且数值稳定的推导：因为 ce_loss = -log(p_t)，所以 p_t = exp(-ce_loss)
    pt = torch.exp(-ce_loss)
    
    # 3. 计算 Focal Loss 的调制系数 (1 - p_t)^gamma
    focal_term = (1 - pt) ** gamma
    
    # 4. 应用调制系数
    loss = focal_term * ce_loss
    
    # 5. 按照要求进行归约
    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    else:
        return loss
from functools import partial

# (确保你之前写的 focal_loss 纯函数在同一个文件或已被导入)
# def focal_loss(logits, targets, alpha=None, gamma=2.0, reduction='mean'): ...

def get_loss_function(loss_function_name, class_weights=None, gamma=2.0):
    """
    损失函数工厂方法 (进阶版：支持类别不平衡与难样本聚焦)
    
    参数:
    - loss_function_name: 'cross_entropy' 或 'focal_loss'
    - class_weights: 针对不平衡分布计算出的类别权重 (Tensor)
    - gamma: Focal Loss 的聚焦参数 (默认 2.0)
    """
    if loss_function_name == 'cross_entropy':
        # 标准交叉熵同样支持传入 weight 来缓解不平衡
        if class_weights is not None:
            return partial(F.cross_entropy, weight=class_weights)
        return F.cross_entropy
        
    elif loss_function_name == 'focal_loss':
        # 利用 partial 将 alpha 和 gamma 提前绑定，返回一个只需要 (logits, targets) 的新函数
        return partial(focal_loss, alpha=class_weights, gamma=gamma)
        
    else:
        raise NotImplementedError(f"未实现该损失函数: {loss_function_name}")


def get_init_key_frequency(config):
    key_frequency = {}
    for dataset_name in config['dataset_names']:
        key_frequency[dataset_name] = []
    return key_frequency


def get_current_ensemble_classes(config, current_dataset):
    class_ensemble_path = config['class_ensemble_path']
    with open(class_ensemble_path) as f:
        prompts = json.load(f)['0']
    classnames = prompts['classnames']
    templates = prompts['templates']

    current_ensemble_classes = {'ensemble_classes': [], 'count': []}
    for k, v in classnames.items():
        for key, val in v.items():
            current_ensemble_classes['count'].append(len(val) * len(templates))
            for name in val:
                current_ensemble_classes['ensemble_classes'].extend([template.replace('CLASSNAME', name) for template in templates])

        if k == current_dataset:
            break

    return current_ensemble_classes

"""
def get_current_ensemble_classes(config, current_dataset):
    
    
    class_ensemble_path = config['class_ensemble_path']
    with open(class_ensemble_path) as f:
        prompts = json.load(f)['0']
    classnames = prompts['classnames']
    templates = prompts['templates']

    current_ensemble_classes = {'ensemble_classes': [], 'count': []}
    
    for k, v in classnames.items():
        # 避免重复增加大类
        if k.split('_group_')[1] == '2':
            print("运行到："+k)
            break
        for key, val in v.items():
            current_ensemble_classes['count'].append(len(val) * len(templates))
            for name in val:
                current_ensemble_classes['ensemble_classes'].extend([template.replace('CLASSNAME', name) for template in templates])
        
        if k == current_dataset:
            break
    

    return current_ensemble_classes
"""


def rename_keys(d, prefix_name, sep='/'):
    newd = dict()
    for k, v in d.items():
        newd[prefix_name + sep + k] = v
    return newd


def check_feature_distribution(feature, label, save_dir, type='image', epoch=0):
    if type == 'text':
        label = torch.arange(feature.shape[1]).unsqueeze(0).repeat(feature.shape[0], 1).view(-1)
        feature = feature.view(-1, feature.shape[-1])

    print('[epoch {}] check {} feature distribution'.format(epoch, type))

    # NaN
    has_nan = torch.isnan(feature).any()
    if has_nan:
        print("[error] Contains NaN")

    # Inf
    has_inf = torch.isinf(feature).any()
    if has_inf:
        print("[error] Contains Inf")

    # tSNE embeddings
    tsne = TSNE()
    X_embedded = tsne.fit_transform(feature.numpy())

    plt.rcParams['svg.fonttype'] = 'none'
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman"]

    # Define color palette
    NUM_CLUSTER = torch.max(label).item() + 1
    sns.set(style="white", font_scale=1.0)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    palette = sns.color_palette("bright", NUM_CLUSTER)

    # Define custom color mapping for labels
    label_color_mapping = {}
    for i in range(NUM_CLUSTER):
        label_color_mapping[i] = palette[i]

    # Plotting
    sns.scatterplot(x=X_embedded[:, 0], y=X_embedded[:, 1], hue=label.numpy(), legend=False,
                    palette=label_color_mapping, ax=ax, s=3, edgecolors='none', linewidths=0)

    plt.savefig(osp.join(save_dir, '{}_{}.png'.format(type, epoch)), bbox_inches='tight')
    wandb.log({type+'_feature': wandb.Image(plt)})
    plt.close()


def plot_key_matching_heatmap(value, path, dataset='train'):
    value = torch.stack(value, dim=0).numpy()
    plt.figure(dpi=500)
    plt.imshow(value, cmap='hot', interpolation='nearest')
    plt.colorbar()
    plt.savefig(osp.join(path, dataset+'_heatmap.png'))
    wandb.log({dataset+'/heatmap': wandb.Image(plt)})
    plt.close()


def get_current_eval_dataloader(data_loader_dict, current_dataset):
    current_eval_dataloader = {}

    for key, val in data_loader_dict.items():
        current_eval_dataloader[key + '/val'] = val['val']
        current_eval_dataloader[key + '/test'] = val['test']
        if key == current_dataset:
            break

    return current_eval_dataloader