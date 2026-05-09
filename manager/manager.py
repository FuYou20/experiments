import torch
import torch.nn as nn
import os.path as osp
import wandb
from types import SimpleNamespace
from torch.optim import Adam, lr_scheduler
from torch import Tensor
from torch.nn.functional import softmax
import pandas as pd
import re
import ast
import openpyxl
import time
from utils import get_device, BinClf_Evaluator, MultiClf_Evaluator, get_loss_function, get_init_key_frequency, mkdir_if_missing, get_current_ensemble_classes, rename_keys, check_feature_distribution, plot_key_matching_heatmap, get_current_eval_dataloader
from models.conch import create_model_from_pretrained
from models import freeze_weight, set_tunable_v, QPMIL_VL, EarlyStopping
from dataset import get_data_loaders, get_sids

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ==========================================
# 1. 基础单元：Manifold Residual Block
# ==========================================
class MRBlock(nn.Module):
    """
    流形残差块：通过固定随机投影(Anchor)保护几何结构，
    通过可训练的低秩路径(LRP)适应特定任务。
    """
    def __init__(self, in_features, out_features, r=64, bias=True):
        super().__init__()
        self.r = r
        
        # 路径 A: 几何锚点 (冻结)
        self.anchor = nn.Linear(in_features, out_features, bias=False)
        nn.init.kaiming_uniform_(self.anchor.weight, a=math.sqrt(5))
        self.anchor.weight.requires_grad = False 
        
        # 路径 B: 低秩残差路径 (可训练)
        self.w2 = nn.Linear(in_features, r, bias=False)  # 降维
        self.act = nn.GELU()
        self.w1 = nn.Linear(r, out_features, bias=False) # 升维
        
        # 初始化 w1 为零，确保起始状态模型等同于随机投影
        nn.init.zeros_(self.w1.weight)
        
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    def forward(self, x):
        path_a = self.anchor(x)
        path_b = self.w1(self.act(self.w2(x)))
        out = path_a + path_b
        return out + self.bias if self.bias is not None else out


# ==========================================
# 2. 核心算子：MR + Nystrom Attention
# ==========================================
class MR_NystromAttention(nn.Module):
    """
    结合了流形保护(MR)与线性复杂度近似(Nystrom)的注意力机制。
    适用于超长序列（如 MIL 中的大 Bag）。
    """
    def __init__(self, embed_dim=512, num_heads=4, dropout=0.15, r=64, num_landmarks=64):
        super().__init__()
        self.head_dim = embed_dim // num_heads
        self.num_heads = num_heads
        self.num_landmarks = num_landmarks
        
        # 使用 MRBlock 进行投影
        self.q_proj = MRBlock(embed_dim, embed_dim, r=r)
        self.k_proj = MRBlock(embed_dim, embed_dim, r=r)
        self.v_proj = MRBlock(embed_dim, embed_dim, r=r)
        self.out_proj = MRBlock(embed_dim, embed_dim, r=r)
        
        self.dropout = nn.Dropout(dropout)

    def iterative_inv(self, mat, n_iter=6):
        """ 迭代法计算矩阵逆的近似 """
        I = torch.eye(mat.size(-1), device=mat.device)
        V = mat.transpose(-2, -1) / (torch.norm(mat, p=1) * torch.norm(mat, p=float('inf')))
        for _ in range(n_iter):
            V = 2 * V - V @ mat @ V
        return V

    def forward(self, query, key, value):
        B, L, D = query.size()
        H, m = self.num_heads, self.num_landmarks

        # 1. 投影与维度转换 [B, H, L, head_D]
        q = self.q_proj(query).view(B, L, H, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(B, L, H, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(B, L, H, self.head_dim).transpose(1, 2)

        # 2. 选取地标点 (Landmarks)
        seg_len = max(1, L // m)
        q_landmarks = F.avg_pool2d(q, kernel_size=(seg_len, 1), stride=(seg_len, 1))
        k_landmarks = F.avg_pool2d(k, kernel_size=(seg_len, 1), stride=(seg_len, 1))

        # 3. 计算 Nystrom 近似
        # 计算核心组件：A(L, m), B(m, m), C(m, L)
        scale = 1.0 / math.sqrt(self.head_dim)
        A = torch.softmax(torch.matmul(q, k_landmarks.transpose(-2, -1)) * scale, dim=-1)
        B_mat = torch.softmax(torch.matmul(q_landmarks, k_landmarks.transpose(-2, -1)) * scale, dim=-1)
        C = torch.softmax(torch.matmul(q_landmarks, k.transpose(-2, -1)) * scale, dim=-1)

        # 4. 矩阵求逆与合并
        B_inv = self.iterative_inv(B_mat)
        # 计算 (A * B_inv * C) * V
        context = A @ B_inv @ (C @ v)

        # 5. 还原形状并投影输出
        context = context.transpose(1, 2).contiguous().view(B, L, D)
        return self.out_proj(context), None


# ==========================================
# 3. 组合层：MR-Nystrom Transformer Layer
# ==========================================
class MR_NystromTransformerLayer(nn.Module):
    """
    完整的 Transformer 编码层，包含 Nystrom 注意力和 MR 化的 FFN。
    修复了参数兼容性问题。
    """
    def __init__(self, d_model=512, nhead=4, dim_feedforward=1024, dropout=0.15, r=64, num_landmarks=64):
        super().__init__()
        self.self_attn = MR_NystromAttention(d_model, nhead, dropout, r, num_landmarks)
        
        self.linear1 = MRBlock(d_model, dim_feedforward, r=r)
        self.linear2 = MRBlock(dim_feedforward, d_model, r=r)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout_attn = nn.Dropout(dropout)
        self.dropout_ffn = nn.Dropout(dropout)
        self.act = nn.GELU()

    # 关键点：必须包含 src_mask 和 src_key_padding_mask 参数
    def forward(self, x, src_mask=None, src_key_padding_mask=None):
        """
        参数:
            x: 输入序列 [Batch, Seq, Dim]
            src_mask: 序列掩码 (PyTorch Encoder 会传入)
            src_key_padding_mask: Padding 掩码 (PyTorch Encoder 会传入)
        """
        # 1. 注意力支路 (Pre-Norm)
        residual = x
        x = self.norm1(x)
        
        # 注意：目前的 Nystrom 实现未显式处理 mask，先透传输入
        # 如果需要处理长短不一的 Bag，后续需在 MR_NystromAttention 中实现 mask 逻辑
        x, _ = self.self_attn(x, x, x) 
        
        x = residual + self.dropout_attn(x)
        
        # 2. FFN 支路
        residual = x
        x = self.norm2(x)
        x = self.linear2(self.act(self.linear1(x)))
        x = residual + self.dropout_ffn(x)
        
        return x
class MR_MultiheadAttention(nn.Module):
    # 🌟 [修改] __init__ 增加 temperature 参数，默认设为 0.05
    def __init__(self, embed_dim=512, num_heads=4, dropout=0.15, r=64, temperature=0.05):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == self.embed_dim, "embed_dim 必须能被 num_heads 整除"

        self.temperature = temperature # 🌟 [新增] 保存温度值

        # 核心：使用 MRBlock 替代线性投影，保护流形
        self.q_proj = MRBlock(embed_dim, embed_dim, r=r)
        self.k_proj = MRBlock(embed_dim, embed_dim, r=r)
        self.v_proj = MRBlock(embed_dim, embed_dim, r=r)
        self.out_proj = MRBlock(embed_dim, embed_dim, r=r)
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value):
        # query shape: [B, L_q, D] -> 比如原型 [1, 4, 512]
        # key shape:   [B, L_k, D] -> 比如 Bag [1, 138, 512]
        B, L_q, _ = query.size()
        _, L_k, _ = key.size()
        H = self.num_heads

        # 1. 线性映射并分头
        q = self.q_proj(query).view(B, L_q, H, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(B, L_k, H, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(B, L_k, H, self.head_dim).transpose(1, 2)

        # 2. 计算注意力分数 [B, H, L_q, L_k]
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        
        # ==========================================
        # 🌟 [核心修复]：施加额外的温度缩放 (Temperature Scaling)
        # ==========================================
        # 原本 scores 之间的差异极小，除以一个很小的值（如 0.05），
        # 相当于把差异放大了 20 倍！再经过 Softmax 的指数放大，就能形成明显的波峰。
        scores = scores / self.temperature
        
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 3. 聚合 Value [B, H, L_q, head_dim]
        attn_output = torch.matmul(attn_weights, v)
        
        # 4. 拼接多头并经过最终的 MRBlock
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, L_q, self.embed_dim)
        out = self.out_proj(attn_output)

        return out, attn_weights.mean(dim=1)
class Manager(object):
    def __init__(self, cfg):
        self.cfg = cfg

        self.device = get_device(cfg['cuda_id'])

        if cfg['base_model_arch'] == 'CONCH':
            self.base_model, _ = create_model_from_pretrained("conch_ViT-B-16", checkpoint_path=cfg['conch_ckpt_path'], device=self.device)
            self.base_model.eval()
            self.base_model.dtype = self.base_model.logit_scale.dtype
            self.embedding_dim = self.base_model.text.ln_final.weight.shape[0] # D_e: embedding dimension of E_txt
            self.feature_dim = self.base_model.visual.proj_contrast.shape[1] # D_f: output feature dimension of encoder E_img and E_txt
        else:
            raise NotImplementedError("Please specify a valid architecture.")
        freeze_weight(self.base_model, cfg['base_model_arch'])
        self.dtype = self.base_model.dtype

        self.writer = None

        self.model = None
        self.optimizer = None
        self.lr_scheduler = None
        self.early_stop = None

        self.b_evaluator = BinClf_Evaluator()
        self.m_evaluator = MultiClf_Evaluator()

        self.loss_function = get_loss_function(cfg['loss_function'])
        print('[setup] loss function:', cfg['loss_function'])

        self.current_dataset = None
        self.current_save_result_dir = None
        self.current_ensemble_classes = None

        self.data_loader = get_data_loaders(cfg)
        self.sids = get_sids(self.data_loader)
        # 1. 定义 Context Encoder (Transformer)
        # 1. 定义 Context Encoder (Transformer)
        r_val = 64 
        
        # 1. 替换 Context Encoder (仅包装一层我们手写的 Layer)
        encoder_layer = MR_NystromTransformerLayer(
    d_model=512, 
    nhead=4, 
    dim_feedforward=512, 
    dropout=0.4, 
    r=r_val, 
    num_landmarks=64
)

        # 构建多层 Encoder
        self.context_encoder = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=1
        ).to(self.device)
        # 1. 定义标准的 Multihead Cross-Attention 模块
        # 在定义 cross_attention 的地方加上 temperature 参数
        self.cross_attention = MR_MultiheadAttention(
            embed_dim=512, 
            num_heads=4, 
            dropout=0.15, 
            r=r_val,
            temperature=0.2  # 🌟 [新增] 控制注意力尖锐程度的核心枢纽
        ).to(self.device)
        
        # 加载特征 (建议加上 .to(self.dtype) 保持数据精度一致)
        # loaded_features = torch.load('/data1/chengyinguo/experiments/250923_QPMIL-VL/250923_QPMIL-VL/QPMIL-VL/models/v_center_features_2.pt').to(self.device).to(self.dtype)
        
       
       

        
        self.learnable_prototypes = None
        

        # 2. (可选) 打印出来，就像你打印 key 和 prompt 一样，确认结构
        print('[setup] Context Encoder initialized:\n{}'.format(self.context_encoder))
        
        # 3. 配置优化器 (这是最关键的一步)
        if cfg['opt_name'] == 'adam':
            # 初始化 key 和 prompt (保持你原有的代码)
            self.key = nn.ParameterList([nn.Parameter(0.02 * torch.randn(1, self.feature_dim, dtype=self.dtype, device=self.device)) for _ in range(cfg['pool_size'])])
            self.prompt = nn.ParameterList([nn.Parameter(0.02 * torch.randn(1, cfg['prompt_length'], self.embedding_dim, dtype=self.dtype, device=self.device)) for _ in range(cfg['pool_size'])])
            
            self.learnable_prototypes = nn.Parameter(
    0.02 * torch.randn(4, 512, dtype=self.dtype, device=self.device)
)
            self.base_learnable_prototypes = nn.Parameter(
    0.02 * torch.randn(4, 512, dtype=self.dtype, device=self.device)
)
            # 初始化 Tunable Vector (保持你原有的代码)
            self.tunable_v = nn.ParameterList([nn.Parameter(torch.zeros(class_num, self.feature_dim, dtype=self.dtype, device=self.device)) for class_num in cfg['dataset_subtype_num']])
            prototype_lr = cfg['adam_lr'] * 0.1
            # ==========================================
            # [核心修改] 把所有东西塞进参数组列表，并过滤冻结权重
            # ==========================================
            param_groups = [
                {'params': self.key},
                {'params': self.prompt},
                {'params': self.tunable_v,'lr':cfg['adam_lr'] },
                
                # # [新增] 将你的原型特征加入优化器，使其可以在训练中微调！
                # {'params':self.learnable_prototypes},
                # {'params':self.base_learnable_prototypes},
                
                # [修改点]：只将 requires_grad 为 True 的参数传给优化器
                # 这样就能完美避开 MRBlock 里面被冻结的 Geometric Anchor 权重
                {'params': filter(lambda p: p.requires_grad, self.context_encoder.parameters())},
                {'params': filter(lambda p: p.requires_grad, self.cross_attention.parameters())}
            ]

            self.optimizer = torch.optim.Adam(
                param_groups, 
                lr=cfg['adam_lr'], 
                weight_decay=cfg['adam_weight_decay'],
                eps=cfg['adam_eps']
            )
            print('[setup] Optimizer created. Including ContextEncoder params and Learnable Prototypes.')
            
        else:
            raise NotImplementedError('Invalid optimizer')

        self.train_key_frequency = get_init_key_frequency(cfg)
        self.val_key_frequency = get_init_key_frequency(cfg)

        self.sum_test_acc = 0
        self.test_acc = []
    def count_trainable_parameters(self,optimizer):
        total_params = 0
        print("\n" + "="*50)
        print("🔥 Trainable Parameter Breakdown:")
        for i, param_group in enumerate(optimizer.param_groups):
            group_params = sum(p.numel() for p in param_group['params'] if p.requires_grad)
            total_params += group_params
            print(f"Group {i} params: {group_params:,}")
            
        print("-" * 50)
        print(f"Total Trainable Parameters: {total_params:,} ({total_params / 1e6:.2f} M)")
        print("="*50 + "\n")
    
    def incre_train(self):
        self.count_trainable_parameters(self.optimizer)
        for dataset_name in self.cfg['dataset_names']:
            self.cfg['task_num'] += 1
            print('[train] Task: {}, Dataset: {}'.format(self.cfg['task_num'], dataset_name))

            self.current_dataset = dataset_name
            self.current_save_result_dir = osp.join(self.cfg['save_result_dir'], dataset_name+'-task'+str(self.cfg['task_num']))
            mkdir_if_missing(self.current_save_result_dir)
            self.current_ensemble_classes = get_current_ensemble_classes(self.cfg, self.current_dataset)
            print('[infor] Current dataset: {}'.format(self.current_dataset))
            print('[infor] Current save result dir: {}'.format(self.current_save_result_dir))
            print('[infor] Current ensemble classes: {}'.format(self.current_ensemble_classes))

            # wandb writer
            project_name = 'QPMIL-VL_' + self.cfg['save_result_dir'].split('/')[1] + '_' + self.cfg['save_result_dir'].split('/')[2]
            run_name = self.cfg['save_result_dir'].split('/')[-1] + '-' + dataset_name + '-task' + str(self.cfg['task_num'])
            self.writer = wandb.init(project=project_name, name=run_name, dir=self.current_save_result_dir, config=self.cfg, reinit=True)
            print('[setup] Wandb writer construction completed')

            # model
            set_tunable_v(self.tunable_v, self.cfg['task_num']) # Only the tunable vectors of the current dataset classes are trained.
            self.model = QPMIL_VL(self.cfg, self.base_model,
                                  self.device, self.key,self.prompt, 
                                  self.tunable_v,self.learnable_prototypes,self.base_learnable_prototypes,self.current_ensemble_classes, 
                                  self.train_key_frequency,self.context_encoder,self.cross_attention)
            print('[setup] Model construction completed')

            # optimizer
            if self.cfg['opt_name'] == 'adam':
                cfg_optimizer = SimpleNamespace(opt=self.cfg['opt_name'], weight_decay=self.cfg['adam_weight_decay'],
                                                lr=self.cfg['adam_lr'], opt_eps=self.cfg['adam_eps'], opt_betas=None,
                                                momentum=None)
                self.optimizer = Adam(self.model.parameters(), lr=cfg_optimizer.lr,
                                      weight_decay=cfg_optimizer.weight_decay, eps=cfg_optimizer.opt_eps)
            else:
                raise NotImplementedError('Invalid optimizer')
            print("[setup] optimizer:", cfg_optimizer)

            # lr_scheduler
            cfg_lr_scheduler = SimpleNamespace(name=self.cfg['lrs_name'], mode=self.cfg['lrs_mode'],
                                               factor=self.cfg['lrs_factor'],
                                               patience=self.cfg['lrs_patience'][self.cfg['task_num'] - 1],
                                               threshold=self.cfg['lrs_threshold'],
                                               threshold_mode=self.cfg['lrs_threshold_mode'],
                                               verbose=self.cfg['lrs_verbose'])
            if cfg_lr_scheduler.name == 'ReduceLROnPlateau':
                self.lr_scheduler = lr_scheduler.ReduceLROnPlateau(self.optimizer, mode=cfg_lr_scheduler.mode,
                                                                   factor=cfg_lr_scheduler.factor,
                                                                   patience=cfg_lr_scheduler.patience,
                                                                   threshold=cfg_lr_scheduler.threshold,
                                                                   threshold_mode=cfg_lr_scheduler.threshold_mode,
                                                                   verbose=cfg_lr_scheduler.verbose)
            else:
                raise NotImplementedError('Invalid lr scheduler')
            print("[setup] lr_scheduler:", cfg_lr_scheduler)

            # early_stop
            self.early_stop = EarlyStopping(warmup=self.cfg['es_warmup'],
                                            patience=self.cfg['es_patience'][self.cfg['task_num'] - 1],
                                            verbose=self.cfg['es_verbose'], threshold=self.cfg['es_threshold'])
            print(f"[setup] early_stop: warmup={self.cfg['es_warmup']}, patience={self.cfg['es_patience'][self.cfg['task_num'] - 1]}, verbose={self.cfg['es_verbose']}, threshold={self.cfg['es_threshold']}")

            # run training
            self._run_training()

            # load best checkpoint
            # load best checkpoint
            if self.cfg['load_best_ckpt']:
                print('[infor] loading best checkpoint...')
                best_ckpt_path = osp.join(self.current_save_result_dir, 'model_ckpts', 'best.pth')
                checkpoint = torch.load(best_ckpt_path, map_location=self.device)

                if self.cfg['opt_name'] == 'adam':
                    # 定义所有需要被恢复的可训练组件名字
                    target_keys = ['key', 'prompt', 'tunable_v', 'learnable_prototypes', 'context_encoder', 'cross_attention']
                    
                    for k, value in checkpoint.items():
                        if any(target in k for target in target_keys):
                            if k in self.model.state_dict():
                                self.model.state_dict()[k].copy_(value)
                else:
                    raise NotImplementedError('Invalid optimizer')

            # evaluate at val/test dataset
            eval_result_dir = osp.join(self.current_save_result_dir, 'eval_results')
            mkdir_if_missing(eval_result_dir)
            current_eval_dataloader = get_current_eval_dataloader(self.data_loader, self.current_dataset)
            self._eval_all(current_eval_dataloader, eval_result_dir)
            print('[eval at val/test dataset] Path where the evaluation result is saved:', eval_result_dir)

            # calculate masked metrics at val/test dataset
            masked_eval_result_dir = eval_result_dir
            self._eval_masked_metrics(current_eval_dataloader, masked_eval_result_dir)
            print('[cal masked metrics at val/test dataset] Path where the evaluation result is saved:', masked_eval_result_dir)

        average_test_acc = self.sum_test_acc / len(self.cfg['dataset_names'])
        print('[result] Average test acc: {:.6f}'.format(average_test_acc))
        wandb.log({'result/avg_test_acc': average_test_acc})

        if self.cfg['data_split_seed'] == self.cfg['total_fold']:
            metrics_dir = osp.join(osp.dirname(osp.dirname(self.current_save_result_dir)), 'metrics')
            mkdir_if_missing(metrics_dir)

            for fold_num in range(1, self.cfg['total_fold'] + 1):
                with open(osp.join(metrics_dir, 'test_acc.txt'), 'a') as f:
                    read_path = osp.join(re.sub(r'_\d+$', '_' + str(fold_num), osp.dirname(self.current_save_result_dir)), 'metrics/test_acc.txt')
                    with open(read_path, 'r') as file_read:
                        f.write(file_read.read() + '\n')

                with open(osp.join(metrics_dir, 'val_acc.txt'), 'a') as f:
                    read_path = osp.join(re.sub(r'_\d+$', '_' + str(fold_num), osp.dirname(self.current_save_result_dir)), 'metrics/val_acc.txt')
                    with open(read_path, 'r') as file_read:
                        f.write(file_read.read() + '\n')

                with open(osp.join(metrics_dir, 'test_mask_acc.txt'), 'a') as f:
                    read_path = osp.join(re.sub(r'_\d+$', '_' + str(fold_num), osp.dirname(self.current_save_result_dir)), 'metrics/test_mask_acc.txt')
                    with open(read_path, 'r') as file_read:
                        f.write(file_read.read() + '\n')

                with open(osp.join(metrics_dir, 'test_mask_auc.txt'), 'a') as f:
                    read_path = osp.join(re.sub(r'_\d+$', '_' + str(fold_num), osp.dirname(self.current_save_result_dir)), 'metrics/test_mask_auc.txt')
                    with open(read_path, 'r') as file_read:
                        f.write(file_read.read() + '\n')

            result_metric_list = []
            for fold_num in range(1, self.cfg['total_fold'] + 1):
                read_path = osp.join(re.sub(r'_\d+$', '_' + str(fold_num), osp.dirname(self.current_save_result_dir)), 'metrics/test_acc.txt')
                with open(read_path, 'r') as file_read:
                    result_metric_list.extend(ast.literal_eval(file_read.read()))
            for fold_num in range(1, self.cfg['total_fold'] + 1):
                read_path = osp.join(re.sub(r'_\d+$', '_' + str(fold_num), osp.dirname(self.current_save_result_dir)), 'metrics/test_mask_acc.txt')
                with open(read_path, 'r') as file_read:
                    result_metric_list.append(ast.literal_eval(file_read.read()))
            for fold_num in range(1, self.cfg['total_fold'] + 1):
                read_path = osp.join(re.sub(r'_\d+$', '_' + str(fold_num), osp.dirname(self.current_save_result_dir)), 'metrics/test_mask_auc.txt')
                with open(read_path, 'r') as file_read:
                    result_metric_list.append(ast.literal_eval(file_read.read()))
            for fold_num in range(1, self.cfg['total_fold'] + 1):
                read_path = osp.join(re.sub(r'_\d+$', '_' + str(fold_num), osp.dirname(self.current_save_result_dir)), 'metrics/val_acc.txt')
                with open(read_path, 'r') as file_read:
                    result_metric_list.append(ast.literal_eval(file_read.read()))

            wb = openpyxl.load_workbook(self.cfg['eval_template_path'])
            ws = wb.active
            ws.cell(row=2, column=2, value=osp.dirname(osp.dirname(self.current_save_result_dir)).split('/')[-1])
            for i in range(4):
                ws.cell(row=3, column=i+5, value=self.cfg['dataset_names'][i])
            for row_index, row in enumerate(result_metric_list, start=4):
                for col_index, value in enumerate(row, start=5):
                    ws.cell(row=row_index, column=col_index, value=value)
            wb.save(osp.join(metrics_dir, osp.dirname(osp.dirname(self.current_save_result_dir)).split('/')[-1] + ' result.xlsx'))
            wb.close()

    def _eval_masked_metrics(self, data_loaders, masked_eval_result_dir):
        if self.current_dataset == self.cfg['dataset_names'][-1]:
            test_mask_acc = []
            test_mask_auc = []

        for k, data_loader in data_loaders.items():
            cltor = self.eval_model(self.model, data_loader)

            for k_cltor, v_cltor in cltor.items():
                label_shift = self.cfg['dataset_label_shift'][self.cfg['dataset_names'].index(k.split('/')[0])]
                v_cltor['y_hat'] = v_cltor['y_hat'][:, label_shift:label_shift + self.cfg['dataset_subtype_num'][self.cfg['dataset_names'].index(k.split('/')[0])]] # mask irrelevant logits
                if_binary = v_cltor['y_hat'].shape[1] == 2
                eval_results = self._eval_and_print(v_cltor, name=k + '/masked/' + k_cltor, if_binary=if_binary)

                if self.current_dataset == self.cfg['dataset_names'][-1]:
                    if k.split('/')[-1] == 'test':
                        mask_acc = eval_results['acc@mid'] if if_binary else eval_results['acc']
                        mask_acc = round(mask_acc, 6)
                        test_mask_acc.append(mask_acc)

                        mask_auc = eval_results['auc']
                        mask_auc = round(mask_auc, 6)
                        test_mask_auc.append(mask_auc)

                sids = self._get_unique_sids(k, v_cltor['idx'])
                path_save_pred = masked_eval_result_dir + '/masked-' + k.replace('/', '-') + '.csv'
                self._save_prediction_clf(sids, v_cltor['y'], v_cltor['y_hat'], path_save_pred, binary=if_binary)

        if self.current_dataset == self.cfg['dataset_names'][-1]:
            metrics_dir = osp.join(osp.dirname(self.current_save_result_dir), 'metrics')
            mkdir_if_missing(metrics_dir)

            with open(osp.join(metrics_dir, 'test_mask_acc.txt'), 'w') as f:
                f.write(str(test_mask_acc))

            with open(osp.join(metrics_dir, 'test_mask_auc.txt'), 'w') as f:
                f.write(str(test_mask_auc))

    def _eval_all(self, data_loaders, eval_result_dir):
        current_test_acc = []

        if self.current_dataset == self.cfg['dataset_names'][-1]:
            val_acc = []

        for k, data_loader in data_loaders.items():
            cltor = self.eval_model(self.model, data_loader)

            for k_cltor, v_cltor in cltor.items():
                v_cltor['y'] += self.cfg['dataset_label_shift'][self.cfg['dataset_names'].index(k.split('/')[0])] # label shift
                if_binary = len(self.current_ensemble_classes['count']) == 2
                eval_results = self._eval_and_print(v_cltor, name=k+'/'+k_cltor, if_binary=if_binary)

                if self.current_dataset == self.cfg['dataset_names'][-1] and k.split('/')[-1] == 'test':
                    self.sum_test_acc += eval_results['acc@mid'] if if_binary else eval_results['acc']

                if k.split('/')[-1] == 'test':
                    acc = eval_results['acc@mid'] if if_binary else eval_results['acc']
                    acc = round(acc, 6)
                    current_test_acc.append(acc)

                if self.current_dataset == self.cfg['dataset_names'][-1]:
                    if k.split('/')[-1] == 'val':
                        acc = eval_results['acc@mid'] if if_binary else eval_results['acc']
                        acc = round(acc, 6)
                        val_acc.append(acc)

                sids = self._get_unique_sids(k, v_cltor['idx'])
                path_save_pred = eval_result_dir + '/' + k.replace('/', '-') + '.csv'
                self._save_prediction_clf(sids, v_cltor['y'], v_cltor['y_hat'], path_save_pred, binary=if_binary)

        self.test_acc.append(current_test_acc)

        if self.current_dataset == self.cfg['dataset_names'][-1]:
            metrics_dir = osp.join(osp.dirname(self.current_save_result_dir), 'metrics')
            mkdir_if_missing(metrics_dir)

            with open(osp.join(metrics_dir, 'test_acc.txt'), 'w') as f:
                f.write(str(self.test_acc))

            with open(osp.join(metrics_dir, 'val_acc.txt'), 'w') as f:
                f.write(str(val_acc))

    def _get_unique_sids(self, k, idxs, concat=None):
        dataset_name = k.split('/')[0]
        dataset_split = k.split('/')[-1]
        sids = self.sids[dataset_name][dataset_split]
        idxs = idxs.tolist()
        if concat is None:
            return [sids[i] for i in idxs]
        else:
            return [sids[v] + "-" + str(concat[i].item()) for i, v in enumerate(idxs)]

    def _save_prediction_clf(self, sids, y_true, y_pred, save_path, binary=True, forgetting=False):
        if isinstance(y_true, Tensor):
            y_true = y_true.numpy()
        if isinstance(y_pred, Tensor):
            # pred is logit
            y_pred = softmax(y_pred, dim=1)  # apply softmax to logit outputs (N, num_cls)
            y_pred = y_pred.numpy()

        assert len(sids) == len(y_true)
        assert len(sids) == len(y_pred)

        save_data = {'sids': sids, 'y': y_true}
        cols = ['sids', 'y']
        if binary:
            save_data['y_hat'] = y_pred[:, 1]
            cols.append('y_hat')
        else:
            for i in range(y_pred.shape[-1]):
                _col = 'y_hat_' + str(i)
                save_data[_col] = y_pred[:, i]
                cols.append(_col)

        df = pd.DataFrame(save_data, columns=cols)
        df.to_csv(save_path, index=False)

        wandb_display_name = osp.splitext(osp.basename(save_path))[0].replace('-', '/')+"/dataframe"
        wandb.log({'forgetting_process/'+wandb_display_name if forgetting else wandb_display_name: wandb.Table(dataframe=df)})

    def _run_training(self):
        # iterative training
        last_epoch = -1

        for epoch in range(self.cfg['epochs'][self.cfg['task_num'] - 1]):
            last_epoch = epoch + 1
            print('[train] fold: {}, task: {}, epoch: {}'.format(self.cfg['data_split_seed'], self.cfg['task_num'], last_epoch))
            print('[train] lr={:.8f}'.format(self.optimizer.param_groups[0]['lr']))
            wandb.log({'train/lr/val': self.optimizer.param_groups[0]['lr']})
            self.cfg['current_epoch'] = epoch
            # val datasets of previous tasks are also evaluated during training
            # supervise the catastrophic forgetting process
            if self.cfg['check_forgetting_process']:
                for k, v in self.data_loader.items():
                    if k == self.current_dataset:
                        break
                    eval_cltor = self.eval_model(self.model, v['val'])
                    for k_cltor, v_cltor in eval_cltor.items():
                        v_cltor['y'] += self.cfg['dataset_label_shift'][self.cfg['dataset_names'].index(k)]  # label shift
                        if_binary = len(self.current_ensemble_classes['count']) == 2
                        self._eval_and_print(v_cltor, name='forgetting_process/' + k + '/val/' + k_cltor, at_epoch=last_epoch, if_binary=if_binary)

                        sids = self._get_unique_sids(k + '/val', v_cltor['idx'])
                        forgetting_save_dir = osp.join(self.current_save_result_dir, 'forgetting_process')
                        mkdir_if_missing(forgetting_save_dir)
                        forgetting_save_path = osp.join(forgetting_save_dir, k + '-val.csv')
                        self._save_prediction_clf(sids, v_cltor['y'], v_cltor['y_hat'], forgetting_save_path, binary=if_binary, forgetting=True)

            train_cltor = self._train_each_epoch()

            for k_cltor, v_cltor in train_cltor.items():
                self.train_key_frequency[self.current_dataset].append(v_cltor['all_key_frequencies'])
                if_binary = len(self.current_ensemble_classes['count']) == 2
                self._eval_and_print(v_cltor, name='train/'+k_cltor, at_epoch=last_epoch, if_binary=if_binary)

            eval_results = None
            eval_cltor = self.eval_model(self.model, self.data_loader[self.current_dataset]['val'])
            for k_cltor, v_cltor in eval_cltor.items():
                self.val_key_frequency[self.current_dataset].append(v_cltor['all_key_frequencies'])

                v_cltor['y'] += self.cfg['dataset_label_shift'][self.cfg['task_num'] - 1] # label shift
                if_binary = len(self.current_ensemble_classes['count']) == 2
                eval_results = self._eval_and_print(v_cltor, name='val/'+k_cltor, at_epoch=last_epoch, if_binary=if_binary)
                val_loss = eval_results['loss']
                val_acc = eval_results['acc@mid'] if if_binary else eval_results['acc']
                if self.cfg['only_val_loss']:
                    monitor_metric = val_loss
                else:
                    monitor_metric =  0.7 * (1 - val_acc) + 0.3 * val_loss

            if last_epoch > self.cfg['lrs_warmup']:
                self.lr_scheduler.step(monitor_metric)
            self.early_stop(last_epoch, monitor_metric)

            if self.early_stop.save_ckpt():
                self._save_model(last_epoch, ckpt_type='best')
                print("[save best model] best model saved at epoch {}".format(last_epoch))

                if self.cfg['check_feature']:
                    save_dir = osp.join(self.current_save_result_dir, 'check_feature')
                    mkdir_if_missing(save_dir)
                    for k_cltor, v_cltor in train_cltor.items():
                        check_feature_distribution(v_cltor['all_feature_dict']['image'], v_cltor['y'], save_dir, type='image', epoch=last_epoch)
                        check_feature_distribution(v_cltor['all_feature_dict']['text'], v_cltor['y'], save_dir, type='text', epoch=last_epoch)
            if self.early_stop.stop():
                break

        self._save_model(last_epoch, ckpt_type='last')
        print("[save last model] last model saved at epoch {}".format(last_epoch))

        if self.cfg['check_key_matching']:
            print('[all key matching frequency on train dataset]', self.train_key_frequency[self.current_dataset])
            print('[all key matching frequency on validation dataset]', self.val_key_frequency[self.current_dataset])
            key_matching_save_dir = osp.join(self.current_save_result_dir, 'key_matching')
            mkdir_if_missing(key_matching_save_dir)
            plot_key_matching_heatmap(self.train_key_frequency[self.current_dataset], key_matching_save_dir, dataset='train')
            plot_key_matching_heatmap(self.val_key_frequency[self.current_dataset], key_matching_save_dir, dataset='val')

    def _save_model(self, epoch, ckpt_type='best'):
        net_ckpt_dict = self._get_state_dict(epoch)
        save_dir = osp.join(self.current_save_result_dir, 'model_ckpts')
        mkdir_if_missing(save_dir)
        torch.save(net_ckpt_dict, save_dir+f'/{ckpt_type}.pth')

    def _get_state_dict(self, epoch=None):
        if self.cfg['opt_name'] == 'adam':
            return_dict = {'epoch': epoch}
            
            # 定义所有需要被保存的可训练组件名字
            target_keys = ['key', 'prompt', 'tunable_v', 'learnable_prototypes', 'context_encoder', 'cross_attention']
            
            saved_params = {}
            for k, v in self.model.state_dict().items():
                if any(target in k for target in target_keys):
                    saved_params[k] = v
                    
            return_dict.update(saved_params)
        else:
            raise NotImplementedError('Invalid optimizer')

        return return_dict

    @torch.no_grad()
    def eval_model(self, model, loader, ckpt_path=None):
        if ckpt_path is not None:
            pass
        model.eval()

        idx_collector, x_collector, y_collector,coords_collector,cluster_collector= [], [], [], [],[]
        all_idx, all_pred, all_gt, all_key_frequencies = [], [], [], torch.zeros(self.cfg['pool_size'], dtype=torch.int)
        i_batch = 0
        eval_every_batch = self.cfg['eval_every_batch']

        for data_idx, data_x, data_y,coords,cluster in loader: # [B, 1], [B, N, C], [B, 1]: B = 1
            i_batch += 1

            data_x = data_x.to(self.device)

            x_collector.append(data_x)
            y_collector.append(data_y)
            idx_collector.append(data_idx)
            coords_collector.append(coords)
            cluster_collector.append(cluster)

            # in a mini_batch
            if i_batch % eval_every_batch == 0:
                # evaluate network
                cur_pred, key_indices = model(x_collector, is_eval=True,coords=coords_collector,custer=cluster_collector) # [MB, num_cls]
                all_pred.append(cur_pred.detach().cpu())
                all_gt.append(torch.cat(y_collector, dim=0))
                all_idx.append(torch.cat(idx_collector, dim=0))

                key_indices = key_indices.detach().cpu()
                key_frequencies = torch.zeros(self.cfg['pool_size'], dtype=torch.int)
                for index in key_indices.flatten():
                    key_frequencies[index] += 1
                all_key_frequencies += key_frequencies

                # reset mini-batch
                idx_collector, x_collector, y_collector,coords_collector,cluster_collector = [], [], [], [],[]
                torch.cuda.set_device(self.cfg['cuda_id'])
                torch.cuda.empty_cache()

        all_pred = torch.cat(all_pred, dim=0)  # [num_slide, num_cls]
        all_gt = torch.cat(all_gt, dim=0).squeeze(1)  # [num_slide, ]
        all_idx = torch.cat(all_idx, dim=0).squeeze(1)  # [num_slide, ]

        eval_cltor = dict()
        eval_cltor['pred'] = {'y': all_gt, 'y_hat': all_pred, 'idx': all_idx, 'all_key_frequencies': all_key_frequencies}

        return eval_cltor

    def _eval_and_print(self, cltor, name='', at_epoch=None, if_binary=True):
        if if_binary:
            eval_results = self.b_evaluator.compute(cltor, self.cfg['b_metrics_list'], self.cfg['loss_function'])
        else:
            eval_results = self.m_evaluator.compute(cltor, self.cfg['m_metrics_list'], self.cfg['loss_function'])
        wandb_eval_results = rename_keys(eval_results, name, sep='/')

        print("[{}] At epoch {}:".format(name, at_epoch), end=' ')
        print(' '.join(['{}={:.6f},'.format(k, v) for k, v in eval_results.items()]))
        wandb.log(wandb_eval_results)

        return eval_results

    
  

    def _train_each_epoch(self):
            self.model.eval() # 注意：这里是 train 阶段，但用了 eval()，这通常用于提特征或只训练特定层

            idx_collector, x_collector, y_collector, coords_collector, culster_collector = [], [], [], [], []
            all_pred, all_gt, all_key_frequencies, all_feature_dict = [], [], torch.zeros(self.cfg['pool_size'], dtype=torch.int), {'image': [], 'text': []}
            i_batch = 0
            train_loader = self.data_loader[self.current_dataset]['train']
            bp_every_batch = self.cfg['bp_every_batch']

            # === Epoch 总耗时统计累加器 ===
            time_data_load_total = 0.0
            time_to_gpu_total = 0.0
            time_update_net_total = 0.0
            time_metrics_cpu_total = 0.0
            time_empty_cache_total = 0.0
            
            # === 当前 Mini-Batch 耗时统计累加器 ===
            mb_time_data_load = 0.0
            mb_time_to_gpu = 0.0

            torch.cuda.synchronize()
            epoch_start_time = time.perf_counter()
            data_load_start = time.perf_counter()

            for data_idx, data_x, data_y, coords, cluster in train_loader: # [B, 1], [B, N, C], [B, 1]: B = 1
                data_load_end = time.perf_counter()
                curr_load_time = data_load_end - data_load_start
                mb_time_data_load += curr_load_time
                time_data_load_total += curr_load_time
                
                i_batch += 1

                data_y += self.cfg['dataset_label_shift'][self.cfg['task_num'] - 1] # label shift
                
                # --- 1. 记录数据搬运至 GPU 的耗时 ---
                to_gpu_start = time.perf_counter()
                data_x = data_x.to(self.device, non_blocking=True) # 建议加上 non_blocking=True 加速
                data_y = data_y.to(self.device, non_blocking=True)
                torch.cuda.synchronize()
                curr_to_gpu_time = time.perf_counter() - to_gpu_start
                mb_time_to_gpu += curr_to_gpu_time
                time_to_gpu_total += curr_to_gpu_time

                x_collector.append(data_x)
                y_collector.append(data_y)
                idx_collector.append(data_idx)
                coords_collector.append(coords)
                culster_collector.append(cluster)

                # in a mini-batch
                if i_batch % bp_every_batch == 0:
                    # --- 2. 记录网络更新耗时 (Forward + Backward) ---
                    torch.cuda.synchronize()
                    update_start = time.perf_counter()
                    cur_pred, key_indices, feature_dict = self._update_network(i_batch, x_collector, y_collector, idx_collector, coords_collector, culster_collector) # [MB, num_cls]
                    torch.cuda.synchronize()
                    mb_time_update = time.perf_counter() - update_start
                    time_update_net_total += mb_time_update

                    # --- 3. 记录数据移回 CPU 和指标计算的耗时 ---
                    metrics_start = time.perf_counter()
                    all_pred.append(cur_pred.detach().cpu())
                    all_gt.append(torch.cat(y_collector, dim=0).detach().cpu())

                    key_indices = key_indices.detach().cpu()
                    key_frequencies = torch.zeros(self.cfg['pool_size'], dtype=torch.int)
                    for index in key_indices.flatten():
                        key_frequencies[index] += 1
                    all_key_frequencies += key_frequencies
                    if self.cfg['print_mb_key_matching']:
                        print('[key matching frequencies]', key_frequencies.tolist())

                    all_feature_dict['image'].append(feature_dict['image'].detach().cpu())
                    all_feature_dict['text'].append(feature_dict['text'].detach().cpu())
                    mb_time_metrics = time.perf_counter() - metrics_start
                    time_metrics_cpu_total += mb_time_metrics

                    # reset mini-batch
                    idx_collector, x_collector, y_collector, coords_collector, culster_collector = [], [], [], [], []
                    torch.cuda.set_device(self.cfg['cuda_id'])
                    
                    # --- 4. 记录清空 CUDA 缓存的耗时 ---
                    torch.cuda.synchronize()
                    empty_cache_start = time.perf_counter()
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    mb_time_empty = time.perf_counter() - empty_cache_start
                    time_empty_cache_total += mb_time_empty

                    # === 打印当前 Mini-Batch 的诊断日志 ===
                    mb_total_time = mb_time_data_load + mb_time_to_gpu + mb_time_update + mb_time_metrics + mb_time_empty
                    

                    # 清零当前 Mini-Batch 的累加器
                    mb_time_data_load = 0.0
                    mb_time_to_gpu = 0.0

                # 重置 DataLoader 开始计时器 (必须放在 for 循环最后，这样才能准确测出下一次读取数据的耗时)
                data_load_start = time.perf_counter()

            # [Epoch 结束，整合张量]
            all_pred = torch.cat(all_pred, dim=0)  # [num_slide, num_cls]
            all_gt = torch.cat(all_gt, dim=0).squeeze(1)  # [num_slide, ]
            all_feature_dict['image'] = torch.cat(all_feature_dict['image'], dim=0) # [num_slide, C]
            all_feature_dict['text'] = torch.cat(all_feature_dict['text'], dim=0) # [num_slide, num_cls, C]

            train_cltor = dict()
            train_cltor['pred'] = {'y': all_gt, 'y_hat': all_pred, 'all_key_frequencies': all_key_frequencies, 'all_feature_dict': all_feature_dict}

            # === 打印 Epoch 级总诊断日志 ===
            torch.cuda.synchronize()
            total_time = time.perf_counter() - epoch_start_time
            print(f"\n[{'Epoch Time Diagnostics (TOTAL)':^36}]")
            print(f"Total Epoch Time:      {total_time:.4f} s")
            print(f"1. DataLoader Wait:    {time_data_load_total:.4f} s ({time_data_load_total/total_time*100:.1f}%)")
            print(f"2. Data to GPU:        {time_to_gpu_total:.4f} s ({time_to_gpu_total/total_time*100:.1f}%)")
            print(f"3. Network Update:     {time_update_net_total:.4f} s ({time_update_net_total/total_time*100:.1f}%)")
            print(f"4. CPU Metrics & Copy: {time_metrics_cpu_total:.4f} s ({time_metrics_cpu_total/total_time*100:.1f}%)")
            print(f"5. CUDA Empty Cache:   {time_empty_cache_total:.4f} s ({time_empty_cache_total/total_time*100:.1f}%)")
            print("=" * 38)

            return train_cltor
   
    def get_orthogonal_loss(self,):
        # 1. 收集并拼接所有的 prompt
        # self.prompt 是一个 ParameterList，里面每个 tensor 形状为 (1, prompt_length, embedding_dim)
        # 拼接后形状为 (pool_size, prompt_length, embedding_dim)
        stacked_prompts = torch.cat([p for p in self.prompt], dim=0)
        
        # 2. 展平每个 prompt 得到形状 (pool_size, prompt_length * embedding_dim)
        pool_size = stacked_prompts.shape[0]
        flattened_prompts = stacked_prompts.view(pool_size, -1)
        
        # 3. 对每个 prompt 向量进行 L2 归一化 (计算余弦相似度需要)
        normalized_prompts = F.normalize(flattened_prompts, p=2, dim=1)
        
        # 4. 计算格拉姆矩阵 (Gram Matrix)，即两两之间的余弦相似度，形状为 (pool_size, pool_size)
        sim_matrix = torch.matmul(normalized_prompts, normalized_prompts.T)
        
        # 5. 构建目标单位矩阵 (对角线为1，非对角线为0)
        identity = torch.eye(pool_size, device=sim_matrix.device, dtype=sim_matrix.dtype)
        
        # 6. 计算正交惩罚 (去掉对角线自身的相似度，只惩罚不同 prompt 之间的相似度)
        # 使用 Frobenius 范数
        ortho_loss = torch.norm(sim_matrix - identity, p='fro')
        
        return ortho_loss
    def _update_network(self, i_batch, xs, ys, idx_num, coords, custer):
        """
        Update network using one mini-batch data
        """
        
        # 1. Forward pass
        bag_preds, loss_dict, key_indices, feature_dict = self.model(xs, coords=coords, custer=custer) # [MB, num_cls]
  
        # 2. Get true labels
        bag_label = torch.cat(ys, dim=0).squeeze(-1)  # [MB, ]

        # ==========================================
        # 🟢 [新增] 结算记忆库：比对预测结果，决定哪些特征可以入库
        # ==========================================
        # 获取模型的预测类别 (假设是分类任务，取概率最大的索引)
        pred_labels = torch.argmax(bag_preds, dim=1)
        
        # 生成一个布尔掩码，指示哪些样本预测正确了 [True, False, True...]
        is_correct_mask = (pred_labels == bag_label).cpu().tolist()
        print(f"\n[DEBUG Manager] 准备结算 Batch {i_batch}:")
        print(f"  -> 真实标签 (True): {bag_label.cpu().tolist()}")
        print(f"  -> 预测标签 (Pred): {pred_labels.cpu().tolist()}")
        print(f"  -> 入库通行证 (Mask): {is_correct_mask}")
        
        # 通知模型执行结算逻辑 (将暂存区中，对应 is_correct 为 True 的特征正式写入记忆库)
        if hasattr(self.model, 'commit_to_memory_bank'):
            self.model.commit_to_memory_bank(is_correct_mask)
        # ==========================================

        # zero gradients buffer
        self.optimizer.zero_grad()

        # classification loss
        clf_loss = self.loss_function(bag_preds, bag_label)
        
        # total loss
        total_loss = clf_loss  + self.cfg['beta'] * loss_dict['class_sim_loss'] 
        
        print("[training one epoch] {}-th batch: total loss = {:.6f}, classification loss = {:.6f}, class similarity loss = {:.6f}".format(
                i_batch, total_loss.item(), clf_loss.item()
                ,loss_dict['class_sim_loss'].item()))
        
        wandb_dict = {'train/total loss': total_loss.item(), 'train/classification loss': clf_loss.item(),
                      'train/class similarity loss': loss_dict['class_sim_loss'].item()} # Added missing metric to wandb
        wandb.log(wandb_dict)

        # backward gradients and update networks
        total_loss.backward()
        if self.cfg['max_norm'] != 'None':
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg['max_norm'])
            
        if self.cfg['opt_name'] == 'adam':
            for param in self.model.parameters():
                if param.grad is not None:
                    if torch.all(param.grad == 0):
                        param.grad = None # Only the matched key and prompt are updated.
        else:
            raise NotImplementedError('Invalid optimizer')
            
        self.optimizer.step()

        return bag_preds, key_indices, feature_dict