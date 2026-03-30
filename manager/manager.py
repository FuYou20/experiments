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

from utils import get_device, BinClf_Evaluator, MultiClf_Evaluator, get_loss_function, get_init_key_frequency, mkdir_if_missing, get_current_ensemble_classes, rename_keys, check_feature_distribution, plot_key_matching_heatmap, get_current_eval_dataloader
from models.conch import create_model_from_pretrained
from models import freeze_weight, set_tunable_v, QPMIL_VL, EarlyStopping
from dataset import get_data_loaders, get_sids

import math
import torch.nn.functional as F

class MRBlock(nn.Module):
    """
    Manifold Residual Block (MR Block)
    用于替换 MIL 模型内部的 nn.Linear 层，缓解过拟合，保护特征的流形几何结构。
    """
    def __init__(self, in_features, out_features, r=64, bias=True):
        """
        参数:
            in_features: 输入特征维度 (对应论文中的 d_0)
            out_features: 输出特征维度 (对应论文中的 d_1)
            r: 低秩路径的秩 (论文附录 G.2 建议默认为 64)
            bias: 是否包含偏置 (为了完美兼容标准的 nn.Linear)
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.r = r
        
        # ==========================================
        # 路径 A: 几何锚点 (Geometric Anchor) - 对应矩阵 B
        # ==========================================
        self.anchor = nn.Linear(in_features, out_features, bias=False)
        # 论文消融实验 (Table 5/11) 表明，Kaiming Uniform 配合 sqrt(5) 效果最稳健
        nn.init.kaiming_uniform_(self.anchor.weight, a=math.sqrt(5))
        # 核心操作：冻结该路径，不参与梯度更新！
        self.anchor.weight.requires_grad = False 
        
        # ==========================================
        # 路径 B: 低秩残差路径 (Low-rank Residual Path, LRP)
        # ==========================================
        # 1. 降维投影 (对应矩阵 W2)
        self.w2 = nn.Linear(in_features, r, bias=False)
        nn.init.kaiming_uniform_(self.w2.weight, a=math.sqrt(5))
        
        # 2. 激活函数
        self.act = nn.GELU()
        
        # 3. 升维投影 (对应矩阵 W1)
        self.w1 = nn.Linear(r, out_features, bias=False)
        # 核心操作：初始化为 0。确保训练的第 0 步，LRP 路径输出为 0，模型等同于随机投影
        nn.init.zeros_(self.w1.weight)
        
        # 可选的偏置项 (为了完美替换普通 Linear)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)

    def forward(self, x):
        # 1. 计算固定几何映射 (保持原始特征流形结构)
        path_a = self.anchor(x)
        
        # 2. 计算任务特定的低秩残差适应
        path_b = self.w1(self.act(self.w2(x)))
        
        # 3. 合并两条路径
        out = path_a + path_b
        
        # 4. 加上偏置（如果有）
        if self.bias is not None:
            out = out + self.bias
            
        return out

class MR_MultiheadAttention(nn.Module):
    def __init__(self, embed_dim=512, num_heads=4, dropout=0.15, r=64):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == self.embed_dim, "embed_dim 必须能被 num_heads 整除"

        # 使用 MRBlock 替代原生的 nn.Linear
        self.q_proj = MRBlock(embed_dim, embed_dim, r=r)
        self.k_proj = MRBlock(embed_dim, embed_dim, r=r)
        self.v_proj = MRBlock(embed_dim, embed_dim, r=r)
        self.out_proj = MRBlock(embed_dim, embed_dim, r=r)
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value):
        # 默认 batch_first=True, shape: [B, L, D]
        B, L_q, _ = query.size()
        _, L_k, _ = key.size()

        # 1. 线性映射并分头
        q = self.q_proj(query).view(B, L_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(B, L_k, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(B, L_k, self.num_heads, self.head_dim).transpose(1, 2)

        # 2. 计算注意力分数
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 3. 聚合 Value
        attn_output = torch.matmul(attn_weights, v)
        
        # 4. 拼接多头并经过最终的 MRBlock 输出映射
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, L_q, self.embed_dim)
        out = self.out_proj(attn_output)

        # 返回输出和平均注意力权重（保持与 PyTorch 原生 API 一致）
        return out, attn_weights.mean(dim=1)
class MR_TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model=512, nhead=4, dim_feedforward=512, dropout=0.15, r=64):
        super().__init__()
        # 使用基于 MR 的 Attention
        self.self_attn = MR_MultiheadAttention(embed_dim=d_model, num_heads=nhead, dropout=dropout, r=r)

        # 替换 FFN 中的两个线性层
        self.linear1 = MRBlock(d_model, dim_feedforward, r=r)
        self.linear2 = MRBlock(dim_feedforward, d_model, r=r)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = nn.GELU()

    # 👉 修复点：添加了 src_mask, src_key_padding_mask 和 **kwargs 兼容 PyTorch 底层调用
    def forward(self, src, src_mask=None, src_key_padding_mask=None, **kwargs):
        # 1. Self-Attention 模块
        # 因为在你的 MIL 场景下（对聚类后的特征做 Attention）没有 padding，所以直接传入 src 即可
        src2, _ = self.self_attn(src, src, src)
        src = src + self.dropout1(src2)
        src = self.norm1(src)

        # 2. FFN 模块
        src2 = self.linear2(self.dropout2(self.activation(self.linear1(src))))
        src = src + self.dropout3(src2)
        src = self.norm2(src)
        
        return src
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
        self.context_encoder = nn.TransformerEncoder(
            MR_TransformerEncoderLayer(
                d_model=512, 
                nhead=4, 
                dim_feedforward=512, 
                dropout=0.15,
                r=r_val
            ),
            num_layers=1
        ).to(self.device)
        # 1. 定义标准的 Multihead Cross-Attention 模块
        self.cross_attention = MR_MultiheadAttention(
            embed_dim=512, 
            num_heads=4, 
            dropout=0.15, 
            r=r_val
        ).to(self.device)
        self.momentum = 0.9
        # 加载特征 (建议加上 .to(self.dtype) 保持数据精度一致)
        loaded_features = torch.load('/data1/chengyinguo/experiments/250923_QPMIL-VL/250923_QPMIL-VL/QPMIL-VL/models/v_center_features_2.pt').to(self.device).to(self.dtype)
        
       
       

        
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
                
                # [新增] 将你的原型特征加入优化器，使其可以在训练中微调！
                {'params':self.learnable_prototypes},
                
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
            self.model = QPMIL_VL(self.cfg, self.base_model, self.device, self.key,self.prompt, self.tunable_v,self.learnable_prototypes,self.current_ensemble_classes, self.train_key_frequency,self.context_encoder,self.cross_attention)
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
            if self.cfg['load_best_ckpt']:
                print('[infor] loading best checkpoint...')
                best_ckpt_path = osp.join(self.current_save_result_dir, 'model_ckpts', 'best.pth')
                checkpoint = torch.load(best_ckpt_path, map_location=self.device)

                if self.cfg['opt_name'] == 'adam':
                    for key, value in checkpoint.items():
                        if 'key' in key or 'prompt' in key or 'tunable_v' in key:
                            self.model.state_dict()[key].copy_(value)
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
                    monitor_metric = (val_loss + (1 - val_acc)) / 2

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
            return_dict.update({key: val for key, val in self.model.state_dict().items() if 'key' in key or 'prompt' in key or 'tunable_v' in key})
        else:
            raise NotImplementedError('Invalid optimizer')

        return return_dict

    @torch.no_grad()
    def eval_model(self, model, loader, ckpt_path=None):
        if ckpt_path is not None:
            pass
        model.eval()

        idx_collector, x_collector, y_collector,coords_collector= [], [], [], []
        all_idx, all_pred, all_gt, all_key_frequencies = [], [], [], torch.zeros(self.cfg['pool_size'], dtype=torch.int)
        i_batch = 0
        eval_every_batch = self.cfg['eval_every_batch']

        for data_idx, data_x, data_y,coords in loader: # [B, 1], [B, N, C], [B, 1]: B = 1
            i_batch += 1

            data_x = data_x.to(self.device)

            x_collector.append(data_x)
            y_collector.append(data_y)
            idx_collector.append(data_idx)
            coords_collector.append(coords)

            # in a mini_batch
            if i_batch % eval_every_batch == 0:
                # evaluate network
                cur_pred, key_indices = model(x_collector, eval=True,coords=coords_collector) # [MB, num_cls]
                all_pred.append(cur_pred.detach().cpu())
                all_gt.append(torch.cat(y_collector, dim=0))
                all_idx.append(torch.cat(idx_collector, dim=0))

                key_indices = key_indices.detach().cpu()
                key_frequencies = torch.zeros(self.cfg['pool_size'], dtype=torch.int)
                for index in key_indices.flatten():
                    key_frequencies[index] += 1
                all_key_frequencies += key_frequencies

                # reset mini-batch
                idx_collector, x_collector, y_collector,coords_collector = [], [], [], []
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
        self.model.eval()

        idx_collector, x_collector, y_collector,coords_collector = [], [], [], []
        all_pred, all_gt, all_key_frequencies, all_feature_dict = [], [], torch.zeros(self.cfg['pool_size'], dtype=torch.int), {'image': [], 'text': []}
        i_batch = 0
        train_loader = self.data_loader[self.current_dataset]['train']
        bp_every_batch = self.cfg['bp_every_batch']

        for data_idx, data_x, data_y,coords in train_loader: # [B, 1], [B, N, C], [B, 1]: B = 1
            i_batch += 1

            data_y += self.cfg['dataset_label_shift'][self.cfg['task_num'] - 1] # label shift
            data_x = data_x.to(self.device)
            data_y = data_y.to(self.device)

            x_collector.append(data_x)
            y_collector.append(data_y)
            idx_collector.append(data_idx)
            coords_collector.append(coords)

            # in a mini-batch
            if i_batch % bp_every_batch == 0:
                # update network
                cur_pred, key_indices, feature_dict = self._update_network(i_batch, x_collector, y_collector, idx_collector,coords_collector) # [MB, num_cls]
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

                # reset mini-batch
                idx_collector, x_collector, y_collector,coords_collector = [], [], [], []
                torch.cuda.set_device(self.cfg['cuda_id'])
                torch.cuda.empty_cache()

        all_pred = torch.cat(all_pred, dim=0)  # [num_slide, num_cls]
        all_gt = torch.cat(all_gt, dim=0).squeeze(1)  # [num_slide, ]
        all_feature_dict['image'] = torch.cat(all_feature_dict['image'], dim=0) # [num_slide, C]
        all_feature_dict['text'] = torch.cat(all_feature_dict['text'], dim=0) # [num_slide, num_cls, C]

        train_cltor = dict()
        train_cltor['pred'] = {'y': all_gt, 'y_hat': all_pred, 'all_key_frequencies': all_key_frequencies, 'all_feature_dict': all_feature_dict}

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
    def _update_network(self, i_batch, xs, ys, idx_num,coords):
        """
        Update network using one mini-batch data
        """
        
        bag_preds, loss_dict, key_indices, feature_dict = self.model(xs,momentum=self.momentum,coords=coords) # [MB, num_cls]
  
        # zero gradients buffer
        self.optimizer.zero_grad()

        # classification loss
        bag_label = torch.cat(ys, dim=0).squeeze(-1)  # [MB, ]
        clf_loss = self.loss_function(bag_preds, bag_label)
        # total loss
        total_loss = clf_loss + self.cfg['lambda'] * loss_dict['orthogonal_loss'] + self.cfg['beta'] * loss_dict['class_sim_loss'] + self.cfg['gamma'] * loss_dict['prototype_separation_loss']
        if clf_loss>0.5: #损失过大学的不好，扩展
            self.momentum = 0.9
        else:
            self.momentum = 0.999 #损失还可以学的不好，保持
        if clf_loss < 0.1:
            self.momentum = 0.999999999999
        print("[training one epoch] {}-th batch: total loss = {:.6f}, classification loss = {:.6f}, orthogonal_loss = {:.6f}, class similarity loss = {:.6f}, prototype_separation_loss = {:.6f}".format(
                i_batch, total_loss.item(), clf_loss.item(), loss_dict['orthogonal_loss'].item()
                ,loss_dict['class_sim_loss'].item(),loss_dict['prototype_separation_loss'].item()))
        wandb_dict = {'train/total loss': total_loss.item(), 'train/classification loss': clf_loss.item(),
                      'train/loss_ortho':loss_dict['orthogonal_loss'].item(),
                      'train/class similarity loss': loss_dict['class_sim_loss'].item()}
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