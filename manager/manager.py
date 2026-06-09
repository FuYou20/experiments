import os.path as osp
import random
import sys
import time
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import wandb
from torch.optim import Adam, lr_scheduler

from dataset import get_data_loaders, get_sids
from models import QPMIL_VL, freeze_weight
from models.conch import create_model_from_pretrained
from utils import (
    BinClf_Evaluator,
    MultiClf_Evaluator,
    get_current_ensemble_classes,
    get_device,
    get_loss_function,
    mkdir_if_missing,
    rename_keys,
)


class TeeStream:
    """Write text to both the console stream and a log file."""

    def __init__(self, console_stream, file_stream):
        self.console_stream = console_stream
        self.file_stream = file_stream

    def write(self, text):
        self.console_stream.write(text)
        self.file_stream.write(text)

    def flush(self):
        self.console_stream.flush()
        self.file_stream.flush()

    def isatty(self):
        return self.console_stream.isatty()


class EarlyStopper:
    """Track a scalar validation metric and stop after patience epochs without improvement."""

    def __init__(self, patience=8, warmup=0, min_delta=1e-4, verbose=True):
        self.patience = int(patience)
        self.warmup = int(warmup)
        self.min_delta = float(min_delta)
        self.verbose = bool(verbose)
        self.best_metric = None
        self.best_epoch = None
        self.bad_epochs = 0
        self.should_stop = False

    def step(self, epoch, metric):
        metric = float(metric)
        if epoch <= self.warmup:
            if self.verbose:
                print(f"[early stop] warmup epoch {epoch}/{self.warmup}, metric={metric:.6f}")
            return False

        improved = self.best_metric is None or metric < self.best_metric - self.min_delta
        if improved:
            self.best_metric = metric
            self.best_epoch = epoch
            self.bad_epochs = 0
            if self.verbose:
                print(f"[early stop] improved: metric={metric:.6f}, best_epoch={epoch}")
        else:
            self.bad_epochs += 1
            if self.verbose:
                print(
                    f"[early stop] no improvement: metric={metric:.6f}, "
                    f"best={self.best_metric:.6f}, bad_epochs={self.bad_epochs}/{self.patience}"
                )

        self.should_stop = self.bad_epochs >= self.patience
        return self.should_stop


class Manager(object):
    """Train and evaluate a single-task ROI graph MIL model."""

    def __init__(self, cfg):
        self.cfg = cfg
        if "save_result_dir" not in self.cfg:
            self.cfg["save_result_dir"] = self.cfg.get("result_dir", "results")
        self.device = get_device(cfg["cuda_id"])
        self.base_model = self._build_base_model()
        self.dtype = self.base_model.dtype

        self.data_loader = None
        self.sids = None

        self.loss_function = get_loss_function(cfg["loss_function"])
        self.b_evaluator = BinClf_Evaluator()
        self.m_evaluator = MultiClf_Evaluator()
        self.run_timestamp = self._resolve_run_timestamp()
        self.run_result_dir = osp.join(self.cfg["save_result_dir"], f"run_{self.run_timestamp}")

        self.current_dataset = None
        self.current_seed = None
        self.current_save_result_dir = None
        self.current_ensemble_classes = None
        self.model = None
        self.optimizer = None
        self.lr_scheduler = None
        self.early_stop = None
        self.writer = None
        self.high_loss_log_path = None
        self.epoch_metric_log_path = None
        self.batch_metric_log_path = None
        self.batch_curve_dir = None
        self.roi_plot_dir = None
        self.roi_debug_log_path = None
        self.roi_plot_count = 0
        self.seed_log_path = None
        self.seed_log_file = None
        self.stdout_original = sys.stdout
        self.stderr_original = sys.stderr
        self.high_loss_print_count = 0
        self.global_batch_step = 0
        self.epoch_batch_curves = {}
        self.seed_test_results = []

    def _resolve_run_timestamp(self):
        for key in ["run_timestamp", "current_time", "time", "timestamp"]:
            value = self.cfg.get(key, None)
            if value not in [None, ""]:
                return str(value).replace(" ", "_").replace(":", "-")
        return time.strftime("%Y%m%d_%H%M%S")

    def _build_base_model(self):
        if self.cfg["base_model_arch"] != "CONCH":
            raise NotImplementedError("Only CONCH is currently supported.")
        base_model, _ = create_model_from_pretrained(
            "conch_ViT-B-16",
            checkpoint_path=self.cfg["conch_ckpt_path"],
            device=self.device,
        )
        base_model.eval()
        base_model.dtype = base_model.logit_scale.dtype
        freeze_weight(base_model, self.cfg["base_model_arch"])
        return base_model

    def _cfg_list_value(self, key, default, index=0):
        value = self.cfg.get(key, default)
        if isinstance(value, (list, tuple)):
            return value[min(index, len(value) - 1)]
        return value

    def _build_model(self):
        self.model = QPMIL_VL(
            cfg=self.cfg,
            base_model=self.base_model,
            device=self.device,
            current_ensemble_classes=self.current_ensemble_classes,
        ).to(self.device)
        return self.model

    def _build_optimizer(self):
        if self.cfg["opt_name"] != "adam":
            raise NotImplementedError("Only Adam is currently supported.")
        opt_cfg = SimpleNamespace(
            lr=self.cfg["adam_lr"],
            weight_decay=self.cfg["adam_weight_decay"],
            eps=self.cfg["adam_eps"],
        )
        self.optimizer = Adam(
            self.model.parameters(),
            lr=opt_cfg.lr,
            weight_decay=opt_cfg.weight_decay,
            eps=opt_cfg.eps,
        )
        print("[setup] optimizer:", opt_cfg)

    def _build_lr_scheduler(self):
        if self.cfg["lrs_name"] != "ReduceLROnPlateau":
            raise NotImplementedError("Only ReduceLROnPlateau is currently supported.")
        self.lr_scheduler = lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode=self.cfg["lrs_mode"],
            factor=self.cfg["lrs_factor"],
            patience=self._cfg_list_value("lrs_patience", 3),
            threshold=self.cfg["lrs_threshold"],
            threshold_mode=self.cfg["lrs_threshold_mode"],
            verbose=self.cfg["lrs_verbose"],
        )

    def _build_early_stopping(self):
        self.early_stop = EarlyStopper(
            warmup=self.cfg.get("es_warmup", 0),
            patience=self._cfg_list_value("es_patience", 8),
            verbose=self.cfg.get("es_verbose", True),
            min_delta=self.cfg.get("es_threshold", 1e-4),
        )

    def _setup_run(self, dataset_name, seed):
        self.current_seed = int(seed)
        self.cfg["data_split_seed"] = self.current_seed
        self._set_random_seed(self.current_seed)
        self.data_loader = get_data_loaders(self.cfg)
        self.sids = get_sids(self.data_loader)

        self.current_dataset = dataset_name
        self.current_save_result_dir = osp.join(self.run_result_dir, dataset_name, f"seed_{self.current_seed}")
        mkdir_if_missing(self.current_save_result_dir)
        mkdir_if_missing(osp.join(self.current_save_result_dir, "model_ckpts"))
        self._start_seed_log()
        self.current_ensemble_classes = get_current_ensemble_classes(self.cfg, dataset_name)

        project_name, group_name, run_name = self._build_wandb_names(dataset_name)
        print(
            f"[wandb] project={project_name}, group={group_name}, run={run_name}, "
            f"mode={self.cfg.get('wandb_mode', 'online')}"
        )
        self.writer = wandb.init(
            project=project_name,
            group=group_name,
            name=run_name,
            job_type=f"seed_{self.current_seed}",
            tags=[dataset_name, f"seed_{self.current_seed}", self.run_timestamp],
            dir=self.current_save_result_dir,
            config=self.cfg,
            mode=self.cfg.get("wandb_mode", "online"),
            reinit=True,
        )
        wandb.define_metric("epoch")
        wandb.define_metric("train_epoch/*", step_metric="epoch")
        wandb.define_metric("val_epoch/*", step_metric="epoch")
        wandb.define_metric("test_epoch/*", step_metric="epoch")
        wandb.define_metric("train_batch/batch_global")
        wandb.define_metric("train_batch/*", step_metric="train_batch/batch_global")
        self._setup_high_loss_logger()
        self._setup_epoch_metric_logger()
        self._setup_batch_metric_logger()
        self._setup_batch_curve_logger()
        self._setup_roi_debug_logger()
        self.global_batch_step = 0
        self.epoch_batch_curves = {}
        self.roi_plot_count = 0

        self._build_model()
        self._build_optimizer()
        self._build_lr_scheduler()
        self._build_early_stopping()
        self._print_trainable_parameters()

    def _print_trainable_parameters(self):
        total = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"[setup] trainable parameters: {total:,} ({total / 1e6:.2f}M)")

    def _set_random_seed(self, seed):
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _start_seed_log(self):
        self._stop_seed_log()
        self.seed_log_path = osp.join(self.current_save_result_dir, "log.txt")
        self.seed_log_file = open(self.seed_log_path, "w", encoding="utf-8")
        sys.stdout = TeeStream(self.stdout_original, self.seed_log_file)
        sys.stderr = TeeStream(self.stderr_original, self.seed_log_file)
        print("=" * 100)
        print(f"[seed log] path={self.seed_log_path}")
        print(f"[seed log] dataset={self.current_dataset}, seed={self.current_seed}, timestamp={self.run_timestamp}")
        print("=" * 100)

    def _stop_seed_log(self):
        if self.seed_log_file is None:
            return
        try:
            print("=" * 100)
            print(f"[seed log] closed: {self.seed_log_path}")
            print("=" * 100)
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            sys.stdout = self.stdout_original
            sys.stderr = self.stderr_original
            self.seed_log_file.close()
            self.seed_log_file = None
            self.seed_log_path = None

    def incre_train(self):
        """Compatibility entry point. Runs seed experiments sequentially in one process."""
        mkdir_if_missing(self.run_result_dir)
        seeds = self._get_training_seeds()
        print(f"[run] timestamp={self.run_timestamp}, seeds={seeds}")
        for dataset_name in self.cfg["dataset_names"]:
            for seed in seeds:
                try:
                    self._setup_run(dataset_name, seed)
                    self._run_training()
                    if self.cfg.get("load_best_ckpt", True):
                        best_path = osp.join(self.current_save_result_dir, "model_ckpts", "best.pth")
                        if osp.exists(best_path):
                            self.model.load_state_dict(torch.load(best_path, map_location=self.device)["model"])

                    final_results = self._eval_final_splits(dataset_name, seed)
                    if "test" in final_results:
                        wandb.summary.update(rename_keys(final_results["test"], "test_summary", sep="/"))
                finally:
                    if self.writer is not None:
                        wandb.finish()
                        self.writer = None
                    self._stop_seed_log()

        self._write_seed_test_summary()

    def _get_training_seeds(self):
        if "data_split_seeds" in self.cfg and self.cfg["data_split_seeds"] is not None:
            return [int(seed) for seed in self.cfg["data_split_seeds"]]
        seed_start = int(self.cfg.get("seed_start", 1))
        num_seeds = int(self.cfg.get("num_seeds", 10))
        return list(range(seed_start, seed_start + num_seeds))

    def _eval_final_splits(self, dataset_name, seed):
        results = {}
        for split in ["val", "test"]:
            if split not in self.data_loader[dataset_name]:
                print(f"[final eval] split={split} not found, skipped.")
                continue

            cltor = self.eval_model(self.model, self.data_loader[dataset_name][split], split=split)
            split_results = self._eval_and_print(cltor, name=split, at_epoch="final")
            results[split] = split_results

            if split == "test":
                self._record_seed_test_result(dataset_name, seed, split_results)

        return results

    def _get_batch_sample_names(self, idx_collector, dataset_split="train"):
        try:
            idx_tensor = torch.cat(idx_collector, dim=0).detach().cpu().view(-1)
            idx_list = [int(x.item()) for x in idx_tensor]
            dataset = self.data_loader[self.current_dataset][dataset_split].dataset
            if hasattr(dataset, "sids"):
                return [dataset.sids[i] for i in idx_list]
        except Exception:
            pass
        return None

    def _select_val_roi_plot_targets(self, loader):
        sample_count = int(
            self.cfg.get(
                "roi_seed_plot_samples_per_epoch",
                self.cfg.get("roi_seed_plot_max_samples_per_seed", 10),
            )
        )
        if sample_count <= 0:
            return set(), set()

        current_epoch = int(self.cfg.get("current_epoch", 0))
        rng = random.Random((int(self.current_seed) + 1) * 1000003 + current_epoch)
        dataset = getattr(loader, "dataset", None)
        if dataset is not None and hasattr(dataset, "sids"):
            sample_names = [str(name) for name in dataset.sids]
            if sample_names:
                return set(rng.sample(sample_names, k=min(sample_count, len(sample_names)))), set()

        try:
            batch_count = len(loader)
        except TypeError:
            batch_count = 0
        if batch_count <= 0:
            return set(), set()
        return set(), set(rng.sample(range(1, batch_count + 1), k=min(sample_count, batch_count)))

    def _build_wandb_names(self, dataset_name):
        base_project = self.cfg.get("wandb_project", "ROI-Graph-MIL")
        record_prefix = self.cfg.get("wandb_record_prefix", "train")
        group_name = self.cfg.get("wandb_group", f"{record_prefix}_{self.run_timestamp}")
        run_prefix = self.cfg.get("wandb_run_name", dataset_name)
        run_name = f"{run_prefix}_{dataset_name}_seed{self.current_seed}"
        return base_project, group_name, run_name

    def _setup_high_loss_logger(self):
        self.high_loss_print_count = 0
        self.high_loss_log_path = osp.join(self.current_save_result_dir, "high_loss_samples.tsv")
        if not self.cfg.get("enable_high_loss_logging", True):
            return

        header = "\t".join(
            [
                "epoch",
                "seed",
                "batch",
                "sample_name",
                "label",
                "pred",
                "pred_confidence",
                "classification_loss",
                "total_loss",
            ]
        )
        with open(self.high_loss_log_path, "w", encoding="utf-8") as f:
            f.write(header + "\n")

    def _setup_epoch_metric_logger(self):
        self.epoch_metric_log_path = osp.join(self.current_save_result_dir, "epoch_metrics.tsv")
        header = "\t".join(["run_timestamp", "dataset", "seed", "epoch", "split", "metric", "value"])
        with open(self.epoch_metric_log_path, "w", encoding="utf-8") as f:
            f.write(header + "\n")

    def _setup_batch_metric_logger(self):
        self.batch_metric_log_path = osp.join(self.current_save_result_dir, "batch_metrics.tsv")
        header = "\t".join(
            [
                "run_timestamp",
                "dataset",
                "seed",
                "epoch",
                "batch_in_epoch",
                "batch_global",
                "total_loss",
                "classification_loss",
                "prototype_separation_loss",
                "class_separation_loss",
                "roi_size_loss",
                "roi_overlap_loss",
            ]
        )
        with open(self.batch_metric_log_path, "w", encoding="utf-8") as f:
            f.write(header + "\n")

    def _setup_batch_curve_logger(self):
        self.batch_curve_dir = osp.join(self.current_save_result_dir, "batch_curve_plots")
        mkdir_if_missing(self.batch_curve_dir)

    def _setup_roi_debug_logger(self):
        self.roi_plot_dir = osp.join(self.current_save_result_dir, "roi_seed_plots")
        mkdir_if_missing(self.roi_plot_dir)
        self.roi_debug_log_path = osp.join(self.current_save_result_dir, "roi_debug.tsv")
        header = "\t".join(
            [
                "run_timestamp",
                "dataset",
                "seed",
                "epoch",
                "batch",
                "sample_name",
                "num_regions",
                "total_patches",
                "seed_indices",
                "seed_region_patch_counts",
                "seed_scores",
                "roi_patch_counts",
                "roi_patch_ratios",
                "roi_to_seed_patch_ratios",
                "roi_extra_patch_counts",
                "roi_selected_region_counts",
                "roi_mean_mask_weights",
                "union_patch_count",
                "union_patch_ratio",
                "plot_path",
            ]
        )
        with open(self.roi_debug_log_path, "w", encoding="utf-8") as f:
            f.write(header + "\n")

    def _unwrap_batched_value(self, value):
        if isinstance(value, (list, tuple)) and len(value) == 1:
            value = value[0]
        if isinstance(value, torch.Tensor) and value.dim() > 0 and value.size(0) == 1:
            value = value.squeeze(0)
        return value

    def _unwrap_cluster_item(self, cluster_item):
        if isinstance(cluster_item, (list, tuple)) and len(cluster_item) == 1:
            return cluster_item[0]
        return cluster_item

    def _to_cpu_tensor(self, value, dtype=None):
        value = self._unwrap_batched_value(value)
        tensor = torch.as_tensor(value)
        if dtype is not None:
            tensor = tensor.to(dtype=dtype)
        return tensor.detach().cpu()

    def _log_epoch_metrics(self, split, epoch, results):
        if self.epoch_metric_log_path is None:
            return

        rows = []
        for metric, value in results.items():
            rows.append(
                "\t".join(
                    [
                        str(self.run_timestamp),
                        str(self.current_dataset),
                        str(self.current_seed),
                        str(epoch),
                        str(split),
                        str(metric),
                        f"{float(value):.8f}",
                    ]
                )
            )

        with open(self.epoch_metric_log_path, "a", encoding="utf-8") as f:
            f.write("\n".join(rows) + "\n")

    def _log_batch_metrics(self, i_batch, clf_loss, total_loss, loss_dict):
        if self.batch_metric_log_path is None:
            return

        current_epoch = int(self.cfg.get("current_epoch", 0))
        row = "\t".join(
            [
                str(self.run_timestamp),
                str(self.current_dataset),
                str(self.current_seed),
                str(current_epoch),
                str(i_batch),
                str(self.global_batch_step),
                f"{float(total_loss.detach().item()):.8f}",
                f"{float(clf_loss.detach().item()):.8f}",
                f"{float(loss_dict['prototype_separation_loss'].detach().item()):.8f}",
                f"{float(loss_dict['class_separation_loss'].detach().item()):.8f}",
                f"{float(loss_dict['roi_size_loss'].detach().item()):.8f}",
                f"{float(loss_dict['roi_overlap_loss'].detach().item()):.8f}",
            ]
        )
        with open(self.batch_metric_log_path, "a", encoding="utf-8") as f:
            f.write(row + "\n")

    def _cache_batch_curve_point(self, i_batch, clf_loss, total_loss):
        current_epoch = int(self.cfg.get("current_epoch", 0))
        if current_epoch not in self.epoch_batch_curves:
            self.epoch_batch_curves[current_epoch] = {
                "batch": [],
                "classification_loss": [],
                "total_loss": [],
            }

        self.epoch_batch_curves[current_epoch]["batch"].append(int(i_batch))
        self.epoch_batch_curves[current_epoch]["classification_loss"].append(float(clf_loss.detach().item()))
        self.epoch_batch_curves[current_epoch]["total_loss"].append(float(total_loss.detach().item()))

    def _log_batch_curve_figure(self, current_epoch):
        if not self.cfg.get("enable_batch_curve_plot", True):
            return
        if self.batch_curve_dir is None or len(self.epoch_batch_curves) == 0:
            return

        max_epochs = int(self.cfg.get("batch_curve_max_epochs", 12))
        epochs = sorted(self.epoch_batch_curves.keys())
        if max_epochs > 0:
            epochs = epochs[-max_epochs:]

        for metric_name in ["classification_loss", "total_loss"]:
            fig, ax = plt.subplots(figsize=(10, 6))
            for epoch in epochs:
                curve = self.epoch_batch_curves[epoch]
                if len(curve["batch"]) == 0:
                    continue
                ax.plot(
                    curve["batch"],
                    curve[metric_name],
                    linewidth=1.2,
                    alpha=0.9,
                    label=f"epoch {epoch}",
                )

            ax.set_title(f"{metric_name} by batch within each epoch")
            ax.set_xlabel("batch in epoch")
            ax.set_ylabel(metric_name)
            ax.grid(True, alpha=0.25)
            ax.legend(loc="best", fontsize=8)
            fig.tight_layout()

            save_path = osp.join(self.batch_curve_dir, f"{metric_name}_through_epoch_{current_epoch:03d}.png")
            fig.savefig(save_path, dpi=160, bbox_inches="tight")
            wandb.log(
                {
                    f"train_batch_curve/{metric_name}": wandb.Image(save_path),
                    "epoch": int(current_epoch),
                }
            )
            plt.close(fig)

    def _format_float_list(self, values):
        return ",".join(f"{float(v):.6f}" for v in values)

    def _format_int_list(self, values):
        return ",".join(str(int(v)) for v in values)

    def _record_and_plot_roi_debug(
        self,
        i_batch,
        sample_names,
        coords,
        clusters,
        feature_dict,
        split="train",
        plot_sample_names=None,
        plot_batch_indices=None,
    ):
        if not self.cfg.get("enable_roi_debug_logging", True):
            return
        roi_debug_list = feature_dict.get("roi_debug", []) if isinstance(feature_dict, dict) else []
        if not roi_debug_list:
            return

        current_epoch = int(self.cfg.get("current_epoch", 0))
        for local_idx, roi_debug in enumerate(roi_debug_list):
            sample_name = None
            if sample_names is not None and local_idx < len(sample_names):
                sample_name = str(sample_names[local_idx])
            if sample_name is None:
                sample_name = str(roi_debug.get("sample_name", f"sample_{local_idx}"))

            seed_indices = self._to_cpu_tensor(roi_debug["seed_indices"], dtype=torch.long).view(-1)
            region_sizes = self._to_cpu_tensor(roi_debug["region_sizes"], dtype=torch.long).view(-1)
            roi_patch_counts = self._to_cpu_tensor(roi_debug["roi_patch_counts"], dtype=torch.float32).view(-1)
            roi_patch_ratios = self._to_cpu_tensor(roi_debug["roi_patch_ratios"], dtype=torch.float32).view(-1)
            seed_scores = self._to_cpu_tensor(roi_debug.get("seed_scores", []), dtype=torch.float32).view(-1)
            roi_to_seed_patch_ratios = self._to_cpu_tensor(
                roi_debug.get("roi_to_seed_patch_ratios", []), dtype=torch.float32
            ).view(-1)
            roi_extra_patch_counts = self._to_cpu_tensor(
                roi_debug.get("roi_extra_patch_counts", []), dtype=torch.float32
            ).view(-1)
            roi_selected_region_counts = self._to_cpu_tensor(
                roi_debug.get("roi_selected_region_counts", []), dtype=torch.float32
            ).view(-1)
            roi_mean_mask_weights = self._to_cpu_tensor(
                roi_debug.get("roi_mean_mask_weights", []), dtype=torch.float32
            ).view(-1)
            seed_region_sizes = region_sizes[seed_indices.clamp(min=0, max=max(region_sizes.numel() - 1, 0))]

            plot_path = ""
            if self.cfg.get("enable_roi_seed_plot", True) and split == "val":
                should_plot = False
                if plot_sample_names is not None and sample_name in plot_sample_names:
                    should_plot = True
                elif plot_batch_indices is not None and i_batch in plot_batch_indices:
                    should_plot = True

                if should_plot:
                    coords_item = coords[local_idx] if isinstance(coords, (list, tuple)) and local_idx < len(coords) else coords
                    cluster_item = clusters[local_idx] if isinstance(clusters, (list, tuple)) and local_idx < len(clusters) else clusters
                    plot_path = self._plot_one_roi_debug(
                        sample_name=sample_name,
                        i_batch=i_batch,
                        coords_item=coords_item,
                        cluster_item=cluster_item,
                        roi_debug=roi_debug,
                        split=split,
                    )
                    if plot_path:
                        self.roi_plot_count += 1

            row = "\t".join(
                [
                    str(self.run_timestamp),
                    str(self.current_dataset),
                    str(self.current_seed),
                    str(current_epoch),
                    str(i_batch),
                    sample_name,
                    str(int(roi_debug.get("num_regions", region_sizes.numel()))),
                    str(int(roi_debug.get("total_patches", int(region_sizes.sum().item())))),
                    self._format_int_list(seed_indices.tolist()),
                    self._format_int_list(seed_region_sizes.tolist()),
                    self._format_float_list(seed_scores.tolist()),
                    self._format_float_list(roi_patch_counts.tolist()),
                    self._format_float_list(roi_patch_ratios.tolist()),
                    self._format_float_list(roi_to_seed_patch_ratios.tolist()),
                    self._format_float_list(roi_extra_patch_counts.tolist()),
                    self._format_float_list(roi_selected_region_counts.tolist()),
                    self._format_float_list(roi_mean_mask_weights.tolist()),
                    f"{float(roi_debug.get('union_patch_count', 0.0)):.6f}",
                    f"{float(roi_debug.get('union_patch_ratio', 0.0)):.6f}",
                    plot_path,
                ]
            )
            with open(self.roi_debug_log_path, "a", encoding="utf-8") as f:
                f.write(row + "\n")

    def _plot_one_roi_debug(self, sample_name, i_batch, coords_item, cluster_item, roi_debug, split="val"):
        try:
            coords_tensor = self._to_cpu_tensor(coords_item, dtype=torch.float32).view(-1, 2)
            cluster_item = self._unwrap_cluster_item(cluster_item)
            if not isinstance(cluster_item, dict):
                return ""

            patch_indices = self._to_cpu_tensor(cluster_item["patch_indices"], dtype=torch.long).view(-1)
            region_sizes = self._to_cpu_tensor(cluster_item["region_sizes"], dtype=torch.long).view(-1)
            seed_indices = self._to_cpu_tensor(roi_debug["seed_indices"], dtype=torch.long).view(-1)
            roi_masks = self._to_cpu_tensor(roi_debug.get("roi_masks", []), dtype=torch.float32)
            if roi_masks.dim() == 1:
                roi_masks = roi_masks.unsqueeze(0)
            roi_fusion_weights = self._to_cpu_tensor(
                roi_debug.get("roi_fusion_weights", []), dtype=torch.float32
            ).view(-1)

            if coords_tensor.numel() == 0 or patch_indices.numel() == 0 or region_sizes.numel() == 0:
                return ""
            if roi_masks.numel() == 0:
                return ""
            if int(patch_indices.max().item()) >= coords_tensor.size(0):
                return ""

            selected_roi_index = int(roi_debug.get("selected_roi_index", 0))
            if roi_fusion_weights.numel() > 0:
                selected_roi_index = int(torch.argmax(roi_fusion_weights).item())
            selected_roi_index = max(0, min(selected_roi_index, roi_masks.size(0) - 1))
            roi_mask = roi_masks[selected_roi_index].view(-1)
            if roi_mask.numel() != region_sizes.numel():
                return ""

            region_ptr = torch.cat(
                [
                    torch.zeros(1, dtype=torch.long),
                    torch.cumsum(region_sizes, dim=0),
                ]
            )

            seed_patch_indices = []
            selected_seed_indices = seed_indices[selected_roi_index : selected_roi_index + 1]
            for seed_idx in selected_seed_indices.tolist():
                seed_idx = int(seed_idx)
                if 0 <= seed_idx < region_sizes.numel():
                    start = int(region_ptr[seed_idx].item())
                    end = int(region_ptr[seed_idx + 1].item())
                    seed_patch_indices.append(patch_indices[start:end])
            if seed_patch_indices:
                seed_patch_indices = torch.cat(seed_patch_indices, dim=0)
                seed_coords = coords_tensor[seed_patch_indices]
            else:
                seed_coords = torch.empty((0, 2), dtype=torch.float32)

            roi_threshold = float(self.cfg.get("roi_plot_mask_threshold", 0.35))
            selected_regions = torch.nonzero(roi_mask >= roi_threshold, as_tuple=False).view(-1)
            if selected_regions.numel() == 0 and roi_mask.numel() > 0:
                k = min(int(self.cfg.get("roi_plot_min_regions", 5)), roi_mask.numel())
                _, selected_regions = torch.topk(roi_mask, k=k, largest=True, sorted=False)

            roi_patch_indices = []
            roi_patch_weights = []
            for region_idx in selected_regions.tolist():
                region_idx = int(region_idx)
                if 0 <= region_idx < region_sizes.numel():
                    start = int(region_ptr[region_idx].item())
                    end = int(region_ptr[region_idx + 1].item())
                    region_patch_indices = patch_indices[start:end]
                    roi_patch_indices.append(region_patch_indices)
                    roi_patch_weights.append(torch.full((region_patch_indices.numel(),), float(roi_mask[region_idx].item())))

            if roi_patch_indices:
                roi_patch_indices = torch.cat(roi_patch_indices, dim=0)
                roi_patch_weights = torch.cat(roi_patch_weights, dim=0)
                roi_coords = coords_tensor[roi_patch_indices]
            else:
                roi_coords = torch.empty((0, 2), dtype=torch.float32)
                roi_patch_weights = torch.empty((0,), dtype=torch.float32)

            fig, ax = plt.subplots(figsize=(8, 7))
            ax.scatter(coords_tensor[:, 0], coords_tensor[:, 1], s=2, c="#d9d9d9", alpha=0.25, linewidths=0)
            if roi_coords.numel() > 0:
                sc = ax.scatter(
                    roi_coords[:, 0],
                    roi_coords[:, 1],
                    s=7,
                    c=roi_patch_weights,
                    cmap="Reds",
                    alpha=0.85,
                    linewidths=0,
                )
                plt.colorbar(sc, ax=ax, fraction=0.035, pad=0.02, label="ROI region weight")
            if seed_coords.numel() > 0:
                ax.scatter(seed_coords[:, 0], seed_coords[:, 1], s=12, c="#1f77b4", alpha=0.95, linewidths=0, label="selected seed region")

            current_epoch = int(self.cfg.get("current_epoch", 0))
            roi_patch_ratios = self._to_cpu_tensor(roi_debug.get("roi_patch_ratios", []), dtype=torch.float32).view(-1)
            selected_roi_ratio = 0.0
            if selected_roi_index < roi_patch_ratios.numel():
                selected_roi_ratio = float(roi_patch_ratios[selected_roi_index].item())
            selected_roi_weight = 0.0
            if selected_roi_index < roi_fusion_weights.numel():
                selected_roi_weight = float(roi_fusion_weights[selected_roi_index].item())
            safe_name = str(sample_name).replace("/", "_").replace("\\", "_")
            title = (
                f"{safe_name}\nepoch={current_epoch}, {split}_batch={i_batch}, "
                f"roi={selected_roi_index}, weight={selected_roi_weight:.4f}, ratio={selected_roi_ratio:.4f}"
            )
            ax.set_title(title, fontsize=9)
            ax.set_aspect("equal", adjustable="box")
            ax.invert_yaxis()
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            if seed_coords.numel() > 0:
                ax.legend(loc="best", fontsize=8)
            fig.tight_layout()

            save_path = osp.join(
                self.roi_plot_dir,
                f"epoch_{current_epoch:03d}_{split}_batch_{i_batch:05d}_{safe_name}.png",
            )
            fig.savefig(save_path, dpi=180, bbox_inches="tight")
            plt.close(fig)
            return save_path
        except Exception as exc:
            print(f"[ROI Plot] failed for sample={sample_name}: {exc}")
            return ""

    def _record_seed_test_result(self, dataset_name, seed, results):
        for metric, value in results.items():
            self.seed_test_results.append(
                {
                    "run_timestamp": self.run_timestamp,
                    "dataset": dataset_name,
                    "seed": int(seed),
                    "metric": metric,
                    "value": float(value),
                }
            )

    def _write_seed_test_summary(self):
        if len(self.seed_test_results) == 0:
            return

        mkdir_if_missing(self.run_result_dir)
        raw_path = osp.join(self.run_result_dir, "seed_test_metrics.tsv")
        summary_path = osp.join(self.run_result_dir, "seed_test_summary.tsv")

        with open(raw_path, "w", encoding="utf-8") as f:
            f.write("run_timestamp\tdataset\tseed\tmetric\tvalue\n")
            for item in self.seed_test_results:
                f.write(
                    f"{item['run_timestamp']}\t{item['dataset']}\t{item['seed']}\t"
                    f"{item['metric']}\t{item['value']:.8f}\n"
                )

        grouped = {}
        for item in self.seed_test_results:
            key = (item["dataset"], item["metric"])
            grouped.setdefault(key, []).append(item["value"])

        with open(summary_path, "w", encoding="utf-8") as f:
            f.write("run_timestamp\tdataset\tmetric\tn\tmean\tstd\n")
            for (dataset_name, metric), values in sorted(grouped.items()):
                arr = torch.tensor(values, dtype=torch.float32)
                mean_value = float(arr.mean().item())
                std_value = float(arr.std(unbiased=False).item()) if arr.numel() > 1 else 0.0
                f.write(
                    f"{self.run_timestamp}\t{dataset_name}\t{metric}\t{len(values)}\t"
                    f"{mean_value:.8f}\t{std_value:.8f}\n"
                )

        print(f"[summary] seed test metrics saved to {raw_path}")
        print(f"[summary] seed test summary saved to {summary_path}")

    def _log_high_loss_samples(self, i_batch, sample_names, bag_preds, bag_label, clf_loss, total_loss):
        if not self.cfg.get("enable_high_loss_logging", True):
            return

        threshold = float(self.cfg.get("high_loss_threshold", 2.0))
        print_limit = int(self.cfg.get("high_loss_print_limit_per_epoch", 10))
        current_epoch = int(self.cfg.get("current_epoch", 0))

        with torch.no_grad():
            if bag_preds.ndim == 2 and bag_preds.shape[0] == bag_label.numel():
                per_sample_loss = F.cross_entropy(bag_preds.float(), bag_label.long(), reduction="none")
                probs = F.softmax(bag_preds.float(), dim=1)
                pred_conf, pred_label = probs.max(dim=1)
            else:
                per_sample_loss = torch.full(
                    (bag_label.numel(),),
                    float(clf_loss.detach().item()),
                    device=bag_label.device,
                )
                pred_label = torch.zeros_like(bag_label)
                pred_conf = torch.zeros_like(bag_label, dtype=torch.float32)

            high_mask = per_sample_loss.detach() >= threshold
            if not bool(high_mask.any().item()):
                return

            losses = per_sample_loss.detach().cpu().view(-1)
            labels = bag_label.detach().cpu().view(-1)
            preds = pred_label.detach().cpu().view(-1)
            confs = pred_conf.detach().cpu().view(-1)
            high_indices = high_mask.detach().cpu().view(-1).nonzero(as_tuple=False).view(-1).tolist()
            if sample_names is None:
                sample_names = [f"sample_{idx}" for idx in range(len(losses))]

        rows = []
        for local_idx in high_indices:
            sample_name = str(sample_names[local_idx]) if local_idx < len(sample_names) else f"sample_{local_idx}"
            row = [
                str(current_epoch),
                str(self.current_seed),
                str(i_batch),
                sample_name,
                str(int(labels[local_idx].item())),
                str(int(preds[local_idx].item())),
                f"{float(confs[local_idx].item()):.6f}",
                f"{float(losses[local_idx].item()):.6f}",
                f"{float(total_loss.detach().item()):.6f}",
            ]
            rows.append("\t".join(row))

            if self.high_loss_print_count < print_limit:
                print(
                    f"[High Loss] epoch={current_epoch}, batch={i_batch}, sample={sample_name}, "
                    f"label={row[4]}, pred={row[5]}, conf={row[6]}, cls_loss={row[7]}"
                )
                self.high_loss_print_count += 1

        with open(self.high_loss_log_path, "a", encoding="utf-8") as f:
            f.write("\n".join(rows) + "\n")

    def _run_training(self):
        epochs = int(self._cfg_list_value("epochs", 12))
        best_metric = None
        current_epoch = 0
        print(f"[train] max epochs: {epochs}")

        for epoch in range(epochs):
            current_epoch = epoch + 1
            self.cfg["current_epoch"] = current_epoch
            self.high_loss_print_count = 0
            print(f"[train] dataset={self.current_dataset}, epoch={current_epoch}, lr={self.optimizer.param_groups[0]['lr']:.8f}")

            train_cltor = self._train_each_epoch()
            train_results = self._eval_and_print(train_cltor, name="train", at_epoch=current_epoch)

            val_cltor = self.eval_model(
                self.model,
                self.data_loader[self.current_dataset]["val"],
                split="val",
                plot_roi_debug=True,
            )
            val_results = self._eval_and_print(val_cltor, name="val", at_epoch=current_epoch)
            self._log_batch_curve_figure(current_epoch)

            monitor_metric = val_results["loss"] if self.cfg.get("only_val_loss", False) else val_results["loss"] - val_results.get("acc", 0.0)
            self.lr_scheduler.step(monitor_metric)
            should_stop = self.early_stop.step(current_epoch, monitor_metric)

            if best_metric is None or monitor_metric < best_metric:
                best_metric = monitor_metric
                self._save_model(current_epoch, ckpt_type="best")
                print(f"[save] best checkpoint saved at epoch {current_epoch}")

            if should_stop:
                print(f"[early stop] stopped at epoch {current_epoch}")
                break

        self._save_model(current_epoch, ckpt_type="last")

    def _move_batch_to_device(self, data_x, data_y):
        return data_x.to(self.device, non_blocking=True), data_y.to(self.device, non_blocking=True)

    def _train_each_epoch(self):
        self.model.train()
        if hasattr(self.model, "text_encoder"):
            self.model.text_encoder.eval()

        all_pred, all_gt = [], []
        all_feature_dict = {"image": [], "text": []}
        idx_collector, x_collector, y_collector, coords_collector, cluster_collector = [], [], [], [], []

        train_loader = self.data_loader[self.current_dataset]["train"]
        bp_every_batch = int(self.cfg.get("bp_every_batch", 1))
        profile_timing = bool(self.cfg.get("enable_timing_profile", False))

        def sync_for_timing():
            if profile_timing and torch.cuda.is_available():
                torch.cuda.synchronize()

        start_time = time.perf_counter()
        for i_batch, (data_idx, data_x, data_y, coords, cluster) in enumerate(train_loader, start=1):
            data_x, data_y = self._move_batch_to_device(data_x, data_y)
            idx_collector.append(data_idx)
            x_collector.append(data_x)
            y_collector.append(data_y)
            coords_collector.append(coords)
            cluster_collector.append(cluster)

            if i_batch % bp_every_batch != 0:
                continue

            sync_for_timing()
            update_start = time.perf_counter()
            cur_pred, feature_dict = self._update_network(
                i_batch,
                x_collector,
                y_collector,
                idx_collector,
                coords_collector,
                cluster_collector,
            )
            sync_for_timing()

            if profile_timing:
                print(f"[Train Profile] update={time.perf_counter() - update_start:.4f}s")

            all_pred.append(cur_pred.detach())
            all_gt.append(torch.cat(y_collector, dim=0).detach())
            all_feature_dict["image"].append(feature_dict["image"].detach())
            all_feature_dict["text"].append(feature_dict["text"].detach())

            idx_collector, x_collector, y_collector, coords_collector, cluster_collector = [], [], [], [], []

        all_pred = torch.cat(all_pred, dim=0).cpu()
        all_gt = torch.cat(all_gt, dim=0).squeeze(1).cpu()
        all_feature_dict["image"] = torch.cat(all_feature_dict["image"], dim=0).cpu()
        all_feature_dict["text"] = torch.cat(all_feature_dict["text"], dim=0).cpu()

        if profile_timing:
            print(f"[Epoch Profile] total={time.perf_counter() - start_time:.4f}s")

        return {"pred": {"y": all_gt, "y_hat": all_pred, "all_feature_dict": all_feature_dict}}

    def _update_network(self, i_batch, xs, ys, idx_collector, coords, clusters):
        sample_names = self._get_batch_sample_names(idx_collector, dataset_split="train")
        self.model.current_sample_names = sample_names

        bag_preds, loss_dict, feature_dict = self.model(xs, coords=coords, custer=clusters, is_eval=False)
        bag_label = torch.cat(ys, dim=0).squeeze(-1)
        clf_loss = self.loss_function(bag_preds, bag_label)

        total_loss = (
            clf_loss
            + float(self.cfg.get("lambda_proto_sep", 0.05)) * loss_dict["prototype_separation_loss"]
            + float(self.cfg.get("lambda_class_sep", self.cfg.get("lambda_class_sim", 0.05))) * loss_dict["class_separation_loss"]
            + float(self.cfg.get("lambda_roi_size", 0.05)) * loss_dict["roi_size_loss"]
            + float(self.cfg.get("lambda_roi_overlap", 0.05)) * loss_dict["roi_overlap_loss"]
        )
        self._log_high_loss_samples(i_batch, sample_names, bag_preds, bag_label, clf_loss, total_loss)
        self._record_and_plot_roi_debug(i_batch, sample_names, coords, clusters, feature_dict)

        self.optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        max_norm = self.cfg.get("max_norm", 1)
        if str(max_norm) != "None":
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(max_norm))
        self.optimizer.step()

        self.global_batch_step += 1
        self._log_batch_metrics(i_batch, clf_loss, total_loss, loss_dict)
        self._cache_batch_curve_point(i_batch, clf_loss, total_loss)

        wandb_log_every_n = int(self.cfg.get("wandb_log_every_n", 50))
        if wandb_log_every_n > 0 and i_batch % wandb_log_every_n == 0:
            current_epoch = int(self.cfg.get("current_epoch", 0))
            wandb.log(
                {
                    "train_batch/total_loss": total_loss.item(),
                    "train_batch/classification_loss": clf_loss.item(),
                    "train_batch/prototype_separation_loss": loss_dict["prototype_separation_loss"].item(),
                    "train_batch/class_separation_loss": loss_dict["class_separation_loss"].item(),
                    "train_batch/roi_size_loss": loss_dict["roi_size_loss"].item(),
                    "train_batch/roi_overlap_loss": loss_dict["roi_overlap_loss"].item(),
                    "train_batch/epoch": current_epoch,
                    "train_batch/batch_in_epoch": i_batch,
                    "train_batch/batch_global": self.global_batch_step,
                }
            )

        return bag_preds, feature_dict

    @torch.no_grad()
    def eval_model(self, model, loader, ckpt_path=None, split="val", plot_roi_debug=False):
        if ckpt_path is not None:
            model.load_state_dict(torch.load(ckpt_path, map_location=self.device)["model"])
        model.eval()

        all_idx, all_pred, all_gt = [], [], []
        idx_collector, x_collector, y_collector, coords_collector, cluster_collector = [], [], [], [], []
        eval_every_batch = int(self.cfg.get("eval_every_batch", 1))
        roi_plot_sample_names, roi_plot_batch_indices = set(), set()
        if plot_roi_debug and split == "val" and self.cfg.get("enable_roi_seed_plot", True):
            roi_plot_sample_names, roi_plot_batch_indices = self._select_val_roi_plot_targets(loader)

        for i_batch, (data_idx, data_x, data_y, coords, cluster) in enumerate(loader, start=1):
            data_x, data_y = self._move_batch_to_device(data_x, data_y)
            idx_collector.append(data_idx)
            x_collector.append(data_x)
            y_collector.append(data_y)
            coords_collector.append(coords)
            cluster_collector.append(cluster)

            if i_batch % eval_every_batch != 0:
                continue

            sample_names = self._get_batch_sample_names(idx_collector, dataset_split=split)
            model.current_sample_names = sample_names
            cur_pred = model(x_collector, coords=coords_collector, custer=cluster_collector, is_eval=True)
            if plot_roi_debug and split == "val":
                self._record_and_plot_roi_debug(
                    i_batch,
                    sample_names,
                    coords_collector,
                    cluster_collector,
                    {"roi_debug": getattr(model, "roi_debug_info", [])},
                    split=split,
                    plot_sample_names=roi_plot_sample_names,
                    plot_batch_indices=roi_plot_batch_indices,
                )
            all_pred.append(cur_pred.detach().cpu())
            all_gt.append(torch.cat(y_collector, dim=0).detach().cpu())
            all_idx.append(torch.cat(idx_collector, dim=0).detach().cpu())
            idx_collector, x_collector, y_collector, coords_collector, cluster_collector = [], [], [], [], []

        all_pred = torch.cat(all_pred, dim=0)
        all_gt = torch.cat(all_gt, dim=0).squeeze(1)
        all_idx = torch.cat(all_idx, dim=0).squeeze(1)
        return {"pred": {"y": all_gt, "y_hat": all_pred, "idx": all_idx}}

    def _eval_and_print(self, cltor, name="", at_epoch=None):
        eval_cltor = cltor.get("pred", cltor) if isinstance(cltor, dict) else cltor
        if_binary = len(self.current_ensemble_classes["count"]) == 2
        if if_binary:
            results = self.b_evaluator.compute(eval_cltor, self.cfg["b_metrics_list"], self.cfg["loss_function"])
        else:
            results = self.m_evaluator.compute(eval_cltor, self.cfg["m_metrics_list"], self.cfg["loss_function"])

        print(f"[{name}] epoch={at_epoch}: " + " ".join([f"{k}={v:.6f}" for k, v in results.items()]))
        self._log_epoch_metrics(name, at_epoch, results)

        if isinstance(at_epoch, int):
            payload = rename_keys(results, f"{name}_epoch", sep="/")
            payload["epoch"] = at_epoch
        else:
            payload = rename_keys(results, f"{name}_final", sep="/")
        wandb.log(payload)
        return results

    def _eval_all(self, loaders):
        for split, loader in loaders.items():
            cltor = self.eval_model(self.model, loader, split=split)
            self._eval_and_print(cltor, name=split, at_epoch="final")

    def _save_model(self, epoch, ckpt_type="best"):
        save_path = osp.join(self.current_save_result_dir, "model_ckpts", f"{ckpt_type}.pth")
        torch.save(
            {
                "epoch": epoch,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "cfg": self.cfg,
            },
            save_path,
        )
