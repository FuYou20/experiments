import argparse
import glob
import os
import os.path as osp
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import yaml


def add_project_root_to_path():
    """Allow this script to run from the project root or from an analysis subdirectory."""
    here = Path(__file__).resolve().parent
    candidates = [Path.cwd().resolve(), here, *here.parents]
    for candidate in candidates:
        if (candidate / "dataset").is_dir() and (candidate / "models").is_dir():
            candidate_str = str(candidate)
            if candidate_str not in sys.path:
                sys.path.insert(0, candidate_str)
            return candidate
    raise ModuleNotFoundError(
        "Could not locate project root containing both 'dataset' and 'models'. "
        "Run this script inside the QPMIL-VL project or move it under the project tree."
    )


PROJECT_ROOT = add_project_root_to_path()

from dataset import get_data_loaders
from models import QPMIL_VL, freeze_weight
from models.conch import create_model_from_pretrained
from utils import get_current_ensemble_classes, get_device, mkdir_if_missing


def load_yaml(path):
    path = resolve_path(path)
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_cfg_paths(cfg):
    """Resolve config file paths that project utilities read directly."""
    for key in ["class_ensemble_path", "conch_ckpt_path", "eval_template_path"]:
        if key in cfg and cfg[key] not in [None, ""]:
            cfg[key] = resolve_path(cfg[key])
    return cfg


def resolve_path(path):
    if path is None:
        return None
    path = Path(path).expanduser()
    if path.is_absolute():
        return str(path)
    cwd_path = Path.cwd() / path
    if cwd_path.exists():
        return str(cwd_path)
    return str(PROJECT_ROOT / path)


def safe_name(name):
    return str(name).replace("/", "_").replace("\\", "_").replace(":", "_")


def unwrap_batched_value(value):
    if isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    if isinstance(value, torch.Tensor) and value.dim() > 0 and value.size(0) == 1:
        value = value.squeeze(0)
    return value


def to_cpu_tensor(value, dtype=None):
    value = unwrap_batched_value(value)
    tensor = torch.as_tensor(value)
    if dtype is not None:
        tensor = tensor.to(dtype=dtype)
    return tensor.detach().cpu()


def get_batch_sample_names(loader, data_idx):
    try:
        idx_tensor = to_cpu_tensor(data_idx, dtype=torch.long).view(-1)
        dataset = loader.dataset
        if hasattr(dataset, "sids"):
            return [str(dataset.sids[int(idx.item())]) for idx in idx_tensor]
    except Exception:
        pass
    return [f"sample_{i}" for i in range(int(torch.as_tensor(data_idx).numel()))]


def resolve_ckpt_path(args, dataset_name):
    if args.ckpt_path:
        return resolve_path(args.ckpt_path)
    if args.seed_result_dir:
        return resolve_path(osp.join(args.seed_result_dir, "model_ckpts", "best.pth"))
    if args.run_dir:
        return resolve_path(osp.join(args.run_dir, dataset_name, f"seed_{args.seed}", "model_ckpts", "best.pth"))
    raise ValueError("Please provide --ckpt-path, --seed-result-dir, or --run-dir.")


def load_checkpoint(model, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    epoch = ckpt.get("epoch", "unknown") if isinstance(ckpt, dict) else "unknown"
    return epoch


def build_base_model(cfg, device):
    if cfg["base_model_arch"] != "CONCH":
        raise NotImplementedError("Only CONCH is currently supported.")
    base_model, _ = create_model_from_pretrained(
        "conch_ViT-B-16",
        checkpoint_path=cfg["conch_ckpt_path"],
        device=device,
    )
    base_model.eval()
    base_model.dtype = base_model.logit_scale.dtype
    freeze_weight(base_model, cfg["base_model_arch"])
    return base_model


def build_model(cfg, dataset_name, device):
    base_model = build_base_model(cfg, device)
    current_ensemble_classes = get_current_ensemble_classes(cfg, dataset_name)
    model = QPMIL_VL(
        cfg=cfg,
        base_model=base_model,
        device=device,
        current_ensemble_classes=current_ensemble_classes,
    ).to(device)
    return model


def select_region_indices(region_weights, threshold=None, min_regions=5, top_n=None):
    region_weights = to_cpu_tensor(region_weights, dtype=torch.float32).view(-1)
    if region_weights.numel() == 0:
        return torch.empty((0,), dtype=torch.long)

    if top_n is not None and int(top_n) > 0:
        k = min(int(top_n), region_weights.numel())
        _, selected_regions = torch.topk(region_weights, k=k, largest=True, sorted=True)
        return selected_regions.to(dtype=torch.long)

    threshold = 0.0 if threshold is None else float(threshold)
    selected_regions = torch.nonzero(region_weights >= threshold, as_tuple=False).view(-1)
    if selected_regions.numel() == 0:
        k = min(int(min_regions), region_weights.numel())
        _, selected_regions = torch.topk(region_weights, k=k, largest=True, sorted=True)
    return selected_regions.to(dtype=torch.long)


def region_graph_to_patch_coords(
    coords_item,
    cluster_item,
    region_weights,
    threshold,
    min_regions,
    top_n=None,
    selected_regions=None,
):
    coords_tensor = to_cpu_tensor(coords_item, dtype=torch.float32).view(-1, 2)
    cluster_item = unwrap_batched_value(cluster_item)
    if not isinstance(cluster_item, dict):
        raise TypeError("cluster_item must be a region_graph_v2 dict.")

    patch_indices = to_cpu_tensor(cluster_item["patch_indices"], dtype=torch.long).view(-1)
    region_sizes = to_cpu_tensor(cluster_item["region_sizes"], dtype=torch.long).view(-1)
    region_weights = to_cpu_tensor(region_weights, dtype=torch.float32).view(-1)

    if coords_tensor.numel() == 0 or patch_indices.numel() == 0 or region_sizes.numel() == 0:
        return coords_tensor, torch.empty((0, 2)), torch.empty((0,))
    if int(patch_indices.max().item()) >= coords_tensor.size(0):
        raise IndexError("patch_indices contain values outside the coordinate array.")
    if region_sizes.numel() != region_weights.numel():
        raise ValueError("region_weights length must match region_sizes length.")

    region_ptr = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(region_sizes, dim=0)])
    if selected_regions is None:
        selected_regions = select_region_indices(
            region_weights=region_weights,
            threshold=threshold,
            min_regions=min_regions,
            top_n=top_n,
        )
    else:
        selected_regions = to_cpu_tensor(selected_regions, dtype=torch.long).view(-1)

    roi_patch_indices = []
    roi_patch_weights = []
    for region_idx in selected_regions.tolist():
        region_idx = int(region_idx)
        start = int(region_ptr[region_idx].item())
        end = int(region_ptr[region_idx + 1].item())
        cur_patch_indices = patch_indices[start:end]
        roi_patch_indices.append(cur_patch_indices)
        roi_patch_weights.append(
            torch.full((cur_patch_indices.numel(),), float(region_weights[region_idx].item()))
        )

    if not roi_patch_indices:
        return coords_tensor, torch.empty((0, 2)), torch.empty((0,))

    roi_patch_indices = torch.cat(roi_patch_indices, dim=0)
    roi_patch_weights = torch.cat(roi_patch_weights, dim=0)
    return coords_tensor, coords_tensor[roi_patch_indices], roi_patch_weights


def selected_region_records(coords_item, cluster_item, region_weights, threshold, min_regions, top_n=None):
    coords_tensor = to_cpu_tensor(coords_item, dtype=torch.float32).view(-1, 2)
    cluster_item = unwrap_batched_value(cluster_item)
    patch_indices = to_cpu_tensor(cluster_item["patch_indices"], dtype=torch.long).view(-1)
    region_sizes = to_cpu_tensor(cluster_item["region_sizes"], dtype=torch.long).view(-1)
    region_weights = to_cpu_tensor(region_weights, dtype=torch.float32).view(-1)
    region_ptr = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(region_sizes, dim=0)])

    selected_regions = select_region_indices(
        region_weights=region_weights,
        threshold=threshold,
        min_regions=min_regions,
        top_n=top_n,
    )

    records = []
    for region_idx in selected_regions.tolist():
        region_idx = int(region_idx)
        start = int(region_ptr[region_idx].item())
        end = int(region_ptr[region_idx + 1].item())
        cur_patch_indices = patch_indices[start:end]
        cur_coords = coords_tensor[cur_patch_indices]
        if cur_coords.numel() == 0:
            continue
        x_values = cur_coords[:, 0]
        y_values = cur_coords[:, 1]
        records.append(
            {
                "region_id": region_idx,
                "weight": float(region_weights[region_idx].item()),
                "patch_count": int(cur_patch_indices.numel()),
                "patch_index_min": int(cur_patch_indices.min().item()),
                "patch_index_max": int(cur_patch_indices.max().item()),
                "x_min": float(x_values.min().item()),
                "x_max": float(x_values.max().item()),
                "y_min": float(y_values.min().item()),
                "y_max": float(y_values.max().item()),
                "x_unique": int(torch.unique(x_values).numel()),
                "y_unique": int(torch.unique(y_values).numel()),
            }
        )
    return records


def write_selected_region_debug(path, records, seed_indices):
    path = resolve_path(path)
    os.makedirs(osp.dirname(path) or ".", exist_ok=True)
    seed_set = {int(x) for x in to_cpu_tensor(seed_indices, dtype=torch.long).view(-1).tolist()}
    header = [
        "region_id",
        "is_seed",
        "weight",
        "patch_count",
        "patch_index_min",
        "patch_index_max",
        "x_min",
        "x_max",
        "y_min",
        "y_max",
        "x_unique",
        "y_unique",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(header) + "\n")
        for item in records:
            row = [
                item["region_id"],
                int(item["region_id"] in seed_set),
                f"{item['weight']:.8f}",
                item["patch_count"],
                item["patch_index_min"],
                item["patch_index_max"],
                f"{item['x_min']:.2f}",
                f"{item['x_max']:.2f}",
                f"{item['y_min']:.2f}",
                f"{item['y_max']:.2f}",
                item["x_unique"],
                item["y_unique"],
            ]
            f.write("\t".join(str(x) for x in row) + "\n")
    return path


def plot_selected_region_debug(
    sample_name,
    coords_item,
    cluster_item,
    roi_debug,
    save_path,
    threshold,
    min_regions,
    top_n=None,
):
    roi_union = roi_debug["roi_union_mask"]
    seed_indices = to_cpu_tensor(roi_debug["seed_indices"], dtype=torch.long).view(-1)
    records = selected_region_records(
        coords_item=coords_item,
        cluster_item=cluster_item,
        region_weights=roi_union,
        threshold=threshold,
        min_regions=min_regions,
        top_n=top_n,
    )

    coords_tensor = to_cpu_tensor(coords_item, dtype=torch.float32).view(-1, 2)
    cluster_item = unwrap_batched_value(cluster_item)
    patch_indices = to_cpu_tensor(cluster_item["patch_indices"], dtype=torch.long).view(-1)
    region_sizes = to_cpu_tensor(cluster_item["region_sizes"], dtype=torch.long).view(-1)
    region_ptr = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(region_sizes, dim=0)])
    seed_set = {int(x) for x in seed_indices.tolist()}

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(coords_tensor[:, 0], coords_tensor[:, 1], s=2, c="#d9d9d9", alpha=0.18, linewidths=0)
    colors = plt.cm.tab20(torch.linspace(0, 1, max(len(records), 1)).numpy())
    for i, item in enumerate(records):
        region_idx = int(item["region_id"])
        start = int(region_ptr[region_idx].item())
        end = int(region_ptr[region_idx + 1].item())
        cur_coords = coords_tensor[patch_indices[start:end]]
        marker_size = 12 if region_idx in seed_set else 7
        alpha = 0.95 if region_idx in seed_set else 0.75
        ax.scatter(
            cur_coords[:, 0],
            cur_coords[:, 1],
            s=marker_size,
            c=[colors[i]],
            alpha=alpha,
            linewidths=0,
            label=f"r{region_idx}, n={item['patch_count']}, w={item['weight']:.2f}",
        )

    seed_text = ",".join(str(int(x)) for x in seed_indices.tolist())
    ax.set_title(f"{sample_name}\nSelected region debug, seeds=[{seed_text}]")
    ax.set_aspect("equal", adjustable="box")
    ax.invert_yaxis()
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    if len(records) <= 15:
        ax.legend(loc="best", fontsize=6)
    fig.tight_layout()
    save_path = resolve_path(save_path)
    os.makedirs(osp.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return save_path, records


def seed_patch_coords(coords_item, cluster_item, seed_indices):
    coords_tensor = to_cpu_tensor(coords_item, dtype=torch.float32).view(-1, 2)
    cluster_item = unwrap_batched_value(cluster_item)
    patch_indices = to_cpu_tensor(cluster_item["patch_indices"], dtype=torch.long).view(-1)
    region_sizes = to_cpu_tensor(cluster_item["region_sizes"], dtype=torch.long).view(-1)
    seed_indices = to_cpu_tensor(seed_indices, dtype=torch.long).view(-1)
    region_ptr = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(region_sizes, dim=0)])

    out = []
    for seed_idx in seed_indices.tolist():
        seed_idx = int(seed_idx)
        if 0 <= seed_idx < region_sizes.numel():
            start = int(region_ptr[seed_idx].item())
            end = int(region_ptr[seed_idx + 1].item())
            out.append(coords_tensor[patch_indices[start:end]])
    if not out:
        return torch.empty((0, 2), dtype=torch.float32)
    return torch.cat(out, dim=0)


def resolve_template_path(path_value, dataset_name):
    if path_value is None:
        return None
    path_value = str(path_value)
    if "{}" in path_value:
        return path_value.format(dataset_name)
    return path_value


def load_coords_from_file(coord_dir, sample_name):
    if coord_dir is None or not osp.isdir(coord_dir):
        return None

    candidates = [
        osp.join(coord_dir, f"{sample_name}.h5"),
        osp.join(coord_dir, f"{sample_name}.pt"),
    ]
    candidates.extend(sorted(glob.glob(osp.join(coord_dir, f"{sample_name}*"))))

    for path in candidates:
        if not osp.exists(path):
            continue
        if path.endswith(".h5"):
            import h5py

            with h5py.File(path, "r") as f:
                if "coords" not in f:
                    continue
                return torch.as_tensor(f["coords"][:], dtype=torch.float32)
        if path.endswith(".pt"):
            return torch.as_tensor(torch.load(path, map_location="cpu"), dtype=torch.float32)
    return None


def ensure_coords(coords_item, cfg, dataset_name, sample_name):
    try:
        coords_tensor = to_cpu_tensor(coords_item, dtype=torch.float32).view(-1, 2)
        if coords_tensor.numel() > 0:
            return coords_tensor
    except Exception:
        pass

    coord_dir = resolve_template_path(cfg.get("path_coords", None), dataset_name)
    coords_tensor = load_coords_from_file(coord_dir, sample_name)
    if coords_tensor is None:
        raise FileNotFoundError(
            f"No coordinates found for {sample_name}. Provide coords through the dataloader "
            f"or set path_coords to the h5 coordinate directory."
        )
    return coords_tensor


def load_feature_tensor(pt_path):
    data = torch.load(resolve_path(pt_path), map_location="cpu")
    if isinstance(data, torch.Tensor):
        features = data
    elif isinstance(data, dict):
        feature_keys = ["features", "feats", "x", "embeddings", "patch_features"]
        found_key = next((key for key in feature_keys if key in data), None)
        if found_key is None:
            raise KeyError(f"Could not find feature tensor in {pt_path}. Existing keys: {list(data.keys())}")
        features = data[found_key]
    else:
        raise TypeError(f"Unsupported feature file type: {type(data)}")

    features = torch.as_tensor(features, dtype=torch.float32)
    if features.dim() == 3 and features.size(0) == 1:
        features = features.squeeze(0)
    if features.dim() != 2:
        raise ValueError(f"Expected feature tensor shape [num_patches, dim], got {tuple(features.shape)}")
    return features


def load_h5_coords(h5_path):
    import h5py

    h5_path = resolve_path(h5_path)
    with h5py.File(h5_path, "r") as f:
        if "coords" not in f:
            raise KeyError(f"No 'coords' dataset found in {h5_path}. Existing keys: {list(f.keys())}")
        coords = f["coords"][:]
    coords = torch.as_tensor(coords, dtype=torch.float32)
    if coords.dim() != 2 or coords.size(1) != 2:
        raise ValueError(f"Expected coords shape [num_patches, 2], got {tuple(coords.shape)}")
    return coords


def find_cluster_graph_path(cfg, dataset_name, feature_pt_path, cluster_pt_path=None):
    if cluster_pt_path not in [None, ""]:
        cluster_pt_path = resolve_path(cluster_pt_path)
        if not osp.exists(cluster_pt_path):
            raise FileNotFoundError(f"Cluster graph not found: {cluster_pt_path}")
        return cluster_pt_path

    cluster_dir = resolve_template_path(cfg.get("path_culster", None), dataset_name)
    if cluster_dir is None:
        raise ValueError("cluster_pt_path is required when cfg['path_culster'] is not set.")
    cluster_dir = resolve_path(cluster_dir)
    if not osp.isdir(cluster_dir):
        raise FileNotFoundError(f"Cluster directory not found: {cluster_dir}")

    stem = Path(feature_pt_path).stem
    candidates = [
        osp.join(cluster_dir, f"{stem}_cluster_graph_v2.pt"),
        osp.join(cluster_dir, f"{stem}_cluster.pt"),
        osp.join(cluster_dir, f"{stem}.pt"),
    ]
    candidates.extend(sorted(glob.glob(osp.join(cluster_dir, f"{stem}*.pt"))))
    for path in candidates:
        if osp.exists(path):
            return path
    raise FileNotFoundError(f"Could not find cluster graph for feature stem '{stem}' in {cluster_dir}.")


def load_cluster_graph(cluster_pt_path):
    cluster = torch.load(resolve_path(cluster_pt_path), map_location="cpu")
    if not isinstance(cluster, dict):
        raise TypeError(f"Cluster graph must be a dict, got {type(cluster)}")
    required = ["patch_indices", "region_sizes", "edge_index"]
    missing = [key for key in required if key not in cluster]
    if missing:
        raise KeyError(f"Cluster graph missing keys: {missing}")
    graph_format = cluster.get("format", None)
    if graph_format != "region_graph_v2":
        print(f"[warning] cluster format is {graph_format}, expected region_graph_v2.")
    return cluster


def draw_csv_roi_overlay(
    svs_path,
    csv_path,
    save_path,
    x_col="X_base",
    y_col="Y_base",
    thumbnail_size=(2000, 2000),
    line_color="red",
    line_width=4,
):
    import openslide
    import numpy as np
    import pandas as pd
    from PIL import ImageDraw

    svs_path = resolve_path(svs_path)
    csv_path = resolve_path(csv_path)
    save_path = resolve_path(save_path)

    if not osp.exists(svs_path):
        raise FileNotFoundError(f"SVS not found: {svs_path}")
    if not osp.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    slide = openslide.OpenSlide(svs_path)
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]

    required_cols = [x_col, y_col]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Existing columns: {list(df.columns)}")

    coords = df[required_cols].copy()
    coords[x_col] = pd.to_numeric(coords[x_col], errors="coerce")
    coords[y_col] = pd.to_numeric(coords[y_col], errors="coerce")
    coords = coords.dropna(subset=required_cols)

    width, height = slide.dimensions
    coords = coords[
        (coords[x_col] >= 0)
        & (coords[y_col] >= 0)
        & (coords[x_col] < width)
        & (coords[y_col] < height)
    ]
    if len(coords) < 2:
        raise ValueError(f"Not enough valid points to draw ROI. Valid points: {len(coords)}")

    points = coords[required_cols].to_numpy(dtype=np.float32)
    thumb = slide.get_thumbnail(thumbnail_size).convert("RGB")
    scale_x = thumb.width / float(width)
    scale_y = thumb.height / float(height)
    points_thumb = [(float(x * scale_x), float(y * scale_y)) for x, y in points]

    draw = ImageDraw.Draw(thumb)
    draw.line(points_thumb + [points_thumb[0]], fill=line_color, width=line_width)

    os.makedirs(osp.dirname(save_path) or ".", exist_ok=True)
    thumb.save(save_path)
    slide.close()
    return save_path, len(points_thumb)


def save_side_by_side_comparison(model_roi_path, manual_roi_path, save_path, title=None):
    from PIL import Image as PILImage

    model_img = PILImage.open(model_roi_path).convert("RGB")
    manual_img = PILImage.open(manual_roi_path).convert("RGB")
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    axes[0].imshow(model_img)
    axes[0].set_title("Model ROI heatmap")
    axes[0].axis("off")
    axes[1].imshow(manual_img)
    axes[1].set_title("External ROI annotation")
    axes[1].axis("off")
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    save_path = resolve_path(save_path)
    os.makedirs(osp.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_roi_heatmap(
    sample_name,
    coords_item,
    cluster_item,
    roi_debug,
    pred_label,
    label,
    confidence,
    save_path,
    threshold,
    min_regions,
    display_top_regions=None,
):
    roi_union = roi_debug["roi_union_mask"]
    roi_masks = to_cpu_tensor(roi_debug["roi_masks"], dtype=torch.float32)
    seed_indices = roi_debug["seed_indices"]
    selected_regions = select_region_indices(
        region_weights=roi_union,
        threshold=threshold,
        min_regions=min_regions,
        top_n=display_top_regions,
    )

    all_coords, union_coords, union_weights = region_graph_to_patch_coords(
        coords_item=coords_item,
        cluster_item=cluster_item,
        region_weights=roi_union,
        threshold=threshold,
        min_regions=min_regions,
        selected_regions=selected_regions,
    )
    seeds_coords = seed_patch_coords(coords_item, cluster_item, seed_indices)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)

    axes[0].scatter(all_coords[:, 0], all_coords[:, 1], s=2, c="#d9d9d9", alpha=0.22, linewidths=0)
    if union_coords.numel() > 0:
        sc = axes[0].scatter(
            union_coords[:, 0],
            union_coords[:, 1],
            s=7,
            c=union_weights,
            cmap="Reds",
            vmin=0.0,
            vmax=1.0,
            alpha=0.9,
            linewidths=0,
        )
        fig.colorbar(sc, ax=axes[0], fraction=0.035, pad=0.02, label="ROI union weight")
    if seeds_coords.numel() > 0:
        axes[0].scatter(seeds_coords[:, 0], seeds_coords[:, 1], s=13, c="#1f77b4", alpha=0.95, linewidths=0)
    axes[0].set_title("ROI union heatmap")

    colors = plt.cm.tab10(torch.linspace(0, 1, max(int(roi_masks.size(0)), 1)).numpy())
    axes[1].scatter(all_coords[:, 0], all_coords[:, 1], s=2, c="#d9d9d9", alpha=0.18, linewidths=0)
    cluster_item_unwrapped = unwrap_batched_value(cluster_item)
    patch_indices = to_cpu_tensor(cluster_item_unwrapped["patch_indices"], dtype=torch.long).view(-1)
    region_sizes = to_cpu_tensor(cluster_item_unwrapped["region_sizes"], dtype=torch.long).view(-1)
    region_ptr = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(region_sizes, dim=0)])
    coords_tensor = to_cpu_tensor(coords_item, dtype=torch.float32).view(-1, 2)
    used_roi_labels = set()
    for region_idx in selected_regions.tolist():
        region_idx = int(region_idx)
        if region_idx < 0 or region_idx >= region_sizes.numel():
            continue
        roi_idx = int(torch.argmax(roi_masks[:, region_idx]).item()) if roi_masks.numel() > 0 else 0
        start = int(region_ptr[region_idx].item())
        end = int(region_ptr[region_idx + 1].item())
        region_coords = coords_tensor[patch_indices[start:end]]
        label_text = None if roi_idx in used_roi_labels else f"ROI {roi_idx}"
        used_roi_labels.add(roi_idx)
        axes[1].scatter(
            region_coords[:, 0],
            region_coords[:, 1],
            s=7,
            c=[colors[roi_idx]],
            alpha=0.75,
            linewidths=0,
            label=label_text,
        )
    if seeds_coords.numel() > 0:
        axes[1].scatter(seeds_coords[:, 0], seeds_coords[:, 1], s=14, c="black", alpha=0.9, linewidths=0)
    if display_top_regions is not None and int(display_top_regions) > 0:
        axes[1].set_title(f"Top-{int(display_top_regions)} regions colored by strongest ROI")
    else:
        axes[1].set_title("Seed-wise ROI regions")
    if int(roi_masks.size(0)) <= 10:
        axes[1].legend(loc="best", fontsize=7)

    union_ratio = float(roi_debug.get("union_patch_ratio", 0.0))
    title = (
        f"{sample_name}\n"
        f"label={label}, pred={pred_label}, confidence={confidence:.4f}, union_patch_ratio={union_ratio:.4f}"
    )
    fig.suptitle(title, fontsize=10)

    for ax in axes:
        ax.set_aspect("equal", adjustable="box")
        ax.invert_yaxis()
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_summary_header(path):
    header = [
        "sample_name",
        "split",
        "label",
        "pred",
        "confidence",
        "correct",
        "union_patch_count",
        "union_patch_ratio",
        "seed_indices",
        "seed_scores",
        "roi_patch_counts",
        "roi_patch_ratios",
        "heatmap_path",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(header) + "\n")


def append_summary(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write("\t".join(str(x) for x in row) + "\n")


def tensor_list_string(value, dtype=torch.float32):
    tensor = to_cpu_tensor(value, dtype=dtype).view(-1)
    if dtype == torch.long:
        return ",".join(str(int(x.item())) for x in tensor)
    return ",".join(f"{float(x.item()):.6f}" for x in tensor)


@torch.no_grad()
def run_single_slide_compare(args):
    cfg = normalize_cfg_paths(load_yaml(args.config))
    if args.cuda_id is not None:
        cfg["cuda_id"] = int(args.cuda_id)

    device = get_device(cfg["cuda_id"])
    dataset_name = args.dataset or cfg["dataset_names"][0]
    output_dir = resolve_path(args.output_dir)
    mkdir_if_missing(output_dir)

    if args.ckpt_path in [None, ""]:
        raise ValueError("--ckpt-path is required for single-slide inference.")
    required_args = ["svs_path", "csv_path", "feature_pt_path", "coords_h5_path"]
    missing_args = [name for name in required_args if getattr(args, name, None) in [None, ""]]
    if missing_args:
        raise ValueError(f"Missing required single-slide args: {missing_args}")

    ckpt_path = resolve_path(args.ckpt_path)
    svs_path = resolve_path(args.svs_path)
    csv_path = resolve_path(args.csv_path)
    feature_pt_path = resolve_path(args.feature_pt_path)
    coords_h5_path = resolve_path(args.coords_h5_path)
    cluster_pt_path = find_cluster_graph_path(
        cfg=cfg,
        dataset_name=dataset_name,
        feature_pt_path=feature_pt_path,
        cluster_pt_path=getattr(args, "cluster_pt_path", None),
    )

    slide_name = getattr(args, "slide_name", None) or Path(feature_pt_path).stem
    print(f"[single] slide={slide_name}")
    print(f"[single] feature_pt={feature_pt_path}")
    print(f"[single] coords_h5={coords_h5_path}")
    print(f"[single] cluster_pt={cluster_pt_path}")
    print(f"[single] svs={svs_path}")
    print(f"[single] csv={csv_path}")
    print(f"[single] ckpt={ckpt_path}")
    print(f"[single] output_dir={output_dir}")

    features = load_feature_tensor(feature_pt_path)
    coords = load_h5_coords(coords_h5_path)
    cluster = load_cluster_graph(cluster_pt_path)

    if features.size(0) != coords.size(0):
        raise ValueError(f"Feature/coord count mismatch: features={features.size(0)}, coords={coords.size(0)}")

    patch_indices = to_cpu_tensor(cluster["patch_indices"], dtype=torch.long).view(-1)
    if patch_indices.numel() > 0 and int(patch_indices.max().item()) >= features.size(0):
        raise IndexError(
            f"Cluster patch index out of range: max={int(patch_indices.max().item())}, "
            f"feature_count={features.size(0)}"
        )

    model = build_model(cfg, dataset_name, device)
    ckpt_epoch = load_checkpoint(model, ckpt_path, device)
    model.eval()
    model.current_sample_names = [slide_name]
    print(f"[single] loaded checkpoint epoch={ckpt_epoch}")

    feature_batch = features.unsqueeze(0).to(device, non_blocking=True)
    logits, _, feature_dict = model([feature_batch], coords=[coords], custer=[cluster], is_eval=False)
    probs = F.softmax(logits.float(), dim=1)
    confidence, pred = probs.max(dim=1)

    pred_label = int(pred[0].detach().cpu().item())
    conf = float(confidence[0].detach().cpu().item())
    label = int(args.label) if getattr(args, "label", None) is not None else -1
    roi_debug_list = feature_dict.get("roi_debug", [])
    if not roi_debug_list:
        raise RuntimeError("Model did not return roi_debug.")
    roi_debug = roi_debug_list[0]

    model_roi_path = osp.join(output_dir, f"{safe_name(slide_name)}_model_roi_heatmap.png")
    manual_roi_path = osp.join(output_dir, f"{safe_name(slide_name)}_manual_roi_overlay.png")
    comparison_path = osp.join(output_dir, f"{safe_name(slide_name)}_model_vs_manual_roi.png")
    selected_region_debug_path = osp.join(output_dir, f"{safe_name(slide_name)}_displayed_regions.tsv")
    selected_region_debug_png = osp.join(output_dir, f"{safe_name(slide_name)}_displayed_regions.png")
    display_top_regions = getattr(args, "display_top_regions", None)
    if display_top_regions is not None:
        display_top_regions = int(display_top_regions)

    plot_roi_heatmap(
        sample_name=slide_name,
        coords_item=coords,
        cluster_item=cluster,
        roi_debug=roi_debug,
        pred_label=pred_label,
        label=label,
        confidence=conf,
        save_path=model_roi_path,
        threshold=float(args.roi_threshold),
        min_regions=int(args.min_regions),
        display_top_regions=display_top_regions,
    )
    selected_debug_png, selected_records = plot_selected_region_debug(
        sample_name=slide_name,
        coords_item=coords,
        cluster_item=cluster,
        roi_debug=roi_debug,
        save_path=selected_region_debug_png,
        threshold=float(args.roi_threshold),
        min_regions=int(args.min_regions),
        top_n=display_top_regions,
    )
    write_selected_region_debug(
        path=selected_region_debug_path,
        records=selected_records,
        seed_indices=roi_debug["seed_indices"],
    )
    manual_roi_path, valid_points = draw_csv_roi_overlay(
        svs_path=svs_path,
        csv_path=csv_path,
        save_path=manual_roi_path,
        x_col=getattr(args, "csv_x_col", "X_base"),
        y_col=getattr(args, "csv_y_col", "Y_base"),
        thumbnail_size=(int(getattr(args, "thumbnail_size", 2000)), int(getattr(args, "thumbnail_size", 2000))),
        line_color=getattr(args, "line_color", "red"),
        line_width=int(getattr(args, "line_width", 4)),
    )
    save_side_by_side_comparison(
        model_roi_path=model_roi_path,
        manual_roi_path=manual_roi_path,
        save_path=comparison_path,
        title=f"{slide_name} | pred={pred_label}, confidence={conf:.4f}",
    )

    summary_path = osp.join(output_dir, f"{safe_name(slide_name)}_single_slide_summary.tsv")
    write_summary_header(summary_path)
    append_summary(
        summary_path,
        [
            slide_name,
            "single",
            label,
            pred_label,
            f"{conf:.6f}",
            "" if label < 0 else int(label == pred_label),
            f"{float(roi_debug.get('union_patch_count', 0.0)):.6f}",
            f"{float(roi_debug.get('union_patch_ratio', 0.0)):.6f}",
            tensor_list_string(roi_debug["seed_indices"], dtype=torch.long),
            tensor_list_string(roi_debug.get("seed_scores", []), dtype=torch.float32),
            tensor_list_string(roi_debug.get("roi_patch_counts", []), dtype=torch.float32),
            tensor_list_string(roi_debug.get("roi_patch_ratios", []), dtype=torch.float32),
            model_roi_path,
        ],
    )

    print(f"[single] pred={pred_label}, confidence={conf:.6f}")
    print(f"[single] valid manual ROI points={valid_points}")
    print(f"[single] model ROI heatmap={model_roi_path}")
    print(f"[single] manual ROI overlay={manual_roi_path}")
    print(f"[single] comparison={comparison_path}")
    print(f"[single] displayed region debug={selected_region_debug_path}")
    print(f"[single] displayed region plot={selected_debug_png}")
    print(f"[single] summary={summary_path}")
    return {
        "slide_name": slide_name,
        "pred": pred_label,
        "confidence": conf,
        "model_roi_path": model_roi_path,
        "manual_roi_path": manual_roi_path,
        "comparison_path": comparison_path,
        "displayed_region_debug_path": selected_region_debug_path,
        "displayed_region_plot_path": selected_debug_png,
        "summary_path": summary_path,
    }


@torch.no_grad()
def run_inference(args):
    cfg = normalize_cfg_paths(load_yaml(args.config))
    cfg["data_split_seed"] = int(args.seed)
    if args.cuda_id is not None:
        cfg["cuda_id"] = int(args.cuda_id)
    if args.num_workers is not None:
        cfg["num_workers"] = int(args.num_workers)

    device = get_device(cfg["cuda_id"])
    dataset_name = args.dataset or cfg["dataset_names"][0]
    split = args.split
    output_dir = resolve_path(args.output_dir)
    mkdir_if_missing(output_dir)

    ckpt_path = resolve_ckpt_path(args, dataset_name)
    if not osp.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"[setup] config={args.config}")
    print(f"[setup] dataset={dataset_name}, split={split}, seed={args.seed}")
    print(f"[setup] checkpoint={ckpt_path}")
    print(f"[setup] output_dir={output_dir}")

    data_loader = get_data_loaders(cfg)
    if dataset_name not in data_loader:
        raise KeyError(f"Dataset {dataset_name} not found in data loaders.")
    if split not in data_loader[dataset_name]:
        raise KeyError(f"Split {split} not found for dataset {dataset_name}.")
    loader = data_loader[dataset_name][split]

    model = build_model(cfg, dataset_name, device)
    ckpt_epoch = load_checkpoint(model, ckpt_path, device)
    model.eval()
    print(f"[setup] loaded best checkpoint epoch={ckpt_epoch}")

    summary_path = osp.join(output_dir, "inference_summary.tsv")
    write_summary_header(summary_path)

    processed = 0
    for i_batch, (data_idx, data_x, data_y, coords, cluster) in enumerate(loader, start=1):
        if args.max_samples > 0 and processed >= args.max_samples:
            break

        sample_names = get_batch_sample_names(loader, data_idx)
        model.current_sample_names = sample_names

        data_x = data_x.to(device, non_blocking=True)
        data_y = data_y.to(device, non_blocking=True)

        logits, _, feature_dict = model([data_x], coords=[coords], custer=[cluster], is_eval=False)
        probs = F.softmax(logits.float(), dim=1)
        confidence, pred = probs.max(dim=1)
        labels = data_y.view(-1).long()
        roi_debug_list = feature_dict.get("roi_debug", [])

        for local_idx, roi_debug in enumerate(roi_debug_list):
            if args.max_samples > 0 and processed >= args.max_samples:
                break

            sample_name = sample_names[local_idx] if local_idx < len(sample_names) else f"sample_{i_batch}_{local_idx}"
            label = int(labels[min(local_idx, labels.numel() - 1)].detach().cpu().item())
            pred_label = int(pred[min(local_idx, pred.numel() - 1)].detach().cpu().item())
            conf = float(confidence[min(local_idx, confidence.numel() - 1)].detach().cpu().item())
            correct = int(label == pred_label)

            coords_item = coords[local_idx] if isinstance(coords, (list, tuple)) and local_idx < len(coords) else coords
            cluster_item = cluster[local_idx] if isinstance(cluster, (list, tuple)) and local_idx < len(cluster) else cluster
            coords_item = ensure_coords(coords_item, cfg, dataset_name, sample_name)

            heatmap_path = osp.join(output_dir, f"{safe_name(sample_name)}_roi_heatmap.png")
            plot_roi_heatmap(
                sample_name=sample_name,
                coords_item=coords_item,
                cluster_item=cluster_item,
                roi_debug=roi_debug,
                pred_label=pred_label,
                label=label,
                confidence=conf,
                save_path=heatmap_path,
                threshold=float(args.roi_threshold),
                min_regions=int(args.min_regions),
            )

            append_summary(
                summary_path,
                [
                    sample_name,
                    split,
                    label,
                    pred_label,
                    f"{conf:.6f}",
                    correct,
                    f"{float(roi_debug.get('union_patch_count', 0.0)):.6f}",
                    f"{float(roi_debug.get('union_patch_ratio', 0.0)):.6f}",
                    tensor_list_string(roi_debug["seed_indices"], dtype=torch.long),
                    tensor_list_string(roi_debug.get("seed_scores", []), dtype=torch.float32),
                    tensor_list_string(roi_debug.get("roi_patch_counts", []), dtype=torch.float32),
                    tensor_list_string(roi_debug.get("roi_patch_ratios", []), dtype=torch.float32),
                    heatmap_path,
                ],
            )

            processed += 1
            print(
                f"[infer] {processed}: sample={sample_name}, label={label}, "
                f"pred={pred_label}, conf={conf:.4f}, heatmap={heatmap_path}"
            )

    print(f"[done] processed={processed}")
    print(f"[done] summary={summary_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Run best-checkpoint inference and save ROI heatmaps.")
    parser.add_argument("--single-slide", action="store_true", help="Run one WSI without using dataloader/datasplit.")
    parser.add_argument("--config", default="main.yaml", help="Path to config yaml.")
    parser.add_argument("--dataset", default=None, help="Dataset name. Defaults to the first dataset in config.")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"], help="Split to run inference on.")
    parser.add_argument("--seed", type=int, default=1, help="Data split seed / fold id.")
    parser.add_argument("--ckpt-path", default=None, help="Direct path to model_ckpts/best.pth.")
    parser.add_argument("--seed-result-dir", default=None, help="Path to one seed result dir, e.g. .../tcga_rcc/seed_1.")
    parser.add_argument("--run-dir", default=None, help="Path to one run dir, e.g. results/run_YYYYmmdd_HHMMSS.")
    parser.add_argument("--output-dir", default="roi_heatmaps_best", help="Directory to save heatmaps and summary TSV.")
    parser.add_argument("--max-samples", type=int, default=20, help="Maximum samples to plot. Use 0 for all samples.")
    parser.add_argument("--roi-threshold", type=float, default=0.35, help="Region mask threshold for plotting.")
    parser.add_argument("--min-regions", type=int, default=5, help="Fallback top regions when threshold selects none.")
    parser.add_argument("--cuda-id", type=int, default=None, help="Override cuda_id in config.")
    parser.add_argument("--num-workers", type=int, default=None, help="Override num_workers in config.")
    parser.add_argument("--svs-path", default=None, help="Single-slide SVS path.")
    parser.add_argument("--csv-path", default=None, help="Single-slide external ROI CSV path.")
    parser.add_argument("--feature-pt-path", default=None, help="Single-slide feature .pt path.")
    parser.add_argument("--coords-h5-path", default=None, help="Single-slide coordinate .h5 path.")
    parser.add_argument("--cluster-pt-path", default=None, help="Single-slide region_graph_v2 .pt path.")
    parser.add_argument("--slide-name", default=None, help="Optional display name for the single slide.")
    parser.add_argument("--label", type=int, default=None, help="Optional ground-truth label for the single slide.")
    parser.add_argument("--csv-x-col", default="X_base", help="CSV x coordinate column.")
    parser.add_argument("--csv-y-col", default="Y_base", help="CSV y coordinate column.")
    parser.add_argument(
        "--display-top-regions",
        type=int,
        default=None,
        help="Single-slide plotting only: show top-N regions by ROI union attention score.",
    )
    parser.add_argument("--thumbnail-size", type=int, default=2000, help="SVS thumbnail max size for annotation overlay.")
    parser.add_argument("--line-color", default="red", help="External ROI polygon line color.")
    parser.add_argument("--line-width", type=int, default=4, help="External ROI polygon line width.")
    return parser.parse_args()


if __name__ == "__main__":
    parsed_args = parse_args()
    if parsed_args.single_slide:
        run_single_slide_compare(parsed_args)
    else:
        run_inference(parsed_args)
