import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .conch import get_tokenizer, tokenize


class CONCHPromptEncoder(nn.Module):
    """Encode text embeddings with the CONCH text tower."""

    def __init__(self, coca_model):
        super().__init__()
        coca_text_model = coca_model.text
        self.transformer = coca_text_model.transformer
        self.attn_mask = coca_text_model.attn_mask
        self.ln_final = coca_text_model.ln_final
        self.text_projection = coca_text_model.text_projection
        self.register_buffer("cls_emb", coca_text_model.cls_emb.detach().clone(), persistent=False)
        self.register_buffer("pad_id", torch.tensor(coca_text_model.pad_id, dtype=torch.long), persistent=False)

    def build_cls_mask(self, text, cast_dtype):
        cls_mask = (text != int(self.pad_id.item())).unsqueeze(1)
        cls_mask = F.pad(cls_mask, (1, 0, cls_mask.shape[2], 0), value=True)
        additive_mask = torch.empty(cls_mask.shape, dtype=cast_dtype, device=text.device)
        additive_mask.masked_fill_(cls_mask, 0.0)
        additive_mask.masked_fill_(~cls_mask, float("-inf"))
        additive_mask = torch.repeat_interleave(additive_mask, self.transformer.heads, 0)
        return additive_mask

    def _repeat(self, t, n):
        return t.reshape(1, 1, -1).repeat(n, 1, 1)

    def forward(self, prompt_embeddings, prompt_tokens):
        device = prompt_embeddings.device
        cast_dtype = self.transformer.get_cast_dtype()
        seq_len = prompt_embeddings.shape[1]

        x = prompt_embeddings.to(cast_dtype)
        prompt_tokens = prompt_tokens.to(device)
        attn_mask = self.attn_mask.to(device)

        if self.cls_emb is not None:
            seq_len += 1
            x = torch.cat([x, self._repeat(self.cls_emb, x.shape[0])], dim=1)
            cls_mask = self.build_cls_mask(prompt_tokens, cast_dtype)
            attn_mask = attn_mask[None, :seq_len, :seq_len] + cls_mask[:, :seq_len, :seq_len]

        x = x.permute(1, 0, 2)
        x = self.transformer(x, attn_mask=attn_mask)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x)

        pooled = x[torch.arange(x.shape[0], device=device), prompt_tokens.argmax(dim=-1)]

        if self.text_projection is not None:
            pooled = pooled @ self.text_projection
        return pooled


class QPMIL_VL(nn.Module):
    """Single-task prototype-guided ROI graph MIL for WSI classification."""

    def __init__(
        self,
        cfg,
        base_model,
        device,
        key=None,
        prompt=None,
        tunable_v=None,
        learnable_prototypes=None,
        base_learnable_prototypes=None,
        current_ensemble_classes=None,
        train_key_frequency=None,
        context_encoder=None,
        cross_attention=None,
    ):
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.dtype = getattr(base_model, "dtype", torch.float32)
        self.embed_dim = int(cfg.get("embed_dim", 512))
        self.current_sample_names = None

        prototype_num = int(cfg.get("prototype_num", cfg.get("roi_seed_top_k", 4)))
        prototype_init = torch.randn(prototype_num, self.embed_dim, dtype=self.dtype, device=device)
        prototype_init = F.normalize(prototype_init, dim=-1)
        self.learnable_prototypes = nn.Parameter(prototype_init)

        roi_hidden_dim = int(cfg.get("roi_growth_hidden_dim", self.embed_dim))
        self.region_growth_mlp = nn.Sequential(
            nn.Linear(self.embed_dim * 4, roi_hidden_dim),
            nn.GELU(),
            nn.Dropout(float(cfg.get("roi_growth_dropout", 0.1))),
            nn.Linear(roi_hidden_dim, 1),
        ).to(device=device, dtype=self.dtype)

        self.roi_attention = nn.Sequential(
            nn.Linear(self.embed_dim, max(roi_hidden_dim // 2, 1)),
            nn.GELU(),
            nn.Linear(max(roi_hidden_dim // 2, 1), 1),
        ).to(device=device, dtype=self.dtype)
        self.roi_norm = nn.LayerNorm(self.embed_dim).to(device=device, dtype=self.dtype)
        self.class_adapter = None
        self.region_graph_neighbor_cache = {}

        class_features = self._build_class_features(base_model, current_ensemble_classes)
        self.register_buffer("base_class_features", class_features, persistent=True)
        self.class_adapter = nn.Parameter(torch.zeros_like(class_features, dtype=self.dtype, device=device))

    def _timing_enabled(self):
        return bool(self.cfg.get("enable_timing_profile", False))

    def _sync_for_timing(self):
        if self._timing_enabled() and torch.cuda.is_available():
            torch.cuda.synchronize()

    def _timed_now(self):
        self._sync_for_timing()
        return time.perf_counter()

    def _build_class_features(self, base_model, current_ensemble_classes):
        if current_ensemble_classes is None:
            raise ValueError("current_ensemble_classes is required.")

        class_names = current_ensemble_classes["ensemble_classes"]
        class_counts = current_ensemble_classes["count"]
        prompts = [f"{name}." for name in class_names]

        tokenized = tokenize(get_tokenizer(), prompts)[:, :-1].to(self.device)
        with torch.no_grad():
            embeddings = base_model.text.token_embedding(tokenized).type(self.dtype)
            text_encoder = CONCHPromptEncoder(base_model).to(self.device)
            feature_matrix = text_encoder(embeddings, tokenized)
            feature_matrix = F.normalize(feature_matrix, dim=-1)

        class_features = []
        offset = 0
        for count in class_counts:
            count = int(count)
            class_features.append(feature_matrix[offset : offset + count].mean(dim=0))
            offset += count
        class_features = torch.stack(class_features, dim=0)
        return F.normalize(class_features, dim=-1).to(device=self.device, dtype=self.dtype)

    def _unwrap_cluster_item(self, cluster_item):
        if isinstance(cluster_item, (list, tuple)) and len(cluster_item) == 1:
            return cluster_item[0]
        return cluster_item

    def _unwrap_batched_value(self, value):
        if isinstance(value, (list, tuple)) and len(value) == 1:
            value = value[0]
        if isinstance(value, torch.Tensor) and value.dim() > 0 and value.size(0) == 1:
            value = value.squeeze(0)
        return value

    def _is_region_graph_v2(self, cluster_item):
        cluster_item = self._unwrap_cluster_item(cluster_item)
        if not isinstance(cluster_item, dict):
            return False
        graph_format = cluster_item.get("format", None)
        if isinstance(graph_format, (list, tuple)) and len(graph_format) == 1:
            graph_format = graph_format[0]
        return (
            graph_format == "region_graph_v2"
            and "patch_indices" in cluster_item
            and "region_sizes" in cluster_item
            and "edge_index" in cluster_item
        )

    def _edge_index_to_neighbors(self, edge_index, num_regions, cache_key=None):
        if cache_key is not None and cache_key in self.region_graph_neighbor_cache:
            return self.region_graph_neighbor_cache[cache_key]

        edge_index = torch.as_tensor(self._unwrap_batched_value(edge_index), dtype=torch.long).view(2, -1)
        neighbors = [set() for _ in range(num_regions)]
        for src, dst in zip(edge_index[0].tolist(), edge_index[1].tolist()):
            src = int(src)
            dst = int(dst)
            if 0 <= src < num_regions and 0 <= dst < num_regions and src != dst:
                neighbors[src].add(dst)
                neighbors[dst].add(src)
        neighbors = [tuple(sorted(item)) for item in neighbors]

        if cache_key is not None:
            max_cache_size = int(self.cfg.get("region_graph_neighbor_cache_size", 512))
            if max_cache_size > 0:
                if len(self.region_graph_neighbor_cache) >= max_cache_size:
                    self.region_graph_neighbor_cache.pop(next(iter(self.region_graph_neighbor_cache)), None)
                self.region_graph_neighbor_cache[cache_key] = neighbors
        return neighbors

    def _region_graph_to_tokens(self, cluster_item, x_norm, sample_key=None):
        if not self._is_region_graph_v2(cluster_item):
            raise ValueError("Expected cluster format region_graph_v2.")

        patch_indices = torch.as_tensor(
            self._unwrap_batched_value(cluster_item["patch_indices"]), dtype=torch.long
        )
        region_sizes = torch.as_tensor(
            self._unwrap_batched_value(cluster_item["region_sizes"]), dtype=torch.long
        )
        edge_index = self._unwrap_batched_value(cluster_item["edge_index"])
        region_cluster_ids = cluster_item.get("region_cluster_ids", None)
        if region_cluster_ids is not None:
            region_cluster_ids = torch.as_tensor(self._unwrap_batched_value(region_cluster_ids), dtype=torch.long)

        if patch_indices.numel() == 0 or region_sizes.numel() == 0:
            raise ValueError("Empty region graph.")

        valid_mask = (patch_indices >= 0) & (patch_indices < x_norm.size(0))
        if not bool(valid_mask.all()):
            bad_count = int((~valid_mask).sum().item())
            raise IndexError(
                f"region_graph_v2 contains {bad_count} patch indices outside feature range {x_norm.size(0)}."
            )

        num_regions = int(region_sizes.numel())
        if int(region_sizes.sum().item()) != int(patch_indices.numel()):
            raise ValueError("region_sizes.sum() must equal len(patch_indices).")

        patch_indices = patch_indices.to(device=x_norm.device, non_blocking=True)
        region_sizes_dev = region_sizes.to(device=x_norm.device, non_blocking=True)
        region_ids = torch.repeat_interleave(
            torch.arange(num_regions, dtype=torch.long, device=x_norm.device),
            region_sizes_dev,
        )

        region_tokens = x_norm.new_zeros((num_regions, x_norm.size(-1)))
        region_tokens.index_add_(0, region_ids, x_norm[patch_indices])
        region_tokens = region_tokens / region_sizes_dev.to(dtype=x_norm.dtype).unsqueeze(-1).clamp_min(1.0)
        region_tokens = F.normalize(region_tokens, dim=-1)

        neighbors = self._edge_index_to_neighbors(edge_index, num_regions, cache_key=sample_key)
        region_sizes = region_sizes.to(device=x_norm.device)
        return region_tokens, region_sizes, neighbors, region_cluster_ids

    def _select_seed_regions(self, region_tokens, region_sizes):
        prototypes = F.normalize(self.learnable_prototypes.to(dtype=region_tokens.dtype), dim=-1)
        temperature = max(float(self.cfg.get("prototype_attention_temperature", 0.2)), 1e-6)
        logits = prototypes @ region_tokens.t()
        attention = F.softmax(logits / temperature, dim=-1)
        region_scores = attention.mean(dim=0)
        size_prior_power = float(self.cfg.get("prototype_seed_size_prior_power", 0.0))
        if size_prior_power > 0:
            size_prior = torch.log1p(region_sizes.to(dtype=region_scores.dtype))
            size_prior = size_prior / size_prior.mean().clamp_min(1e-6)
            region_scores = region_scores * size_prior.clamp_min(1e-6).pow(size_prior_power)

        min_patches = int(self.cfg.get("prototype_seed_min_region_patches", 50))
        eligible_mask = region_sizes >= min_patches
        top_region_ratio = float(self.cfg.get("prototype_seed_top_region_ratio", 1.0))
        if 0.0 < top_region_ratio < 1.0 and region_sizes.numel() > 1:
            size_threshold = torch.quantile(region_sizes.float(), 1.0 - top_region_ratio)
            eligible_mask = eligible_mask & (region_sizes.float() >= size_threshold)
        requested_k = int(self.cfg.get("roi_seed_top_k", min(self.learnable_prototypes.size(0), 4)))

        eligible_count = int(eligible_mask.sum().detach().cpu().item())
        if eligible_count > 0:
            seed_k = min(requested_k, eligible_count)
            masked_scores = region_scores.masked_fill(~eligible_mask, float("-inf"))
            seed_scores, seed_indices = torch.topk(masked_scores, k=seed_k, largest=True, sorted=False)
        else:
            seed_k = min(requested_k, region_tokens.size(0))
            _, seed_indices = torch.topk(region_sizes, k=seed_k, largest=True, sorted=False)
            seed_scores = region_scores[seed_indices]

        return seed_indices, seed_scores, region_scores

    def _grow_roi_masks(self, region_tokens, neighbors, seed_indices):
        num_regions, embed_dim = region_tokens.shape
        grow_steps = int(self.cfg.get("roi_grow_steps", 2))
        grow_temperature = float(self.cfg.get("roi_grow_temperature", 1.0))
        frontier_threshold = float(self.cfg.get("roi_frontier_threshold", 0.5))
        max_frontier_size = int(self.cfg.get("roi_max_frontier_size", 128))
        masks = []

        for seed_idx in seed_indices.detach().cpu().tolist():
            seed_idx = int(seed_idx)
            if seed_idx < 0 or seed_idx >= num_regions:
                continue
            mask = torch.zeros(num_regions, device=region_tokens.device, dtype=region_tokens.dtype)
            mask[seed_idx] = 1.0
            active_nodes = {seed_idx}

            for _ in range(grow_steps):
                support_indices = torch.nonzero(mask.detach() > 1e-6, as_tuple=False).view(-1)
                support_weights = mask[support_indices].unsqueeze(-1)
                graph_token = (
                    support_weights * region_tokens[support_indices]
                ).sum(dim=0) / support_weights.sum().clamp_min(1e-6)

                frontier_nodes = set()
                for node_id in active_nodes:
                    if 0 <= node_id < len(neighbors):
                        frontier_nodes.update(neighbors[node_id])
                frontier_nodes.difference_update(active_nodes)
                frontier_nodes = {int(node_id) for node_id in frontier_nodes if 0 <= int(node_id) < num_regions}
                if not frontier_nodes:
                    break

                candidate_indices = torch.tensor(sorted(frontier_nodes), dtype=torch.long, device=region_tokens.device)
                if max_frontier_size > 0 and candidate_indices.numel() > max_frontier_size:
                    with torch.no_grad():
                        candidate_scores = F.normalize(region_tokens[candidate_indices], dim=-1) @ F.normalize(graph_token, dim=-1)
                        _, local_top = torch.topk(candidate_scores, k=max_frontier_size, largest=True, sorted=False)
                    candidate_indices = candidate_indices[local_top]

                candidate_tokens = region_tokens[candidate_indices]
                graph_token_expand = graph_token.unsqueeze(0).expand(candidate_tokens.size(0), embed_dim)
                grow_input = torch.cat(
                    [
                        graph_token_expand,
                        candidate_tokens,
                        torch.abs(graph_token_expand - candidate_tokens),
                        graph_token_expand * candidate_tokens,
                    ],
                    dim=-1,
                )
                join_prob = torch.sigmoid(self.region_growth_mlp(grow_input).squeeze(-1) / grow_temperature)
                grow_mask = join_prob.detach() >= frontier_threshold
                if not bool(grow_mask.any().item()):
                    break

                grow_indices = candidate_indices[grow_mask]
                grow_prob = join_prob[grow_mask]
                add_prob = torch.zeros_like(mask)
                add_prob[grow_indices] = grow_prob
                mask = 1.0 - (1.0 - mask) * (1.0 - add_prob)

                active_nodes.update(int(node_id) for node_id in grow_indices.detach().cpu().tolist())

            masks.append(mask)

        if not masks:
            fallback = torch.zeros((1, num_regions), device=region_tokens.device, dtype=region_tokens.dtype)
            fallback[0, 0] = 1.0
            return fallback
        return torch.stack(masks, dim=0)

    def _roi_regularizers(self, roi_masks):
        target_ratio = float(self.cfg.get("roi_size_target", 0.03))
        size_loss = F.relu(roi_masks.mean(dim=1) - target_ratio).mean()

        if roi_masks.size(0) <= 1:
            overlap_loss = roi_masks.sum() * 0.0
        else:
            norm_masks = roi_masks / roi_masks.sum(dim=1, keepdim=True).clamp_min(1e-6)
            overlap = norm_masks @ norm_masks.t()
            eye = torch.eye(overlap.size(0), dtype=torch.bool, device=overlap.device)
            overlap_loss = overlap.masked_select(~eye).mean()
        return size_loss, overlap_loss

    def _prototype_separation_loss(self):
        prototypes = F.normalize(self.learnable_prototypes, dim=-1)
        sim = prototypes @ prototypes.t()
        eye = torch.eye(sim.size(0), dtype=torch.bool, device=sim.device)
        return sim.masked_select(~eye).pow(2).mean()

    def _class_separation_loss(self, class_features):
        sim = class_features @ class_features.t()
        eye = torch.eye(sim.size(0), dtype=torch.bool, device=sim.device)
        return sim.masked_select(~eye).pow(2).mean()

    def _get_bag_features(self, x_list, clusters, sample_names=None):
        bag_features = []
        size_losses = []
        overlap_losses = []
        roi_debug_info = []

        for i, x in enumerate(x_list):
            sample_key = None
            if sample_names is not None and i < len(sample_names):
                sample_key = str(sample_names[i])

            cluster_item = self._unwrap_cluster_item(clusters[i])
            x = x.squeeze(0).to(device=self.device, dtype=self.dtype)
            x_norm = F.normalize(x, dim=-1)

            t0 = self._timed_now()
            region_tokens, region_sizes, neighbors, _ = self._region_graph_to_tokens(cluster_item, x_norm, sample_key)
            seed_indices, seed_scores, _ = self._select_seed_regions(region_tokens, region_sizes)
            roi_masks = self._grow_roi_masks(region_tokens, neighbors, seed_indices)
            roi_union = 1.0 - torch.prod(1.0 - roi_masks.clamp(0.0, 1.0), dim=0)
            roi_patch_counts = roi_masks.detach() @ region_sizes.float().detach()
            roi_patch_ratios = roi_patch_counts / region_sizes.float().sum().detach().clamp_min(1.0)
            seed_region_sizes = region_sizes[seed_indices].float().detach().clamp_min(1.0)
            roi_to_seed_patch_ratios = roi_patch_counts / seed_region_sizes[: roi_patch_counts.numel()]
            roi_extra_patch_counts = roi_patch_counts - seed_region_sizes[: roi_patch_counts.numel()]
            roi_threshold = float(self.cfg.get("roi_plot_mask_threshold", self.cfg.get("roi_frontier_threshold", 0.35)))
            roi_selected_region_counts = (roi_masks.detach() >= roi_threshold).sum(dim=1).float()
            roi_mean_mask_weights = roi_masks.detach().mean(dim=1)
            roi_tokens = roi_masks @ region_tokens / roi_masks.sum(dim=1, keepdim=True).clamp_min(1e-6)
            roi_tokens = self.roi_norm(roi_tokens)
            roi_logits = self.roi_attention(roi_tokens).squeeze(-1)
            if self.cfg.get("roi_fusion_use_seed_score", True):
                roi_logits = roi_logits + seed_scores[: roi_logits.numel()]
            fusion_temperature = float(self.cfg.get("roi_fusion_temperature", 0.5))
            fusion_weights = F.softmax(roi_logits / fusion_temperature, dim=0).unsqueeze(-1)
            selected_roi_index = int(torch.argmax(fusion_weights.squeeze(-1).detach()).cpu().item())
            roi_debug_info.append(
                {
                    "sample_name": sample_key,
                    "seed_indices": seed_indices.detach().cpu(),
                    "seed_scores": seed_scores.detach().cpu(),
                    "region_sizes": region_sizes.detach().cpu(),
                    "roi_masks": roi_masks.detach().cpu(),
                    "roi_union_mask": roi_union.detach().cpu(),
                    "roi_patch_counts": roi_patch_counts.detach().cpu(),
                    "roi_patch_ratios": roi_patch_ratios.detach().cpu(),
                    "roi_to_seed_patch_ratios": roi_to_seed_patch_ratios.detach().cpu(),
                    "roi_extra_patch_counts": roi_extra_patch_counts.detach().cpu(),
                    "roi_selected_region_counts": roi_selected_region_counts.detach().cpu(),
                    "roi_mean_mask_weights": roi_mean_mask_weights.detach().cpu(),
                    "roi_fusion_logits": roi_logits.detach().cpu(),
                    "roi_fusion_weights": fusion_weights.squeeze(-1).detach().cpu(),
                    "selected_roi_index": selected_roi_index,
                    "union_patch_count": float((roi_union.detach() * region_sizes.float().detach()).sum().cpu().item()),
                    "union_patch_ratio": float(
                        ((roi_union.detach() * region_sizes.float().detach()).sum() / region_sizes.float().sum().detach().clamp_min(1.0)).cpu().item()
                    ),
                    "num_regions": int(region_sizes.numel()),
                    "total_patches": int(region_sizes.sum().detach().cpu().item()),
                }
            )
            bag_feature = torch.sum(roi_tokens * fusion_weights, dim=0, keepdim=True)
            bag_features.append(bag_feature)

            size_loss, overlap_loss = self._roi_regularizers(roi_masks)
            size_losses.append(size_loss)
            overlap_losses.append(overlap_loss)

            if self._timing_enabled():
                elapsed = self._timed_now() - t0
                print(
                    f"[ROI Profile] sample={sample_key}, regions={region_tokens.size(0)}, "
                    f"seeds={seed_indices.numel()}, total={elapsed:.4f}s"
                )

        bag_features = F.normalize(torch.cat(bag_features, dim=0), dim=-1)
        self.roi_size_loss = torch.stack(size_losses).mean()
        self.roi_overlap_loss = torch.stack(overlap_losses).mean()
        self.roi_debug_info = roi_debug_info
        return bag_features.unsqueeze(1)

    def forward(self, x_list, coords=None, custer=None, is_eval=False):
        if custer is None:
            raise ValueError("cluster graph data is required.")

        sample_names = getattr(self, "current_sample_names", None)
        mini_batch = len(x_list)

        start = self._timed_now()
        bag_feature = self._get_bag_features(x_list, custer, sample_names=sample_names)
        end = self._timed_now()
        if self._timing_enabled():
            print(f"[Vision Profile] bag_feature={end - start:.4f}s")

        class_features = F.normalize(
            self.base_class_features + float(self.cfg.get("alpha", 0.5)) * self.class_adapter,
            dim=-1,
        )
        class_features = class_features.unsqueeze(0).expand(mini_batch, -1, -1)
        logit_scale = float(self.cfg.get("csm_logit_scale", 100.0))
        logits = logit_scale * (bag_feature * class_features).sum(dim=-1)

        if is_eval:
            return logits.float()

        loss_dict = {
            "prototype_separation_loss": self._prototype_separation_loss().float(),
            "class_separation_loss": self._class_separation_loss(class_features[0]).float(),
            "roi_size_loss": self.roi_size_loss.float(),
            "roi_overlap_loss": self.roi_overlap_loss.float(),
        }
        feature_dict = {
            "image": bag_feature.float().squeeze(1),
            "text": class_features.float(),
            "roi_debug": getattr(self, "roi_debug_info", []),
        }
        return logits.float(), loss_dict, feature_dict
