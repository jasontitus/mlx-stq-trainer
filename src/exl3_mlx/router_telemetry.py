"""Metal-independent recurrent MoE router-drift and expert-collapse telemetry.

Designed for boundary-cached recurrent/looped MoE training (`L0..20` cached, `L21..23` frozen prelude,
`L24..35` looped core) where pass `p >= 1` feeds `L35`'s output back into `L24` via `Entry_p`.
Keeping this module pure NumPy honors `exl3_mlx.__init__`'s Metal-independent startup/testing contract.
"""
from __future__ import annotations

import math

import numpy as np


def _sorted_route_i16(idx, w=None) -> np.ndarray:
    """Return CPU int16 [S, K] expert IDs ordered by descending combine weight `w` per token
    (so column 0 is always the highest-weighted expert while preserving the exact top-K set)."""
    idx_np = np.asarray(idx, dtype=np.int16)
    if idx_np.ndim != 2 or w is None or idx_np.shape[1] <= 1:
        return idx_np.copy()
    w_np = np.asarray(w, dtype=np.float32)
    order = np.argsort(-w_np, axis=-1, kind="stable")
    return np.take_along_axis(idx_np, order, axis=-1).astype(np.int16, copy=False)


def _norm_route_rows(layer_val) -> list[np.ndarray]:
    if isinstance(layer_val, (list, tuple)):
        return [np.asarray(x, dtype=np.int32) for x in layer_val]
    return [np.asarray(layer_val, dtype=np.int32)]


def _norm_weight_rows(layer_val) -> list[np.ndarray]:
    if isinstance(layer_val, (list, tuple)):
        return [np.asarray(x, dtype=np.float64) for x in layer_val]
    return [np.asarray(layer_val, dtype=np.float64)]


def _set_jaccard_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact per-token set Jaccard |A_t cap B_t| / |A_t cup B_t| for [N, K] integer expert-ID arrays.
    Vectorized O(N * K log K) sort + inclusion-exclusion; exact even if duplicate IDs appear."""
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError(f"route arrays must share 2-D shape, got {a.shape} vs {b.shape}")
    n, k = a.shape
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if k == 0:
        return np.ones(n, dtype=np.float64)
    sa = np.sort(a, axis=-1)
    sb = np.sort(b, axis=-1)
    ua = 1 + np.sum(sa[:, 1:] != sa[:, :-1], axis=-1)
    ub = 1 + np.sum(sb[:, 1:] != sb[:, :-1], axis=-1)
    sab = np.sort(np.concatenate([sa, sb], axis=-1), axis=-1)
    u_union = 1 + np.sum(sab[:, 1:] != sab[:, :-1], axis=-1)
    u_inter = np.maximum(ua + ub - u_union, 0)
    return u_inter.astype(np.float64) / np.maximum(u_union.astype(np.float64), 1.0)


def supervised_router_mask_from_objective(input_ids, obj: dict) -> np.ndarray:
    """Boolean mask [S] (S = len(input_ids) - 1) selecting causal hidden/router positions that predict
    supervised assistant tokens (`ce_w > 0` on `sup` rows) or KL-anchored positions (`rel` on `ret` rows).
    Hidden state position `ls - 1 + j` predicts target `input_ids[ls + j]`."""
    seq_len = max(0, len(input_ids) - 1)
    mask_out = np.zeros(seq_len, dtype=bool)
    if seq_len == 0:
        return mask_out
    ls = int(obj["ls"])
    if obj["sup"]:
        rel_active = np.flatnonzero(np.asarray(obj["ce_w"], dtype=np.float32) > 0.0)
    else:
        rel_active = np.asarray(obj["rel"], dtype=np.int64)
    if rel_active.size == 0:
        rel_active = np.arange(int(obj["n"]), dtype=np.int64)
    hid_pos = rel_active + (ls - 1)
    hid_pos = hid_pos[(hid_pos >= 0) & (hid_pos < seq_len)]
    mask_out[hid_pos] = True
    return mask_out


def router_pass_stats(
    p0_routes: dict,
    pass_routes: dict,
    pass_weights: dict | None = None,
    *,
    token_masks: list[np.ndarray | None] | None = None,
    n_experts: int = 256,
) -> dict:
    """Compute recurrent MoE router-drift and expert-collapse diagnostics across passes p >= 1 vs pass 0.

    Catches two distinct failure modes above the cached L20 boundary:
      1. Pass-to-pass router drift: `jaccard_vs_p0`, `min_layer_jaccard_vs_p0`, `jaccard_vs_prev`, `top1_vs_p0`
         measured over supervised / KL-anchored token positions (`token_masks`), avoiding prompt-prefix dilution.
      2. Expert collapse: BOTH within-token combine-weight concentration (`weight_entropy_norm`, invariant to
         `routed_scaling_factor != 1`) AND cross-token marginal expert-load collapse (`load_entropy_norm`,
         `max_expert_share`, `top_k_expert_share`, `mean_active_experts`, `min_active_experts`), convicting
         batch-wide collapse onto a fixed K-expert subset even when within-token weights remain uniform 1/K.
    """
    if not p0_routes or not pass_routes:
        return {}
    core_layers = sorted(int(L) for L in p0_routes.keys())
    if not core_layers:
        return {}
    p0_by_l = {L: _norm_route_rows(p0_routes[L]) for L in core_layers}
    n_rows = len(p0_by_l[core_layers[0]])
    masks = None
    if token_masks is not None:
        if len(token_masks) != n_rows:
            raise ValueError(f"token_masks length {len(token_masks)} != batch rows {n_rows}")
        masks = [None if m is None else np.asarray(m, dtype=bool) for m in token_masks]

    out = {}
    sorted_passes = sorted(int(p) for p in pass_routes.keys() if int(p) >= 1)
    prev_p_by_l = None
    for p in sorted_passes:
        pr_map = pass_routes[p]
        pw_map = (pass_weights or {}).get(p) if pass_weights else None
        layers_here = [L for L in core_layers if L in pr_map]
        if not layers_here:
            continue
        j_p0_per_l, j_prev_per_l, top1_per_l = {}, {}, {}
        went_per_l, lent_per_l, max_sh_per_l, topk_sh_per_l, act_exp_per_l = {}, {}, {}, {}, {}
        cur_p_by_l = {}
        active_tokens = 0
        for L in layers_here:
            r0_list = p0_by_l[L]
            rp_list = _norm_route_rows(pr_map[L])
            wp_list = _norm_weight_rows(pw_map[L]) if (pw_map is not None and L in pw_map) else None
            if len(rp_list) != n_rows:
                raise ValueError(f"pass {p} layer {L} row count {len(rp_list)} != {n_rows}")
            if wp_list is not None and len(wp_list) != n_rows:
                raise ValueError(f"pass {p} layer {L} weight row count {len(wp_list)} != {n_rows}")
            a0_parts, ap_parts, wp_parts, prev_parts = [], [], [], []
            for r_idx in range(n_rows):
                a0 = r0_list[r_idx]
                ap = rp_list[r_idx]
                if a0.shape != ap.shape:
                    raise ValueError(f"pass {p} layer {L} row {r_idx} shape {ap.shape} != p0 {a0.shape}")
                wp = wp_list[r_idx] if wp_list is not None else None
                if wp is not None and wp.shape != ap.shape:
                    raise ValueError(f"pass {p} layer {L} row {r_idx} weight shape {wp.shape} != route {ap.shape}")
                m = masks[r_idx] if masks is not None else None
                if m is not None:
                    if m.shape != (a0.shape[0],):
                        raise ValueError(f"token_masks[{r_idx}] shape {m.shape} != ({a0.shape[0]},)")
                    if np.any(m):
                        a0 = a0[m]
                        ap = ap[m]
                        if wp is not None:
                            wp = wp[m]
                        if prev_p_by_l is not None and L in prev_p_by_l:
                            prev_parts.append(prev_p_by_l[L][r_idx][m])
                    else:
                        continue
                elif prev_p_by_l is not None and L in prev_p_by_l:
                    prev_parts.append(prev_p_by_l[L][r_idx])
                if a0.shape[0] > 0:
                    a0_parts.append(a0)
                    ap_parts.append(ap)
                    if wp is not None:
                        wp_parts.append(wp)
            cur_p_by_l[L] = rp_list
            if not a0_parts:
                a0_cat = np.concatenate(r0_list, axis=0)
                ap_cat = np.concatenate(rp_list, axis=0)
                wp_cat = np.concatenate(wp_list, axis=0) if wp_list is not None else None
                prev_cat = (
                    np.concatenate(prev_p_by_l[L], axis=0)
                    if (prev_p_by_l is not None and L in prev_p_by_l)
                    else None
                )
            else:
                a0_cat = np.concatenate(a0_parts, axis=0)
                ap_cat = np.concatenate(ap_parts, axis=0)
                wp_cat = np.concatenate(wp_parts, axis=0) if (wp_list is not None and wp_parts) else None
                prev_cat = np.concatenate(prev_parts, axis=0) if prev_parts else None
            n_tok, k_top = ap_cat.shape
            if n_tok == 0 or k_top == 0:
                continue
            active_tokens = max(active_tokens, int(n_tok))
            j_p0 = _set_jaccard_rows(a0_cat, ap_cat)
            j_p0_per_l[L] = float(np.mean(j_p0))
            if prev_cat is not None and prev_cat.shape == ap_cat.shape:
                j_prev_per_l[L] = float(np.mean(_set_jaccard_rows(prev_cat, ap_cat)))

            if wp_cat is not None:
                top1_p = ap_cat[np.arange(n_tok), np.argmax(wp_cat, axis=-1)]
                w_pos = np.maximum(wp_cat, 0.0)
                w_sum = np.sum(w_pos, axis=-1, keepdims=True)
                p_tok = np.where(w_sum > 1e-12, w_pos / np.maximum(w_sum, 1e-12), 1.0 / k_top)
            else:
                top1_p = ap_cat[:, 0]
                p_tok = np.full((n_tok, k_top), 1.0 / k_top, dtype=np.float64)
            top1_per_l[L] = float(np.mean(top1_p == a0_cat[:, 0]))

            if k_top <= 1:
                went_per_l[L] = 1.0
            else:
                h_tok = -np.sum(np.where(p_tok > 1e-15, p_tok * np.log(np.maximum(p_tok, 1e-15)), 0.0), axis=-1)
                went_per_l[L] = float(np.clip(np.mean(h_tok) / math.log(k_top), 0.0, 1.0))

            if np.any(ap_cat < 0):
                raise ValueError(f"pass {p} layer {L} contains negative expert ID: min={int(ap_cat.min())}")
            e_dim = max(int(n_experts), int(ap_cat.max()) + 1)
            counts = np.bincount(ap_cat.ravel(), weights=p_tok.ravel(), minlength=e_dim).astype(np.float64)
            tot_mass = float(counts.sum())
            marginal = counts / max(tot_mass, 1e-12)
            act_exp_per_l[L] = int(np.count_nonzero(counts > 1e-12))
            max_sh_per_l[L] = float(marginal.max()) if e_dim > 0 else 1.0
            topk_sh_per_l[L] = float(np.sort(marginal)[-min(k_top, e_dim):].sum()) if e_dim > 0 else 1.0
            max_support = min(e_dim, max(2, n_tok * k_top))
            if e_dim <= 1 or max_support <= 1:
                lent_per_l[L] = 1.0
            else:
                h_load = -float(np.sum(np.where(marginal > 1e-15, marginal * np.log(np.maximum(marginal, 1e-15)), 0.0)))
                lent_per_l[L] = float(np.clip(h_load / math.log(max_support), 0.0, 1.0))

        prev_p_by_l = cur_p_by_l
        if not j_p0_per_l:
            continue
        min_j_l = min(j_p0_per_l, key=j_p0_per_l.get)
        min_le_l = min(lent_per_l, key=lent_per_l.get)
        p_rec = {
            "tokens": active_tokens,
            "jaccard_vs_p0": float(np.mean(list(j_p0_per_l.values()))),
            "min_layer_jaccard_vs_p0": float(j_p0_per_l[min_j_l]),
            "min_jaccard_layer": int(min_j_l),
            "top1_vs_p0": float(np.mean(list(top1_per_l.values()))),
            "weight_entropy_norm": float(np.mean(list(went_per_l.values()))),
            "load_entropy_norm": float(np.mean(list(lent_per_l.values()))),
            "min_layer_load_entropy_norm": float(lent_per_l[min_le_l]),
            "min_load_entropy_layer": int(min_le_l),
            "max_expert_share": float(np.max(list(max_sh_per_l.values()))),
            "top_k_expert_share": float(np.mean(list(topk_sh_per_l.values()))),
            "mean_active_experts": float(np.mean(list(act_exp_per_l.values()))),
            "min_active_experts": int(np.min(list(act_exp_per_l.values()))),
        }
        if j_prev_per_l:
            p_rec["jaccard_vs_prev"] = float(np.mean(list(j_prev_per_l.values())))
        out[f"p{p}"] = p_rec
    return out


def pool_router_traces(traces: list, n_experts: int = 256) -> dict:
    """Aggregate per-row `(p0_i, pr_i, pw_i, rmask_i)` across micro-batches, safely handling steps where
    different micro-batches sampled different depths (e.g. T=2 and T=3 in the same optimizer step)."""
    if not traces:
        return {}
    core_layers = sorted(int(L) for L in traces[0][0].keys())
    if not core_layers:
        return {}
    all_passes = sorted({int(p) for _, pr_i, _, _ in traces for p in pr_i.keys() if int(p) >= 1})
    pooled = {}
    for p in all_passes:
        sub = [t for t in traces if p in t[1]]
        if not sub:
            continue
        p0_sub = {L: [t[0][L] for t in sub] for L in core_layers}
        has_prev = p >= 2 and all((p - 1) in t[1] for t in sub)
        pr_sub = {}
        pw_sub = {}
        if has_prev:
            pr_sub[p - 1] = {L: [t[1][p - 1][L] for t in sub] for L in core_layers}
            if all((p - 1) in t[2] for t in sub):
                pw_sub[p - 1] = {L: [t[2][p - 1][L] for t in sub] for L in core_layers}
        pr_sub[p] = {L: [t[1][p][L] for t in sub] for L in core_layers}
        if all(p in t[2] for t in sub):
            pw_sub[p] = {L: [t[2][p][L] for t in sub] for L in core_layers}
        masks_sub = [t[3] for t in sub]
        st = router_pass_stats(p0_sub, pr_sub, pw_sub or None, token_masks=masks_sub, n_experts=n_experts)
        if f"p{p}" in st:
            pooled[f"p{p}"] = st[f"p{p}"]
    return pooled


def router_drift_warnings(
    router_stats: dict,
    *,
    min_jaccard_vs_p0: float = 0.25,
    min_load_entropy_norm: float = 0.35,
    min_weight_entropy_norm: float = 0.20,
) -> list[str]:
    """Return human- and machine-readable warnings when recurrent passes exhibit severe router drift or collapse."""
    warns = []
    for pkey in sorted(router_stats.keys()):
        st = router_stats[pkey]
        if float(min_jaccard_vs_p0) > 0.0 and st["jaccard_vs_p0"] < float(min_jaccard_vs_p0):
            warns.append(
                f"{pkey}:router_drift_low_jaccard(mean={st['jaccard_vs_p0']:.3f}<{min_jaccard_vs_p0:.3f},"
                f"min_L{st['min_jaccard_layer']}={st['min_layer_jaccard_vs_p0']:.3f})"
            )
        if float(min_load_entropy_norm) > 0.0 and st["load_entropy_norm"] < float(min_load_entropy_norm):
            warns.append(
                f"{pkey}:expert_load_collapse(load_H={st['load_entropy_norm']:.3f}<{min_load_entropy_norm:.3f},"
                f"topK_share={st['top_k_expert_share']:.3f},min_active={st['min_active_experts']})"
            )
        if float(min_weight_entropy_norm) > 0.0 and st["weight_entropy_norm"] < float(min_weight_entropy_norm):
            warns.append(
                f"{pkey}:expert_weight_collapse(weight_H={st['weight_entropy_norm']:.3f}<{min_weight_entropy_norm:.3f})"
            )
    return warns
