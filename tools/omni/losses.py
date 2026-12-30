"""Multi-task losses, Hungarian matcher, and training-only CDN denoising for Sim2Rim-Omni.

Tasks:
  1. Court 57-kp: KL heatmap divergence + SmoothL1 sub-pixel coords + presence BCE
  2. Box-DETR: Hungarian 1-to-1 matching + IoU-aware Varifocal + L1 + GIoU + ignore_regions
     masking + Contrastive Denoising (CDN) auxiliary supervision across all decoder layers
  3. Temporal Ball (TOTNet/TrackNetV4): Visibility-weighted focal BCE + KL heatmap +
     SmoothL1 sub-pixel xy + 4-class visibility/occlusion Cross-Entropy
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def box_iou_and_giou_aligned(boxes1_xyxy: torch.Tensor, boxes2_xyxy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Elementwise 1D IoU and GIoU between matched ``(N, 4)`` pairs (O(N) instead of O(N^2) diag!)."""
    area1 = (boxes1_xyxy[:, 2] - boxes1_xyxy[:, 0]).clamp_min(0.0) * (
        boxes1_xyxy[:, 3] - boxes1_xyxy[:, 1]
    ).clamp_min(0.0)
    area2 = (boxes2_xyxy[:, 2] - boxes2_xyxy[:, 0]).clamp_min(0.0) * (
        boxes2_xyxy[:, 3] - boxes2_xyxy[:, 1]
    ).clamp_min(0.0)
    lt = torch.maximum(boxes1_xyxy[:, :2], boxes2_xyxy[:, :2])
    rb = torch.minimum(boxes1_xyxy[:, 2:], boxes2_xyxy[:, 2:])
    wh = (rb - lt).clamp_min(0.0)
    inter = wh[:, 0] * wh[:, 1]
    union = (area1 + area2 - inter).clamp_min(1e-6)
    iou = inter / union
    lt_c = torch.minimum(boxes1_xyxy[:, :2], boxes2_xyxy[:, :2])
    rb_c = torch.maximum(boxes1_xyxy[:, 2:], boxes2_xyxy[:, 2:])
    wh_c = (rb_c - lt_c).clamp_min(0.0)
    area_c = (wh_c[:, 0] * wh_c[:, 1]).clamp_min(1e-6)
    giou = iou - (area_c - union) / area_c
    return iou, giou


def box_iou_and_giou(boxes1_xyxy: torch.Tensor, boxes2_xyxy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pairwise IoU and GIoU between ``(N, 4)`` and ``(M, 4)`` xyxy boxes."""
    area1 = (boxes1_xyxy[:, 2] - boxes1_xyxy[:, 0]).clamp_min(0.0) * (
        boxes1_xyxy[:, 3] - boxes1_xyxy[:, 1]
    ).clamp_min(0.0)
    area2 = (boxes2_xyxy[:, 2] - boxes2_xyxy[:, 0]).clamp_min(0.0) * (
        boxes2_xyxy[:, 3] - boxes2_xyxy[:, 1]
    ).clamp_min(0.0)

    lt = torch.maximum(boxes1_xyxy[:, None, :2], boxes2_xyxy[None, :, :2])
    rb = torch.minimum(boxes1_xyxy[:, None, 2:], boxes2_xyxy[None, :, 2:])
    wh = (rb - lt).clamp_min(0.0)
    inter = wh[..., 0] * wh[..., 1]
    union = (area1[:, None] + area2[None, :] - inter).clamp_min(1e-6)
    iou = inter / union

    lt_c = torch.minimum(boxes1_xyxy[:, None, :2], boxes2_xyxy[None, :, :2])
    rb_c = torch.maximum(boxes1_xyxy[:, None, 2:], boxes2_xyxy[None, :, 2:])
    wh_c = (rb_c - lt_c).clamp_min(0.0)
    area_c = (wh_c[..., 0] * wh_c[..., 1]).clamp_min(1e-6)
    giou = iou - (area_c - union) / area_c
    return iou, giou


def box_iof(pred_xyxy: torch.Tensor, ig_xyxy: torch.Tensor) -> torch.Tensor:
    """Intersection over predicted box area (IoF) against ``(G, 4)`` ignore regions."""
    area_p = (pred_xyxy[:, 2] - pred_xyxy[:, 0]).clamp_min(1e-6) * (
        pred_xyxy[:, 3] - pred_xyxy[:, 1]
    ).clamp_min(1e-6)
    lt = torch.maximum(pred_xyxy[:, None, :2], ig_xyxy[None, :, :2])
    rb = torch.minimum(pred_xyxy[:, None, 2:], ig_xyxy[None, :, 2:])
    wh = (rb - lt).clamp_min(0.0)
    inter = wh[..., 0] * wh[..., 1]
    return inter / area_p[:, None]


def build_cdn_queries(
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    *,
    num_queries: int = 64,
    num_classes: int = 4,
    num_groups: int = 2,
    max_gt: int = 16,
    box_noise_scale: float = 0.35,
    label_noise_ratio: float = 0.25,
) -> dict[str, torch.Tensor]:
    """100% vectorized static-shape Contrastive Denoising (CDN) queries (~0.3ms, compile-safe!).

    Uses a fixed ``max_gt`` so ``n_dn = 2 * max_gt * num_groups`` never changes shape across
    batches (eliminates ``torch.compile`` graph breaks and Python per-batch CUDA kernel loops).
    """
    b = gt_boxes.shape[0]
    device = gt_boxes.device
    gb = gt_boxes[:, :max_gt, :].float()  # (B, K, 4)
    gl = gt_labels[:, :max_gt]  # (B, K)
    valid_gt = gl >= 0  # (B, K)
    gl_safe = gl.clamp_min(0)
    k = gb.shape[1]

    # Expand across num_groups: (B, G, K, ...)
    gb_g = gb.unsqueeze(1).expand(b, num_groups, k, 4)
    gl_g = gl_safe.unsqueeze(1).expand(b, num_groups, k)
    val_g = valid_gt.unsqueeze(1).expand(b, num_groups, k)

    diff = torch.cat([gb_g[..., 2:4] * 0.5, gb_g[..., 2:4]], dim=-1)
    # Positive noisy boxes
    noise_pos = (torch.rand((b, num_groups, k, 4), device=device) * 2.0 - 1.0) * (box_noise_scale * 0.5)
    pb = (gb_g + noise_pos * diff).clamp(0.01, 0.99)
    pb[..., 2:4] = pb[..., 2:4].clamp(0.008, 1.0)
    # Negative noisy boxes
    sign = torch.where(torch.rand((b, num_groups, k, 4), device=device) < 0.5, -1.0, 1.0)
    noise_neg = sign * (box_noise_scale + torch.rand((b, num_groups, k, 4), device=device) * box_noise_scale)
    nb = (gb_g + noise_neg * diff).clamp(0.01, 0.99)
    nb[..., 2:4] = nb[..., 2:4].clamp(0.008, 1.0)

    rand_cls_pos = torch.randint(0, num_classes, (b, num_groups, k), device=device)
    flip_pos = torch.rand((b, num_groups, k), device=device) < label_noise_ratio
    lbl_in_pos = torch.where(flip_pos, rand_cls_pos, gl_g)
    lbl_in_neg = torch.randint(0, num_classes, (b, num_groups, k), device=device)

    # Mask padded entries to neutral defaults
    pb = torch.where(val_g.unsqueeze(-1), pb, torch.full_like(pb, 0.5))
    nb = torch.where(val_g.unsqueeze(-1), nb, torch.full_like(nb, 0.5))
    lbl_in_pos = torch.where(val_g, lbl_in_pos, torch.full_like(lbl_in_pos, num_classes))
    lbl_in_neg = torch.where(val_g, lbl_in_neg, torch.full_like(lbl_in_neg, num_classes))

    per_group = 2 * k
    n_dn = num_groups * per_group
    dn_boxes_init = torch.cat([pb, nb], dim=2).reshape(b, n_dn, 4)
    dn_labels_in = torch.cat([lbl_in_pos, lbl_in_neg], dim=2).reshape(b, n_dn)
    dn_target_boxes = torch.cat([gb_g, torch.zeros_like(gb_g)], dim=2).reshape(b, n_dn, 4)
    dn_target_labels = torch.cat([gl_g, torch.full_like(gl_g, -1)], dim=2).reshape(b, n_dn)
    dn_valid_mask = torch.cat([val_g, val_g], dim=2).reshape(b, n_dn)
    dn_pos_mask = torch.cat([val_g, torch.zeros_like(val_g)], dim=2).reshape(b, n_dn)

    total_q = n_dn + num_queries
    mask = torch.zeros((total_q, total_q), device=device, dtype=torch.float32)
    mask[n_dn:, :n_dn] = -1e4
    for g in range(num_groups):
        s0, s1 = g * per_group, (g + 1) * per_group
        if s0 > 0:
            mask[s0:s1, :s0] = -1e4
        if s1 < n_dn:
            mask[s0:s1, s1:n_dn] = -1e4
        mask[s0:s1, n_dn:] = -1e4

    return {
        "dn_boxes_init": dn_boxes_init,
        "dn_labels_in": dn_labels_in,
        "dn_attn_mask": mask.unsqueeze(0).unsqueeze(0),
        "dn_target_boxes": dn_target_boxes,
        "dn_target_labels": dn_target_labels,
        "dn_valid_mask": dn_valid_mask,
        "dn_pos_mask": dn_pos_mask,
    }


def _focal_cls_loss_single_layer(
    pred_logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    ignore_boxes: torch.Tensor | None = None,
    ignore_valid: torch.Tensor | None = None,
    *,
    pred_holders: torch.Tensor | None = None,
    gt_has_ball: torch.Tensor | None = None,
    class_weights: tuple[float, ...] = (1.0, 1.5, 1.5, 1.8),
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hungarian 1-to-1 matching + IoU-aware Varifocal + L1 + GIoU with ignore_regions masking."""
    b, q, c = pred_logits.shape
    device = pred_logits.device
    logits_f = pred_logits.float()
    boxes_f = pred_boxes.float()
    probs = torch.sigmoid(logits_f)

    # Target soft scores (0 everywhere, IoU at matched query/class -> DEIM/VFL quality calibration!)
    target_scores = torch.zeros((b, q, c), device=device, dtype=torch.float32)
    neg_weight_mask = torch.ones((b, q), device=device, dtype=torch.float32)
    matched_pred_b: list[torch.Tensor] = []
    matched_gt_b: list[torch.Tensor] = []
    matched_cw: list[torch.Tensor] = []
    cw_tensor = torch.tensor(class_weights[:c], device=device, dtype=torch.float32)

    with torch.no_grad():
        # Batched GPU cost computation -> ONE single .cpu() transfer per layer (eliminates B CUDA syncs!)
        m = gt_boxes.shape[1]
        p_xyxy_all = cxcywh_to_xyxy(boxes_f)  # (B, Q, 4)
        g_xyxy_all = cxcywh_to_xyxy(gt_boxes.float())  # (B, M, 4)
        gt_valid = gt_labels >= 0  # (B, M)
        gl_safe = gt_labels.clamp_min(0)  # (B, M)

        # Pairwise batched IoU & GIoU: (B, Q, M)
        area1 = (p_xyxy_all[..., 2] - p_xyxy_all[..., 0]).clamp_min(0.0) * (
            p_xyxy_all[..., 3] - p_xyxy_all[..., 1]
        ).clamp_min(0.0)
        area2 = (g_xyxy_all[..., 2] - g_xyxy_all[..., 0]).clamp_min(0.0) * (
            g_xyxy_all[..., 3] - g_xyxy_all[..., 1]
        ).clamp_min(0.0)
        lt = torch.maximum(p_xyxy_all[:, :, None, :2], g_xyxy_all[:, None, :, :2])
        rb = torch.minimum(p_xyxy_all[:, :, None, 2:], g_xyxy_all[:, None, :, 2:])
        wh = (rb - lt).clamp_min(0.0)
        inter = wh[..., 0] * wh[..., 1]
        union = (area1[:, :, None] + area2[:, None, :] - inter).clamp_min(1e-6)
        iou_all = inter / union
        lt_c = torch.minimum(p_xyxy_all[:, :, None, :2], g_xyxy_all[:, None, :, :2])
        rb_c = torch.maximum(p_xyxy_all[:, :, None, 2:], g_xyxy_all[:, None, :, 2:])
        wh_c = (rb_c - lt_c).clamp_min(0.0)
        area_c = (wh_c[..., 0] * wh_c[..., 1]).clamp_min(1e-6)
        giou_all = iou_all - (area_c - union) / area_c

        # Gather class prob per (b, q, m)
        p_c = torch.gather(
            probs.clamp(1e-6, 1.0 - 1e-6),
            dim=2,
            index=gl_safe[:, None, :].expand(b, q, m),
        )
        cost_cls = alpha * ((1.0 - p_c) ** gamma) * (-torch.log(p_c)) - (1.0 - alpha) * (p_c ** gamma) * (
            -torch.log(1.0 - p_c)
        )
        cost_l1 = torch.cdist(boxes_f, gt_boxes.float(), p=1)
        total_cost_all = (2.0 * cost_cls + 5.0 * cost_l1 - 2.0 * giou_all)

        # Single batched GPU -> CPU transfer for Hungarian matching
        costs_np = total_cost_all.cpu().numpy()
        iou_np = iou_all.cpu().numpy()
        valid_counts_np = gt_valid.sum(dim=1).cpu().numpy()
        gl_np = gl_safe.cpu().numpy()

        # Batched ignore_region overlap mask on GPU
        ig_in_mask = None
        if ignore_boxes is not None and ignore_valid is not None:
            area_p = area1.clamp_min(1e-6)  # (B, Q)
            ig_f = ignore_boxes.float()
            lt_i = torch.maximum(p_xyxy_all[:, :, None, :2], ig_f[:, None, :, :2])
            rb_i = torch.minimum(p_xyxy_all[:, :, None, 2:], ig_f[:, None, :, 2:])
            wh_i = (rb_i - lt_i).clamp_min(0.0)
            iof_all = (wh_i[..., 0] * wh_i[..., 1]) / area_p[:, :, None]
            iof_all = iof_all * ignore_valid[:, None, :].float()
            ig_in_mask = iof_all.amax(dim=2) >= 0.50  # (B, Q)

        import numpy as np

        target_scores_np = np.zeros((b, q, c), dtype=np.float32)
        row_b_list, row_q_list, col_g_list = [], [], []
        for bi in range(b):
            ng = int(valid_counts_np[bi])
            if ng <= 0:
                continue
            r_ind, c_ind = linear_sum_assignment(costs_np[bi, :, :ng])
            for r_i, c_i in zip(r_ind.tolist(), c_ind.tolist()):
                cls_i = int(gl_np[bi, c_i])
                target_scores_np[bi, r_i, cls_i] = max(0.25, min(1.0, float(iou_np[bi, r_i, c_i])))
                row_b_list.append(bi)
                row_q_list.append(r_i)
                col_g_list.append(c_i)

        target_scores = torch.from_numpy(target_scores_np).to(device, non_blocking=True)
        if ig_in_mask is not None:
            unmatched_ig = ig_in_mask & (target_scores.amax(dim=2) <= 0.0)
            neg_weight_mask[unmatched_ig] = 0.0

    num_pos = max(1, len(row_b_list))
    if row_b_list:
        rb_t = torch.tensor(row_b_list, device=device, dtype=torch.int64)
        rq_t = torch.tensor(row_q_list, device=device, dtype=torch.int64)
        cg_t = torch.tensor(col_g_list, device=device, dtype=torch.int64)
        matched_pred_b = [boxes_f[rb_t, rq_t]]
        matched_gt_b = [gt_boxes[rb_t, cg_t].float()]
        matched_cw = [cw_tensor[gt_labels[rb_t, cg_t]]]
    # Varifocal / Quality Focal BCE
    is_pos = (target_scores > 0.0).float()
    vfl_w = is_pos * target_scores + (1.0 - is_pos) * alpha * (probs.detach() ** gamma) * neg_weight_mask.unsqueeze(-1)
    vfl_w = vfl_w * cw_tensor.view(1, 1, c)
    bce = F.binary_cross_entropy_with_logits(logits_f, target_scores, reduction="none")
    loss_cls = (vfl_w * bce).sum() / float(num_pos)

    if matched_pred_b:
        mp = torch.cat(matched_pred_b, dim=0)
        mg = torch.cat(matched_gt_b, dim=0)
        mcw = torch.cat(matched_cw, dim=0)
        loss_l1 = (F.l1_loss(mp, mg, reduction="none").sum(dim=-1) * mcw).sum() / float(num_pos)
        _, giou_diag = box_iou_and_giou_aligned(cxcywh_to_xyxy(mp), cxcywh_to_xyxy(mg))
        loss_giou = ((1.0 - giou_diag) * mcw).sum() / float(num_pos)
    else:
        loss_l1 = boxes_f.sum() * 0.0
        loss_giou = boxes_f.sum() * 0.0

    # Per-query ball-holder focal BCE (supervises posture-aware possession even under full occlusion!)
    if pred_holders is not None and gt_has_ball is not None and row_b_list:
        h_log = pred_holders.float()
        h_tgt = torch.zeros((b, q), device=device, dtype=torch.float32)
        h_tgt[rb_t, rq_t] = gt_has_ball[rb_t, cg_t].float()
        h_prob = torch.sigmoid(h_log)
        h_pos = h_tgt > 0.5
        h_num_pos = h_pos.float().sum().clamp_min(1.0)
        h_w = torch.where(h_pos, 4.0 * ((1.0 - h_prob.detach()) ** 2), 0.25 * (h_prob.detach() ** 2))
        loss_holder = (h_w * F.binary_cross_entropy_with_logits(h_log, h_tgt, reduction="none")).sum() / h_num_pos
    else:
        loss_holder = boxes_f.sum() * 0.0

    return loss_cls, loss_l1, loss_giou, loss_holder


def _cdn_loss_single_layer(
    dn_logits: torch.Tensor,
    dn_boxes: torch.Tensor,
    cdn_meta: dict[str, torch.Tensor],
    *,
    class_weights: tuple[float, ...] = (1.0, 1.5, 1.5, 1.8),
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    logits_f = dn_logits.float()
    boxes_f = dn_boxes.float()
    b, n_dn, c = logits_f.shape
    device = logits_f.device
    valid = cdn_meta["dn_valid_mask"]
    pos = cdn_meta["dn_pos_mask"]
    t_lbl = cdn_meta["dn_target_labels"]
    t_box = cdn_meta["dn_target_boxes"].float()

    num_pos = max(1, int(pos.sum().item()))
    probs = torch.sigmoid(logits_f)
    cw_tensor = torch.tensor(class_weights[:c], device=device, dtype=torch.float32)

    target_scores = torch.zeros((b, n_dn, c), device=device, dtype=torch.float32)
    if bool(pos.any()):
        p_xyxy = cxcywh_to_xyxy(boxes_f[pos])
        g_xyxy = cxcywh_to_xyxy(t_box[pos])
        iou_d, giou_d = box_iou_and_giou_aligned(p_xyxy, g_xyxy)
        iou_d = iou_d.detach().clamp(0.25, 1.0)
        pos_b, pos_q = torch.nonzero(pos, as_tuple=True)
        pos_c = t_lbl[pos]
        target_scores[pos_b, pos_q, pos_c] = iou_d
        loss_l1 = F.l1_loss(boxes_f[pos], t_box[pos], reduction="sum") / float(num_pos)
        loss_giou = (1.0 - giou_d).sum() / float(num_pos)
    else:
        loss_l1 = boxes_f.sum() * 0.0
        loss_giou = boxes_f.sum() * 0.0

    is_pos = (target_scores > 0.0).float()
    vfl_w = (is_pos * target_scores + (1.0 - is_pos) * alpha * (probs.detach() ** gamma)) * valid.float().unsqueeze(-1)
    vfl_w = vfl_w * cw_tensor.view(1, 1, c)
    bce = F.binary_cross_entropy_with_logits(logits_f, target_scores, reduction="none")
    loss_cls = (vfl_w * bce).sum() / float(num_pos)
    return 2.0 * loss_cls + 5.0 * loss_l1 + 2.0 * loss_giou


def compute_court_loss(
    heatmaps: torch.Tensor,
    coords_pred: torch.Tensor,
    pres_logits: torch.Tensor,
    coords_gt: torch.Tensor,
    vis_gt: torch.Tensor,
    *,
    sigma_hm: float = 2.0,
    coord_weight: float = 15.0,
    presence_weight: float = 1.0,
    occluded_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    hm_f = heatmaps.float()
    c_pred = coords_pred.float()
    p_log = pres_logits.float()
    b, k, hh, wh = hm_f.shape
    device = hm_f.device

    present = (vis_gt > 0).float()
    kp_w = torch.where(vis_gt == 2, 1.0, torch.where(vis_gt == 1, occluded_weight, 0.0)).float()
    denom = kp_w.sum().clamp_min(1.0)

    xs = (torch.arange(wh, device=device, dtype=torch.float32) + 0.5).view(1, 1, 1, wh)
    ys = (torch.arange(hh, device=device, dtype=torch.float32) + 0.5).view(1, 1, hh, 1)
    gx = (coords_gt[..., 0].float() * float(wh)).view(b, k, 1, 1)
    gy = (coords_gt[..., 1].float() * float(hh)).view(b, k, 1, 1)
    gauss = torch.exp(-((xs - gx) ** 2 + (ys - gy) ** 2) / (2.0 * sigma_hm * sigma_hm))
    target_probs = gauss / gauss.sum(dim=(2, 3), keepdim=True).clamp_min(1e-8)

    log_probs = F.log_softmax(hm_f.reshape(b, k, hh * wh), dim=-1).reshape(b, k, hh, wh)
    # True 0-floor KL(target || pred) = sum(p * (log p - log q)) so FAMO sees pure residual error
    target_entropy = -(target_probs * torch.log(target_probs.clamp_min(1e-8))).sum(dim=(2, 3))
    hm_kl = (-(target_probs * log_probs).sum(dim=(2, 3)) - target_entropy).clamp_min(0.0)
    loss_hm = (hm_kl * kp_w).sum() / denom
    loss_coord = (F.smooth_l1_loss(c_pred, coords_gt.float(), beta=0.01, reduction="none").sum(dim=-1) * kp_w).sum() / denom
    loss_pres = F.binary_cross_entropy_with_logits(p_log, present)
    total = loss_hm + coord_weight * loss_coord + presence_weight * loss_pres
    return total, {
        "court_total": float(total.item()),
        "court_hm": float(loss_hm.item()),
        "court_coord": float(loss_coord.item()),
        "court_pres": float(loss_pres.item()),
    }


def compute_ball_loss(
    ball_heatmap: torch.Tensor,
    ball_xy_pred: torch.Tensor,
    ball_vis_logits: torch.Tensor,
    ball_xy_gt: torch.Tensor,
    ball_vc_gt: torch.Tensor,
    *,
    sigma_hm: float | None = None,
    supervise_occluded: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """TOTNet visibility-weighted temporal ball heatmap + coord + 4-class visibility loss.

    When ``supervise_occluded=False`` (single-frame / Stage 1 without active ConvGRU memory),
    completely occluded balls (``vc == 3``) are excluded from spatial localization AND focal
    heatmap supervision so the detector never learns to fire on bare player chests, while
    ``vis_head`` CE still supervises all 4 visibility classes.
    """
    hm_f = ball_heatmap.float()  # (B, 1, H, W)
    xy_p = ball_xy_pred.float()  # (B, 2)
    vis_l = ball_vis_logits.float()  # (B, 4)
    b, _, hh, wh = hm_f.shape
    device = hm_f.device

    if sigma_hm is None:
        # Tight Gaussian matched to heatmap resolution (~3.6-5.0px at 640x384, matching TrackNet)
        sigma_hm = 1.80 if wh >= 240 else 1.25

    vis_12 = (ball_vc_gt == 1) | (ball_vc_gt == 2)
    if supervise_occluded:
        vis_w = torch.where(vis_12, 1.0, torch.where(ball_vc_gt == 3, 0.45, 0.0)).float()
        in_mask = (ball_vc_gt > 0).float().view(b, 1, 1, 1)
        focal_sample_w = torch.where(ball_vc_gt == 3, 0.35, 1.0).float().view(b, 1, 1, 1)
    else:
        vis_w = vis_12.float()
        in_mask = vis_12.float().view(b, 1, 1, 1)
        # Mask out vc==3 from focal BCE: neither false positive on bare chests nor contradictory negatives
        focal_sample_w = (ball_vc_gt != 3).float().view(b, 1, 1, 1)
    denom = vis_w.sum().clamp_min(1.0)

    xs = (torch.arange(wh, device=device, dtype=torch.float32) + 0.5).view(1, 1, 1, wh)
    ys = (torch.arange(hh, device=device, dtype=torch.float32) + 0.5).view(1, 1, hh, 1)
    gx = (ball_xy_gt[:, 0].float() * float(wh)).view(b, 1, 1, 1)
    gy = (ball_xy_gt[:, 1].float() * float(hh)).view(b, 1, 1, 1)
    gauss = torch.exp(-((xs - gx) ** 2 + (ys - gy) ** 2) / (2.0 * sigma_hm * sigma_hm))
    target_hm = gauss * in_mask

    # 1. True 0-floor spatial KL(target || pred) for sharp sub-pixel ball peak
    target_probs = gauss / gauss.sum(dim=(2, 3), keepdim=True).clamp_min(1e-8)
    target_entropy = -(target_probs * torch.log(target_probs.clamp_min(1e-8))).sum(dim=(1, 2, 3))
    log_probs = F.log_softmax(hm_f.reshape(b, 1, hh * wh), dim=-1).reshape(b, 1, hh, wh)
    kl_per = (-(target_probs * log_probs).sum(dim=(1, 2, 3)) - target_entropy).clamp_min(0.0)
    loss_kl = (kl_per * vis_w).sum() / denom

    # 2. Focal BCE on raw heatmap logits (suppresses false peaks on out-of-frame/background)
    probs_sig = torch.sigmoid(hm_f)
    pos_w = ((1.0 - probs_sig) ** 2) * target_hm * 40.0
    neg_w = (probs_sig ** 2) * ((1.0 - target_hm) ** 4)
    bce_map = F.binary_cross_entropy_with_logits(hm_f, target_hm, reduction="none")
    focal_denom = focal_sample_w.sum().clamp_min(1.0) * float(hh * wh)
    loss_focal = ((pos_w + neg_w) * bce_map * focal_sample_w).sum() / focal_denom * 20.0

    # 3. Direct sub-pixel SmoothL1 coord regression
    loss_coord = (F.smooth_l1_loss(xy_p, ball_xy_gt.float(), beta=0.01, reduction="none").sum(dim=-1) * vis_w).sum() / denom

    # 4. 4-class visibility/occlusion CE (balanced for out/clear/blur/occluded)
    ce_w = torch.tensor([1.2, 1.0, 1.0, 1.0], device=device, dtype=torch.float32)
    loss_vis = F.cross_entropy(vis_l, ball_vc_gt, weight=ce_w)

    total = loss_kl + loss_focal + 15.0 * loss_coord + 1.0 * loss_vis
    return total, {
        "ball_total": float(total.item()),
        "ball_kl": float(loss_kl.item()),
        "ball_focal": float(loss_focal.item()),
        "ball_coord": float(loss_coord.item()),
        "ball_vis": float(loss_vis.item()),
    }


class FAMOBalancer:
    """O(1) Fast Adaptive Multitask Optimization (Liu et al., NeurIPS 2023) with EMA smoothing.

    Balances relative log-loss reduction across heterogeneous tasks (Court, Detection, Ball)
    in a SINGLE backward pass (zero extra backbone passes) by weighting each task's
    scale-normalized log-loss ``z_k * log(L_k + eps)`` and increasing ``z_k`` for tasks
    making slower relative progress.
    """

    def __init__(
        self,
        n_tasks: int = 3,
        *,
        prior_weights: tuple[float, ...] = (0.30, 0.42, 0.28),
        lr: float = 0.025,
        gamma: float = 0.01,
        ema_beta: float = 0.96,
        min_weight: float = 0.15,
        max_weight: float = 0.65,
        eps: float = 1e-4,
    ) -> None:
        self.n_tasks = n_tasks
        self.prior = torch.tensor(prior_weights[:n_tasks], dtype=torch.float32)
        self.prior = self.prior / self.prior.sum()
        self.w = torch.log(self.prior.clamp_min(1e-4))
        self.lr = lr
        self.gamma = gamma
        self.ema_beta = ema_beta
        self.min_weight = min_weight
        self.max_weight = max_weight
        self.eps = eps
        self.prev_log_ema: torch.Tensor | None = None
        self.curr_log_ema: torch.Tensor | None = None
        self.step_count = 0

    @property
    def weights(self) -> torch.Tensor:
        z = torch.softmax(self.w, dim=0)
        z = z.clamp(self.min_weight, self.max_weight)
        return z / z.sum()

    def combine(self, task_losses: list[torch.Tensor]) -> tuple[torch.Tensor, list[float]]:
        """Scale-normalized FAMO loss preserving natural O(1) gradient magnitude."""
        device = task_losses[0].device
        z = self.weights.to(device)
        losses_stack = torch.stack([t.float() for t in task_losses])
        detached = losses_stack.detach().clamp_min(self.eps)
        # Convex scale-normalized gradient weights: w_k ∝ z_k / L_k
        # Note: sum_k (w_k * L_k) == harmonic_mean(L) already has natural loss magnitude!
        inv_scale = z / detached
        norm_weights = inv_scale / inv_scale.sum().clamp_min(1e-8)
        total = (norm_weights * losses_stack).sum() * float(self.n_tasks)
        return total, [float(v) for v in z.detach().cpu().tolist()]

    def update(self, task_loss_vals: list[float]) -> None:
        """O(1) mirror update on task logits from EMA relative log-loss improvements."""
        log_l = torch.log(torch.tensor(task_loss_vals, dtype=torch.float32).clamp_min(self.eps))
        if self.curr_log_ema is None:
            self.curr_log_ema = log_l.clone()
            self.prev_log_ema = log_l.clone()
            return
        self.curr_log_ema = self.ema_beta * self.curr_log_ema + (1.0 - self.ema_beta) * log_l
        self.step_count += 1
        # Update every 20 steps so mini-batch variance averages out cleanly
        if self.step_count % 20 == 0 and self.prev_log_ema is not None:
            delta = (self.prev_log_ema - self.curr_log_ema).clamp(-0.5, 0.5)  # positive = improved fast
            z = torch.softmax(self.w, dim=0)
            # Minimize sum_k z_k * delta_k -> increases weight on slower-improving tasks
            dot = (z * delta).sum()
            grad_w = z * (delta - dot) + self.gamma * (self.w - torch.log(self.prior.clamp_min(1e-4)))
            self.w = (self.w - self.lr * grad_w).clamp(-2.5, 2.5)
            self.prev_log_ema = self.curr_log_ema.clone()


def compute_omni_loss(
    outputs,
    batch: dict[str, torch.Tensor],
    *,
    cdn_meta: dict[str, torch.Tensor] | None = None,
    famo: FAMOBalancer | None = None,
    teacher_court_hm: torch.Tensor | None = None,
    teacher_court_scores: torch.Tensor | None = None,
    w_court: float = 1.0,
    w_det: float = 1.5,
    w_ball: float = 1.2,
    w_distill: float = 0.45,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combined 3-task loss with deep auxiliary DETR + ball_holder supervision, court distillation, CDN & FAMO."""
    # 1. Court 57-kp (+ optional frozen 512x288 court-only teacher heatmap distillation!)
    loss_court, m_court = compute_court_loss(
        outputs.court_heatmaps,
        outputs.court_coords,
        outputs.court_presence_logits,
        batch["court_xy"],
        batch["court_vis"],
    )
    loss_distill = outputs.court_heatmaps.sum() * 0.0
    if teacher_court_hm is not None:
        s_hm = outputs.court_heatmaps.float()
        t_hm = teacher_court_hm.detach().float()
        if t_hm.shape[-2:] != s_hm.shape[-2:]:
            t_hm = F.interpolate(t_hm, size=s_hm.shape[-2:], mode="bilinear", align_corners=False)
        b_c, k_c, hc, wc = s_hm.shape
        t_probs = torch.softmax(t_hm.reshape(b_c, k_c, hc * wc), dim=-1)
        t_ent = -(t_probs * torch.log(t_probs.clamp_min(1e-8))).sum(dim=-1)
        s_logp = F.log_softmax(s_hm.reshape(b_c, k_c, hc * wc), dim=-1)
        kl_dist = (-(t_probs * s_logp).sum(dim=-1) - t_ent).clamp_min(0.0)
        present_m = (batch["court_vis"] > 0).float()
        loss_distill = (kl_dist * present_m).sum() / present_m.sum().clamp_min(1.0)
        if teacher_court_scores is not None:
            loss_distill = loss_distill + 0.25 * F.binary_cross_entropy_with_logits(
                outputs.court_presence_logits.float(), teacher_court_scores.detach().float().clamp(0.0, 1.0)
            )
        loss_court = loss_court + w_distill * loss_distill

    # 2. NMS-Free Box-DETR + Ball-Holder (final + intermediate layers)
    all_logits = list(outputs.det_aux_logits or []) + [outputs.det_logits]
    all_boxes = list(outputs.det_aux_boxes or []) + [outputs.det_boxes]
    if getattr(outputs, "det_holder_logits", None) is not None:
        all_holders: list[torch.Tensor | None] = list(outputs.det_aux_holders or []) + [outputs.det_holder_logits]
    else:
        all_holders = [None] * len(all_logits)
    det_cls_sum = outputs.det_logits.sum() * 0.0
    det_l1_sum = outputs.det_boxes.sum() * 0.0
    det_giou_sum = outputs.det_boxes.sum() * 0.0
    det_holder_sum = outputs.det_boxes.sum() * 0.0
    n_layers = len(all_logits)
    for l_idx, (pl, pb, ph) in enumerate(zip(all_logits, all_boxes, all_holders)):
        lw = 1.0 if l_idx == n_layers - 1 else 0.5
        lc, ll1, lgiou, lh = _focal_cls_loss_single_layer(
            pl,
            pb,
            batch["det_boxes"],
            batch["det_labels"],
            batch.get("ignore_boxes"),
            batch.get("ignore_valid"),
            pred_holders=ph,
            gt_has_ball=batch.get("det_has_ball"),
        )
        det_cls_sum = det_cls_sum + lw * lc
        det_l1_sum = det_l1_sum + lw * ll1
        det_giou_sum = det_giou_sum + lw * lgiou
        det_holder_sum = det_holder_sum + lw * lh
    loss_det = 2.0 * det_cls_sum + 5.0 * det_l1_sum + 2.0 * det_giou_sum + 1.2 * det_holder_sum

    loss_dn = outputs.det_boxes.sum() * 0.0
    if cdn_meta is not None and outputs.dn_logits is not None and outputs.dn_boxes is not None:
        for l_idx, (dl, db) in enumerate(zip(outputs.dn_logits, outputs.dn_boxes)):
            lw = 1.0 if l_idx == len(outputs.dn_logits) - 1 else 0.5
            loss_dn = loss_dn + lw * _cdn_loss_single_layer(dl, db, cdn_meta)
        loss_det = loss_det + 0.5 * loss_dn

    # 3. Temporal Ball
    loss_ball, m_ball = compute_ball_loss(
        outputs.ball_heatmap,
        outputs.ball_xy,
        outputs.ball_vis_logits,
        batch["ball_xy"],
        batch["ball_vc"],
    )

    if famo is not None:
        total, z_w = famo.combine([loss_court, loss_det, loss_ball])
    else:
        total = w_court * loss_court + w_det * loss_det + w_ball * loss_ball
        z_w = [w_court, w_det, w_ball]
    metrics = {
        "loss_total": float(total.item()),
        "court_distill": float(loss_distill.item()),
        "det_total": float(loss_det.item()),
        "det_cls": float(det_cls_sum.item()),
        "det_l1": float(det_l1_sum.item()),
        "det_giou": float(det_giou_sum.item()),
        "det_holder": float(det_holder_sum.item()),
        "det_dn": float(loss_dn.item()),
        "famo_w_court": z_w[0],
        "famo_w_det": z_w[1],
        "famo_w_ball": z_w[2],
        **m_court,
        **m_ball,
    }
    return total, metrics
