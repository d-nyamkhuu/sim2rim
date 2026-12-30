"""Native-3D Sim2Rim-Omni v3 Joint Fine-Tune (Pure 3D Blender Upgrades, Zero 2D Paste).

Warm-starts from trained Sim2Rim-Omni v2 and jointly fine-tunes ALL heads (backbone, FPN,
57-kp court_head, high_res_stem, Box-DETR + ball_holder, and temporal ball_head) on a mix of:
  - Existing base Sim2Rim 10h clips (`--base-data`), AND
  - Oversampled new native-3D upgraded Sim2Rim clips (`--v3-data`, `--v3-repeat`) featuring:
      1. Native 3D orange sunburst & basketball chest jersey graphics
      2. Oversized center-court logos & orange sponsor ball icons
      3. Silver/grey NBA maple floors + high-glare overhead specular polyurethane clearcoat
      4. Closer courtside spectators & standing foreground fans
      5. Stationary 1.0-2.3s perimeter triple-threat holds (waist/hip tucked ball)
      6. Broadcast lower-third scorebugs with circular team logos & orange basketball badges
      7. Tighter defensive spacing & off-ball screen clustering

Uses gentle court-anchor KL regularization (`--court-anchor-weight`, default 0.25) alongside
real 57-kp court supervision so Roboflow-33 calibration improves on grey/glare/occluded courts
without catastrophic forgetting.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .dataset import (
    OmniSample,
    Sim2RimOmniDataset,
    discover_omni_samples,
    gpu_prepare_omni_batch,
)
from .finetune_ball_hn import eval_suns_nba_sanity
from .hf_model import Sim2RimOmniModel
from .hf_model.modeling_sim2rim_omni import spatial_soft_argmax
from .losses import (
    _cdn_loss_single_layer,
    _focal_cls_loss_single_layer,
    build_cdn_queries,
    compute_ball_loss,
    compute_court_loss,
)
from .train import _update_ema, evaluate_omni, save_hf_release


def _discover_mixed(
    base_data: Path,
    v3_data: Path,
    *,
    v3_stride: int = 2,
    v3_repeat: int = 3,
) -> tuple[list[OmniSample], list[OmniSample], list[OmniSample]]:
    base_train = discover_omni_samples(base_data, "train")
    base_val = discover_omni_samples(base_data, "val")
    v3_train_all = discover_omni_samples(v3_data, "train")
    v3_val_all = discover_omni_samples(v3_data, "val")
    if not v3_train_all:
        raise RuntimeError(f"No v3 train triplets found under {v3_data}")
    st = max(1, int(v3_stride))
    v3_train = v3_train_all[::st]
    v3_val = v3_val_all[::max(1, st * 2)] if v3_val_all else []
    mixed_train = list(base_train) + list(v3_train) * max(1, int(v3_repeat))
    return mixed_train, base_val, v3_val


def main() -> None:
    ap = argparse.ArgumentParser(description="Native-3D Sim2Rim-Omni v3 joint fine-tune.")
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--base-data", type=Path, required=True)
    ap.add_argument("--v3-data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--v3-stride", type=int, default=2)
    ap.add_argument("--v3-repeat", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--bb-lr-mult", type=float, default=0.25)
    ap.add_argument("--court-lr-mult", type=float, default=0.40)
    ap.add_argument("--court-anchor-weight", type=float, default=0.25)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--ball-cls-weight", type=float, default=2.5)
    ap.add_argument("--nba-diag-video", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"[v3-ft] Loading base Sim2Rim-Omni v2 from {args.base_ckpt} on {device} (bf16={use_bf16})", flush=True)
    model = Sim2RimOmniModel.from_pretrained(str(args.base_ckpt)).to(device)
    court_anchor = deepcopy(model).to(device).eval()
    for p in court_anchor.parameters():
        p.requires_grad = False

    w_in, h_in = int(model.config.input_width), int(model.config.input_height)
    train_s, base_val_s, v3_val_s = _discover_mixed(
        args.base_data, args.v3_data, v3_stride=args.v3_stride, v3_repeat=args.v3_repeat
    )
    print(
        f"[v3-ft] Samples: train={len(train_s)} (v3_repeat={args.v3_repeat}) | "
        f"base_val={len(base_val_s)} | v3_val={len(v3_val_s)} | res={w_in}x{h_in}",
        flush=True,
    )

    train_ds = Sim2RimOmniDataset(train_s, width=w_in, height=h_in, augment=True)
    base_val_ds = Sim2RimOmniDataset(base_val_s, width=w_in, height=h_in, augment=False)
    v3_val_ds = Sim2RimOmniDataset(v3_val_s, width=w_in, height=h_in, augment=False) if v3_val_s else None

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=(args.workers > 0),
    )
    base_val_loader = DataLoader(
        base_val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(4, args.workers),
        pin_memory=(device.type == "cuda"),
    )
    v3_val_loader = (
        DataLoader(
            v3_val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=min(4, args.workers),
            pin_memory=(device.type == "cuda"),
        )
        if v3_val_ds is not None
        else None
    )

    # Parameter groups: gentle LR on backbone/FPN, moderate on court head, higher on det/ball/stem.
    bb_params, court_params, head_params = [], [], []
    for name, p in model.named_parameters():
        p.requires_grad = True
        if name.startswith(("backbone.", "fpn.")):
            bb_params.append(p)
        elif name.startswith(("court_adapter.", "court_block.", "court_heatmap_head.", "court_presence_")):
            court_params.append(p)
        else:
            head_params.append(p)

    print(
        f"[v3-ft] Trainable params: bb/fpn={sum(p.numel() for p in bb_params)/1e6:.2f}M, "
        f"court={sum(p.numel() for p in court_params)/1e6:.2f}M, "
        f"det/ball/stem={sum(p.numel() for p in head_params)/1e6:.2f}M",
        flush=True,
    )

    # Baseline metrics
    base_val = evaluate_omni(model, base_val_loader, device, use_bf16=use_bf16)
    v3_val_0 = evaluate_omni(model, v3_val_loader, device, use_bf16=use_bf16) if v3_val_loader else None
    base_nba = eval_suns_nba_sanity(model, args.nba_diag_video, device, amp_dtype) if args.nba_diag_video else {}

    def _fmt(tag: str, m: dict[str, float]) -> str:
        return (
            f"{tag}: RF33={m['rf33/median_err_px']:.2f}px "
            f"P={m['det/ap50_player']*100:.1f}% R={m['det/ap50_referee']*100:.1f}% "
            f"Rim={m['det/ap50_rim']*100:.1f}% BallAP={m['det/ap50_ball']*100:.1f}% "
            f"Ball@10={m['ball/acc@10px']*100:.1f}% H={m['holder/top1_acc']*100:.1f}%"
        )

    print(f"[v3-ft] BASELINE | {_fmt('BaseVal', base_val)}", flush=True)
    if v3_val_0:
        print(f"[v3-ft] BASELINE | {_fmt('V3Val  ', v3_val_0)}", flush=True)
    if base_nba:
        print(
            f"[v3-ft] BASELINE NBA Suns-Mavs f=255..270 | "
            f"SunsLogo DET={base_nba['nba/suns_logo_det']:.3f} TMP_hit={base_nba['nba/suns_logo_tmp_hit']*100:.0f}% | "
            f"HeadbandBall DET={base_nba['nba/hb_ball_det']:.3f} TMP_hit={base_nba['nba/hb_ball_tmp_hit']*100:.0f}%",
            flush=True,
        )

    ema_model = deepcopy(model).to(device).eval()
    opt_params = bb_params + court_params + head_params
    bb_lr = args.lr * args.bb_lr_mult
    court_lr = args.lr * args.court_lr_mult
    optimizer = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": bb_lr, "weight_decay": args.weight_decay},
            {"params": court_params, "lr": court_lr, "weight_decay": args.weight_decay},
            {"params": head_params, "lr": args.lr, "weight_decay": args.weight_decay},
        ],
        fused=(device.type == "cuda"),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    best_score = -1e9
    metrics_path = args.out / "v3_metrics.jsonl"
    steps_per_epoch = max(1, len(train_loader))
    det_cw = (1.0, 1.5, 1.5, float(args.ball_cls_weight))

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        lr_mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / float(max(1, args.epochs))))
        optimizer.param_groups[0]["lr"] = bb_lr * lr_mult
        optimizer.param_groups[1]["lr"] = court_lr * lr_mult
        optimizer.param_groups[2]["lr"] = args.lr * lr_mult

        model.train()
        running: dict[str, float] = defaultdict(float)
        n_steps = 0

        for step, raw in enumerate(train_loader, 1):
            triplets = raw["triplets_u8"].to(device, non_blocking=True)
            c_xy = raw["court_xy"].to(device, non_blocking=True)
            c_vis = raw["court_vis"].to(device, non_blocking=True)
            d_box = raw["det_boxes"].to(device, non_blocking=True)
            d_lbl = raw["det_labels"].to(device, non_blocking=True)
            d_hb = raw["det_has_ball"].to(device, non_blocking=True)
            ig_b = raw["ignore_boxes"].to(device, non_blocking=True)
            ig_v = raw["ignore_valid"].to(device, non_blocking=True)
            b_xy = raw["ball_xy"].to(device, non_blocking=True)
            b_vc = raw["ball_vc"].to(device, non_blocking=True)

            p2, p1, p0, c_vis, b_vc = gpu_prepare_omni_batch(triplets, c_xy, c_vis, b_xy, b_vc, augment=True)

            cdn = build_cdn_queries(
                d_box,
                d_lbl,
                num_queries=model.config.num_queries,
                num_classes=model.config.num_det_classes,
            )

            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                t_pyr = court_anchor._extract_backbone_pyramid(p0)
                t_p2, _, _, _ = court_anchor.fpn(t_pyr)
                t_cf = court_anchor.court_block(court_anchor.court_adapter(t_p2))
                t_court_hm = court_anchor.court_heatmap_head(t_cf).float()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                pyramid = model._extract_backbone_pyramid(p0)
                fpn_p2, fpn_p3, fpn_p4, fpn_p5 = model.fpn(pyramid)

                # Court 57-kp supervised loss + gentle KL anchor to base model
                s_cf = model.court_block(model.court_adapter(fpn_p2))
                s_court_hm = model.court_heatmap_head(s_cf)
                s_coords, s_probs = spatial_soft_argmax(s_court_hm, local_window_radius=None)
                bc, d_c, hc_c, wc_c = s_cf.shape
                kc = s_court_hm.shape[1]
                pooled_kp = torch.bmm(
                    s_probs.float().reshape(bc, kc, hc_c * wc_c),
                    s_cf.float().reshape(bc, d_c, hc_c * wc_c).transpose(1, 2),
                ).to(s_cf.dtype)
                local_logits = (
                    (pooled_kp * model.court_presence_local.weight.unsqueeze(0)).sum(dim=-1)
                    + model.court_presence_local.bias
                )
                s_pres_logits = local_logits + model.court_presence_global(s_cf.mean(dim=(2, 3)))
                l_court, _ = compute_court_loss(s_court_hm, s_coords, s_pres_logits, c_xy, c_vis)
                tp_c = torch.softmax(t_court_hm.reshape(bc, kc, hc_c * wc_c), dim=-1)
                te_c = -(tp_c * torch.log(tp_c.clamp_min(1e-8))).sum(dim=-1)
                sl_c = F.log_softmax(s_court_hm.float().reshape(bc, kc, hc_c * wc_c), dim=-1)
                l_court_anchor = (-(tp_c * sl_c).sum(dim=-1) - te_c).clamp_min(0.0).mean()

                stem_0 = model.high_res_stem(p0)
                f0 = model.ball_head.encode_motion_feat(stem_0)
                f1 = model.ball_head.encode_motion_feat(model.high_res_stem(p1))
                f2 = model.ball_head.encode_motion_feat(model.high_res_stem(p2))

                all_boxes, all_logits, all_holders, dn_boxes, dn_logits = model.det_head(
                    model.det_adapter_p3(fpn_p3),
                    model.det_adapter_p4(fpn_p4),
                    model.det_adapter_p5(fpn_p5),
                    stem_0,
                    dn_boxes_init=cdn["dn_boxes_init"],
                    dn_labels=cdn["dn_labels_in"],
                    dn_attn_mask=cdn["dn_attn_mask"],
                )
                b_xy_p, b_vis_l, b_hm, _ = model.ball_head.forward_temporal(
                    f2, f1, f0, model.ball_adapter(fpn_p2),
                    prev_mem=None,
                    holder_map=None,
                    local_window_radius=None,
                )

                n_layers = len(all_logits)
                det_cls_s = all_logits[-1].sum() * 0.0
                det_l1_s = all_boxes[-1].sum() * 0.0
                det_giou_s = all_boxes[-1].sum() * 0.0
                det_hold_s = all_boxes[-1].sum() * 0.0
                for l_idx, (pl, pb, ph) in enumerate(zip(all_logits, all_boxes, all_holders)):
                    lw = 1.0 if l_idx == n_layers - 1 else 0.5
                    lc, ll1, lgiou, lh = _focal_cls_loss_single_layer(
                        pl, pb, d_box, d_lbl, ig_b, ig_v,
                        pred_holders=ph, gt_has_ball=d_hb, class_weights=det_cw,
                    )
                    det_cls_s = det_cls_s + lw * lc
                    det_l1_s = det_l1_s + lw * ll1
                    det_giou_s = det_giou_s + lw * lgiou
                    det_hold_s = det_hold_s + lw * lh
                l_det = 2.0 * det_cls_s + 5.0 * det_l1_s + 2.0 * det_giou_s + 2.0 * det_hold_s
                if dn_logits is not None and dn_boxes is not None:
                    l_dn = all_boxes[-1].sum() * 0.0
                    for l_idx, (dl, db) in enumerate(zip(dn_logits, dn_boxes)):
                        lw = 1.0 if l_idx == len(dn_logits) - 1 else 0.5
                        l_dn = l_dn + lw * _cdn_loss_single_layer(dl, db, cdn, class_weights=det_cw)
                    l_det = l_det + 0.5 * l_dn

                l_ball, _ = compute_ball_loss(b_hm, b_xy_p, b_vis_l, b_xy, b_vc)
                loss = 1.0 * l_court + float(args.court_anchor_weight) * l_court_anchor + 1.2 * l_det + 1.2 * l_ball

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(opt_params, 2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(opt_params, 2.0)
                optimizer.step()

            cur_decay = min(args.ema_decay, 1.0 - 1.0 / max(10.0, float((epoch - 1) * steps_per_epoch + step)))
            _update_ema(ema_model, model, decay=cur_decay)

            running["loss"] += float(loss.item())
            running["court"] += float(l_court.item())
            running["det"] += float(l_det.item())
            running["ball"] += float(l_ball.item())
            n_steps += 1

        val_base = evaluate_omni(ema_model, base_val_loader, device, use_bf16=use_bf16)
        val_v3 = evaluate_omni(ema_model, v3_val_loader, device, use_bf16=use_bf16) if v3_val_loader else val_base
        nba_m = eval_suns_nba_sanity(ema_model, args.nba_diag_video, device, amp_dtype) if args.nba_diag_video else {}
        elapsed = time.perf_counter() - t0
        rec = {
            "epoch": epoch,
            "elapsed_s": round(elapsed, 1),
            "lr": round(args.lr * lr_mult, 7),
            "train/loss": round(running["loss"] / max(1, n_steps), 4),
            "train/court": round(running["court"] / max(1, n_steps), 4),
            "train/det": round(running["det"] / max(1, n_steps), 4),
            "train/ball": round(running["ball"] / max(1, n_steps), 4),
            **{f"base/{k}": round(v, 5) for k, v in val_base.items()},
            **{f"v3/{k}": round(v, 5) for k, v in val_v3.items()},
            **{k: round(v, 5) for k, v in nba_m.items()},
        }
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

        nba_str = ""
        if nba_m:
            nba_str = (
                f" | NBA: logoD={nba_m['nba/suns_logo_det']:.3f} logoT={nba_m['nba/suns_logo_tmp_hit']*100:3.0f}% "
                f"hbD={nba_m['nba/hb_ball_det']:.3f} hbT={nba_m['nba/hb_ball_tmp_hit']*100:3.0f}%"
            )
        print(
            f"  ep {epoch:02d}/{args.epochs} ({elapsed:4.1f}s) L={rec['train/loss']:.3f} "
            f"[C={rec['train/court']:.2f} D={rec['train/det']:.2f} B={rec['train/ball']:.2f}]\n"
            f"    {_fmt('BaseVal', val_base)}\n"
            f"    {_fmt('V3Val  ', val_v3)}{nba_str}",
            flush=True,
        )

        # Pure synthetic multi-task score balancing base + v3 validation sets
        def _score(m: dict[str, float]) -> float:
            court_bonus = max(0.0, 1.0 - m["rf33/median_err_px"] / 20.0)
            return (
                0.20 * court_bonus
                + 0.25 * m["det/ap50_player"]
                + 0.20 * m["det/ap50_ball"]
                + 0.20 * m["ball/acc@10px"]
                + 0.10 * m["holder/top1_acc"]
                + 0.05 * m["det/ap50_referee"]
            )

        syn_score = 0.5 * _score(val_base) + 0.5 * _score(val_v3)
        if syn_score >= best_score:
            best_score = syn_score
            save_hf_release(ema_model, args.out / "hf_release")
            (args.out / "v3_best.json").write_text(json.dumps(rec, indent=2))
            print(f"    -> saved best v3 checkpoint (syn_score={syn_score:.4f})", flush=True)


if __name__ == "__main__":
    main()
