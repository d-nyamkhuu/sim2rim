"""Unit tests for Sim2Rim-Omni unified streaming multi-task DINOv3 architecture."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

try:
    import torch
    from transformers import DINOv3ConvNextConfig, DINOv3ConvNextModel

    from tools.omni.export_onnx import export_streaming_onnx
    from tools.omni.hf_model import Sim2RimOmniConfig, Sim2RimOmniModel
    from tools.omni.losses import build_cdn_queries, compute_omni_loss

    HAS_TORCH = True
except ImportError:  # pragma: no cover - CPU-only local env without torch
    HAS_TORCH = False

from tools.omni.prepare_triplets import target_triplet_indices


def _tiny_model(
    *,
    ball_use_pixel_diff: bool = False,
    ball_use_global_attn: bool = False,
    ball_topk_peaks: int = 0,
) -> Sim2RimOmniModel:
    bcfg = DINOv3ConvNextConfig(
        num_channels=3,
        hidden_sizes=[32, 64, 128, 256],
        depths=[1, 1, 1, 1],
        image_size=224,
    )
    backbone = DINOv3ConvNextModel(bcfg)
    cfg = Sim2RimOmniConfig(
        backbone_config=bcfg.to_dict(),
        input_width=320,
        input_height=192,
        backbone_width=192,
        backbone_height=128,
        fpn_dim=64,
        stem_dim=16,
        det_dim=96,
        det_heads=4,
        det_ffn_dim=192,
        num_queries=24,
        det_decoder_layers=2,
        ball_feat_dim=16,
        ball_hidden_dim=32,
        ball_use_pixel_diff=ball_use_pixel_diff,
        ball_use_global_attn=ball_use_global_attn,
        ball_topk_peaks=ball_topk_peaks,
    )
    return Sim2RimOmniModel(cfg, backbone=backbone)


class TestSim2RimOmni(unittest.TestCase):
    def test_triplet_indices(self) -> None:
        idxs = target_triplet_indices(30, stride=10, history=3)
        # Anchors at t = 2, 12, 22 -> triplets (0,1,2), (10,11,12), (20,21,22)
        self.assertEqual(idxs, {0, 1, 2, 10, 11, 12, 20, 21, 22})

    @unittest.skipUnless(HAS_TORCH, "requires torch and transformers")
    def test_forward_shapes_and_streaming_equivalence(self) -> None:
        torch.manual_seed(0)
        model = _tiny_model().eval()
        p2 = torch.randn(2, 3, 192, 320)
        p1 = torch.randn(2, 3, 192, 320)
        p0 = torch.randn(2, 3, 192, 320)
        with torch.no_grad():
            out_triplet = model(p0, prev_pixels_1=p1, prev_pixels_2=p2)
            f2 = model.encode_ball_context(p2)
            f1 = model.encode_ball_context(p1)
            out_stream = model(p0, prev_feat_1=f1, prev_feat_2=f2)

        self.assertEqual(tuple(out_triplet.court_coords.shape), (2, 57, 2))
        self.assertEqual(tuple(out_triplet.court_scores.shape), (2, 57))
        self.assertEqual(tuple(out_triplet.det_boxes.shape), (2, 24, 4))
        self.assertEqual(tuple(out_triplet.det_scores.shape), (2, 24, 4))
        self.assertEqual(tuple(out_triplet.det_holder_scores.shape), (2, 24))
        self.assertEqual(tuple(out_triplet.ball_xy.shape), (2, 2))
        self.assertEqual(tuple(out_triplet.ball_vis_probs.shape), (2, 4))
        self.assertEqual(tuple(out_triplet.curr_ball_feat.shape), (2, 16, 48, 80))
        self.assertEqual(tuple(out_triplet.curr_ball_mem.shape), (2, 32, 24, 40))

        self.assertLess((out_triplet.ball_xy - out_stream.ball_xy).abs().max().item(), 1e-5)
        self.assertLess((out_triplet.court_coords - out_stream.court_coords).abs().max().item(), 1e-5)
        self.assertLess((out_triplet.curr_ball_mem - out_stream.curr_ball_mem).abs().max().item(), 1e-5)

    @unittest.skipUnless(HAS_TORCH, "requires torch and transformers")
    def test_multitask_loss_backward_and_cdn(self) -> None:
        torch.manual_seed(1)
        model = _tiny_model().train()
        b = 2
        p2 = torch.randn(b, 3, 192, 320)
        p1 = torch.randn(b, 3, 192, 320)
        p0 = torch.randn(b, 3, 192, 320)

        det_boxes = torch.zeros(b, 8, 4)
        det_labels = torch.full((b, 8), -1, dtype=torch.int64)
        det_boxes[:, :3] = torch.tensor([[0.3, 0.5, 0.1, 0.25], [0.6, 0.4, 0.08, 0.2], [0.5, 0.3, 0.03, 0.04]])
        det_labels[:, :3] = torch.tensor([0, 1, 3])
        det_has_ball = torch.zeros(b, 8)
        det_has_ball[:, 0] = 1.0
        ignore_boxes = torch.zeros(b, 4, 4)
        ignore_boxes[:, 0] = torch.tensor([0.8, 0.7, 0.95, 0.95])
        ignore_valid = torch.zeros(b, 4, dtype=torch.bool)
        ignore_valid[:, 0] = True

        batch = {
            "court_xy": torch.rand(b, 57, 2),
            "court_vis": torch.randint(0, 3, (b, 57)),
            "det_boxes": det_boxes,
            "det_labels": det_labels,
            "det_has_ball": det_has_ball,
            "ignore_boxes": ignore_boxes,
            "ignore_valid": ignore_valid,
            "ball_xy": torch.tensor([[0.5, 0.3], [0.2, 0.4]]),
            "ball_vc": torch.tensor([1, 3], dtype=torch.int64),
        }
        cdn = build_cdn_queries(det_boxes, det_labels, num_queries=24, num_classes=4)
        self.assertIsNotNone(cdn)

        out = model(
            p0,
            prev_pixels_1=p1,
            prev_pixels_2=p2,
            dn_boxes_init=cdn["dn_boxes_init"],
            dn_labels=cdn["dn_labels_in"],
            dn_attn_mask=cdn["dn_attn_mask"],
        )
        loss, m = compute_omni_loss(out, batch, cdn_meta=cdn)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        # Verify gradients flow to backbone, high-res stem, and all 3 heads
        has_grad = {
            "backbone": any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.backbone.parameters()),
            "stem": any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.high_res_stem.parameters()),
            "court": any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.court_heatmap_head.parameters()),
            "det": any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.det_head.parameters()),
            "ball": any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.ball_head.parameters()),
        }
        self.assertTrue(all(has_grad.values()), f"Missing gradients: {has_grad}")
        self.assertGreater(m["loss_total"], 0.0)

    @unittest.skipUnless(HAS_TORCH, "requires torch and transformers")
    def test_static_fp32_onnx_export_parity(self) -> None:
        model = _tiny_model().eval()
        with tempfile.TemporaryDirectory() as td:
            onnx_p = Path(td) / "omni_tiny.onnx"
            stats = export_streaming_onnx(model, onnx_p, opset=17, verify=True)
            self.assertEqual(stats["fp16_casts"], 0.0)
            self.assertLess(stats["max_abs_diff"], 1e-4)

    @unittest.skipUnless(HAS_TORCH, "requires torch and transformers")
    def test_pixel_diff_warmstart_and_onnx_parity(self) -> None:
        torch.manual_seed(7)
        base = _tiny_model(ball_use_pixel_diff=False).eval()
        v6 = _tiny_model(ball_use_pixel_diff=True, ball_use_global_attn=True, ball_topk_peaks=5).eval()
        incomp = v6.load_state_dict(base.state_dict(), strict=False)
        self.assertEqual(len(incomp.unexpected_keys), 0)
        self.assertGreater(len(incomp.missing_keys), 0)

        p2 = torch.randn(1, 3, 192, 320)
        p1 = torch.randn(1, 3, 192, 320)
        p0 = torch.randn(1, 3, 192, 320)
        with torch.no_grad():
            out_v6 = v6(p0, prev_pixels_1=p1, prev_pixels_2=p2)
            self.assertEqual(tuple(out_v6.ball_heatmap.shape), (1, 1, 96, 160))
            self.assertEqual(tuple(out_v6.ball_topk.shape), (1, 5, 3))

        with tempfile.TemporaryDirectory() as td:
            onnx_p = Path(td) / "omni_v6_tiny.onnx"
            stats = export_streaming_onnx(v6, onnx_p, opset=17, verify=True)
            self.assertEqual(stats["fp16_casts"], 0.0)
            self.assertLess(stats["max_abs_diff"], 1e-4)

    @unittest.skipUnless(HAS_TORCH, "requires torch and transformers")
    def test_ball_loss_occluded_gating_and_sequence_cadence(self) -> None:
        import numpy as np
        from tools.omni.dataset import OmniSample, Sim2RimOmniSequenceDataset
        from tools.omni.losses import compute_ball_loss

        # Fix #1: Stage 1 (supervise_occluded=False) must NOT push heatmap gradients for vc==3
        hm = torch.zeros(1, 1, 96, 160, requires_grad=True)
        xy = torch.tensor([[0.5, 0.5]], requires_grad=True)
        vis_l = torch.zeros(1, 4, requires_grad=True)
        loss_s1, _ = compute_ball_loss(hm, xy, vis_l, torch.tensor([[0.4, 0.4]]), torch.tensor([3]), supervise_occluded=False)
        loss_s1.backward()
        self.assertEqual(float(hm.grad.abs().max().item()), 0.0)
        self.assertEqual(float(xy.grad.abs().max().item()), 0.0)
        self.assertGreater(float(vis_l.grad.abs().max().item()), 0.0)

        # Fix #2: Dense 30fps and stride-10 clips both produce uniform gap==10 windows, rejecting intermediate cuts
        def _mk(cid: str, fi: int, cut: bool = False) -> OmniSample:
            return OmniSample(
                img_t2="a", img_t1="b", img_t0="c", orig_w=640, orig_h=384,
                court_xy=np.zeros((57, 2), dtype=np.float32), court_vis=np.zeros((57,), dtype=np.int64),
                det_boxes_xyxy=np.zeros((0, 4), dtype=np.float32), det_labels=np.zeros((0,), dtype=np.int64),
                det_has_ball=np.zeros((0,), dtype=np.float32),
                ignore_boxes_xyxy=np.zeros((0, 4), dtype=np.float32),
                ball_uv=np.array([-1.0, -1.0], dtype=np.float32), ball_vc=0,
                clip_id=cid, frame_idx=fi, camera_cut=cut,
            )

        dense = [_mk("dense_v3", i, cut=(i == 45)) for i in range(150)]
        sparse = [_mk("sparse_base", i * 10) for i in range(25)]
        ds = Sim2RimOmniSequenceDataset(dense + sparse, seq_len=8, window_stride=4, augment=False)
        self.assertGreater(len(ds.windows), 0)
        for win in ds.windows:
            gaps = [win[j].frame_idx - win[j - 1].frame_idx for j in range(1, len(win))]
            self.assertTrue(all(8 <= g <= 12 for g in gaps), f"Non-uniform cadence: {gaps}")
            if win[0].clip_id == "dense_v3":
                # Must never cross camera_cut at frame 45
                self.assertFalse(win[0].frame_idx < 45 <= win[-1].frame_idx)


if __name__ == "__main__":
    unittest.main()
