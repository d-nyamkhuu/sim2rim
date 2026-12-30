"""Export Sim2Rim-Omni to static-shape pure-FP32 streaming ONNX (WebGPU GraphCapture ready)
and verify numerical parity against PyTorch."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .hf_model import ONNXOmniStreamingWrapper, Sim2RimOmniModel


def export_streaming_onnx(
    model_or_dir: Sim2RimOmniModel | Path,
    onnx_path: Path,
    *,
    opset: int = 17,
    verify: bool = True,
) -> dict[str, float]:
    if isinstance(model_or_dir, (str, Path)):
        model = Sim2RimOmniModel.from_pretrained(str(model_or_dir))
    else:
        model = model_or_dir
    model = model.eval().cpu().float()
    cfg = model.config
    h, w = cfg.input_height, cfg.input_width
    hb, wb = h // 4, w // 4
    hm, wm = hb // 2, wb // 2
    c_ball = cfg.ball_feat_dim
    c_mem = getattr(cfg, "ball_mem_dim", 32)

    use_pixel_diff = bool(getattr(cfg, "ball_use_pixel_diff", False))
    wrapper = ONNXOmniStreamingWrapper(model).eval()
    img = torch.randn(1, 3, h, w, dtype=torch.float32)
    f1 = torch.randn(1, c_ball, hb, wb, dtype=torch.float32)
    f2 = torch.randn(1, c_ball, hb, wb, dtype=torch.float32)
    pm = torch.zeros(1, c_mem, hm, wm, dtype=torch.float32)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    if use_pixel_diff:
        p1 = torch.randn(1, 3, h, w, dtype=torch.float32)
        p2 = torch.randn(1, 3, h, w, dtype=torch.float32)
        export_args = (img, f1, f2, pm, p1, p2)
        input_names = ["pixel_values", "prev_feat_1", "prev_feat_2", "prev_mem", "prev_pixel_1", "prev_pixel_2"]
    else:
        p1 = p2 = None
        export_args = (img, f1, f2, pm)
        input_names = ["pixel_values", "prev_feat_1", "prev_feat_2", "prev_mem"]
    output_names = [
        "court_coords",
        "court_scores",
        "det_boxes",
        "det_scores",
        "det_holder_scores",
        "ball_xy",
        "ball_vis_probs",
        "curr_feat",
        "curr_mem",
    ]
    if int(getattr(cfg, "ball_topk_peaks", 0)) > 0:
        output_names.append("ball_topk")
    torch.onnx.export(
        wrapper,
        export_args,
        str(onnx_path),
        input_names=input_names,
        output_names=output_names,
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )

    stats: dict[str, float] = {"size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2)}
    if verify:
        import onnx
        import onnxruntime as ort

        m_onnx = onnx.load(str(onnx_path))
        onnx.checker.check_model(m_onnx)
        fp16_casts = sum(
            1
            for n in m_onnx.graph.node
            if n.op_type == "Cast" and any(a.name == "to" and a.i == 10 for a in n.attribute)
        )
        stats["fp16_casts"] = float(fp16_casts)

        with torch.no_grad():
            pt_outs = [t.numpy() for t in wrapper(*export_args)]
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        feeds = {
            "pixel_values": img.numpy(),
            "prev_feat_1": f1.numpy(),
            "prev_feat_2": f2.numpy(),
            "prev_mem": pm.numpy(),
        }
        if use_pixel_diff and p1 is not None and p2 is not None:
            feeds["prev_pixel_1"] = p1.numpy()
            feeds["prev_pixel_2"] = p2.numpy()
        t0 = time.perf_counter()
        ort_outs = sess.run(output_names, feeds)
        stats["cpu_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        max_diff = 0.0
        for name, a, b in zip(output_names, pt_outs, ort_outs):
            d = float(np.max(np.abs(a - b)))
            stats[f"diff_{name}"] = round(d, 6)
            max_diff = max(max_diff, d)
        stats["max_abs_diff"] = round(max_diff, 6)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Sim2Rim-Omni to static FP32 streaming ONNX.")
    ap.add_argument("--model", type=Path, required=True, help="HF release dir from train.py")
    ap.add_argument("--out", type=Path, required=True, help="Output .onnx path")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()
    stats = export_streaming_onnx(args.model, args.out, opset=args.opset, verify=True)
    print(f"[export_onnx] {args.out} -> {stats}")


if __name__ == "__main__":
    main()
