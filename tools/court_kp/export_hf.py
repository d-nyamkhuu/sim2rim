"""Package a trained DINOv3 57-keypoint court checkpoint for Hugging Face Hub + ONNX edge inference.

Produces a complete, self-contained directory ready for ``HfApi.upload_folder``:
  - ``config.json`` (with ``auto_map`` for ``AutoModel.from_pretrained(..., trust_remote_code=True)``)
  - ``model.safetensors`` (full merged backbone + decoder weights; end users never hit Meta's gate)
  - ``preprocessor_config.json``
  - ``configuration_dinov3_court.py`` & ``modeling_dinov3_court.py``
  - ``model.onnx`` (static-shape opset 18 ONNX graph for ONNX Runtime / TensorRT / Jetson)
  - ``README.md`` (model card with Meta DINOv3 license attribution + 3-line usage example)

Example:
    python -m tools.court_kp.export_hf \
      --checkpoint ./runs/court_kp/best_hf \
      --out ./release/sim2rim-court-57kp-edge \
      --repo-id nyamkhuu/sim2rim-court-57kp-edge \
      --verify-onnx
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def build_model_card(repo_id: str, config_dict: dict, metrics: dict | None) -> str:
    backbone = config_dict.get("backbone_name_or_path", "facebook/dinov3-convnext-tiny-pretrain-lvd1689m")
    w = config_dict.get("input_width", 640)
    h = config_dict.get("input_height", 384)
    metrics_md = ""
    if metrics:
        rows = "\n".join(f"| `{k}` | `{v}` |" for k, v in metrics.items() if k != "epoch")
        metrics_md = f"\n## Validation Metrics\n\n| Metric | Value |\n| --- | ---: |\n{rows}\n"

    return f"""---
library_name: transformers
license: other
license_name: dinov3-license
tags:
  - vision
  - keypoint-detection
  - basketball
  - camera-calibration
  - dinov3
  - sim2rim
  - onnx
datasets:
  - nyamkhuu/sim2rim-hoops-10h-720p
---

# {repo_id}

57-keypoint basketball court & 3D hoop landmark detector built on `{backbone}` and trained on the
10-hour synthetic **Sim2Rim** basketball dataset (`nyamkhuu/sim2rim-hoops-10h-720p`).

- **57 Landmarks:** 47 planar floor landmarks + 10 elevated 3D rim/backboard corners (unlocks full
  single-frame 3D camera calibration `K, R, t` in addition to 2D floor homography `H`).
- **Roboflow-33 Compatible:** All 33 Roboflow `basketball-court-detection-2` keypoints are an exact
  subset indexed by `model.config.roboflow33_indices`.
- **Multi-League:** Topology is identical across **NBA, WNBA, NCAA, and FIBA** courts.
- **Edge-Ready:** Includes a static `{w}x{h}` ONNX export (`model.onnx`) for ONNX Runtime & TensorRT.
{metrics_md}
## Quickstart (Transformers)

```python
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

repo = "{repo_id}"
processor = AutoImageProcessor.from_pretrained(repo)
model = AutoModel.from_pretrained(repo, trust_remote_code=True).eval()

image = Image.open("frame.jpg").convert("RGB")
inputs = processor(images=image, return_tensors="pt")
with torch.inference_mode():
    out = model(**inputs)

# Normalized [0, 1] -> pixel coordinates (57, 2) and presence scores (57,)
w, h = image.size
xy = out.coords[0].cpu().numpy() * [w, h]
scores = out.scores[0].cpu().numpy()

# Optional: slice the 33 Roboflow standard floor landmarks
rf33_xy = xy[model.config.roboflow33_indices]
```

## Edge Inference (ONNX Runtime / TensorRT)

```python
import numpy as np
import onnxruntime as ort
from PIL import Image

sess = ort.InferenceSession("model.onnx", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
im = Image.open("frame.jpg").convert("RGB").resize(({w}, {h}), Image.BILINEAR)
x = (np.asarray(im, np.float32) / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
coords_norm, scores, _ = sess.run(None, {{"pixel_values": x.transpose(2, 0, 1)[None].astype(np.float32)}})
```

## License

This model is a fine-tuned derivative of Meta's **DINOv3** (`{backbone}`) and is distributed under
the **DINOv3 License** (commercial use permitted subject to Meta's DINOv3 License terms).
"""


def export_onnx(model, onnx_path: Path, *, opset: int = 18, verify: bool = True) -> dict[str, float]:
    import torch

    from .hf_model.modeling_dinov3_court import ONNXCourtWrapper

    model.eval().cpu().float()
    wrapper = ONNXCourtWrapper(model).eval()
    w, h = int(model.config.input_width), int(model.config.input_height)
    dummy = torch.randn(1, 3, h, w, dtype=torch.float32)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(onnx_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["pixel_values"],
        output_names=["coords", "scores", "heatmaps"],
        dynamic_axes={
            "pixel_values": {0: "batch"},
            "coords": {0: "batch"},
            "scores": {0: "batch"},
            "heatmaps": {0: "batch"},
        },
    )

    report = {"onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2)}
    if verify:
        try:
            import onnxruntime as ort

            with torch.no_grad():
                pt_coords, pt_scores, _ = wrapper(dummy)
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            ort_coords, ort_scores, _ = sess.run(None, {"pixel_values": dummy.numpy()})
            report["max_abs_diff_coords"] = float(np.max(np.abs(pt_coords.numpy() - ort_coords)))
            report["max_abs_diff_scores"] = float(np.max(np.abs(pt_scores.numpy() - ort_scores)))
        except ImportError:
            report["onnx_verify"] = -1.0
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Package DINOv3 57-kp court model for HF Hub and ONNX.")
    ap.add_argument("--checkpoint", type=Path, required=True, help="Input HF checkpoint dir (e.g. runs/.../best_hf)")
    ap.add_argument("--out", type=Path, required=True, help="Output release folder")
    ap.add_argument("--repo-id", type=str, default="nyamkhuu/sim2rim-court-57kp-edge")
    ap.add_argument("--metrics", type=Path, default=None, help="Optional best_metrics.json to embed in README.md")
    ap.add_argument("--skip-onnx", action="store_true")
    ap.add_argument("--verify-onnx", action="store_true")
    ap.add_argument("--opset", type=int, default=18)
    ap.add_argument("--push-to-hub", action="store_true", help="Upload output folder to Hugging Face Hub")
    args = ap.parse_args()

    from .hf_model import DINOv3CourtKeypointModel
    from .train import save_hf_checkpoint

    model = DINOv3CourtKeypointModel.from_pretrained(args.checkpoint)
    save_hf_checkpoint(model, args.out)

    metrics = json.loads(args.metrics.read_text()) if (args.metrics and args.metrics.is_file()) else None
    (args.out / "README.md").write_text(build_model_card(args.repo_id, model.config.to_dict(), metrics))

    if not args.skip_onnx:
        rep = export_onnx(model, args.out / "model.onnx", opset=args.opset, verify=args.verify_onnx)
        print(f"[export_hf] ONNX exported -> {args.out / 'model.onnx'} ({rep})")

    if args.push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.repo_id, repo_type="model", exist_ok=True)
        api.upload_folder(folder_path=str(args.out), repo_id=args.repo_id, repo_type="model")
        print(f"[export_hf] Pushed to https://huggingface.co/{args.repo_id}")
    else:
        print(f"[export_hf] Release bundle ready at {args.out}")


if __name__ == "__main__":
    main()
