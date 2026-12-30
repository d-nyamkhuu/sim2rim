"""Serve the Baseline WebGPU viewer and its model assets over local HTTP."""
from __future__ import annotations

import argparse
import json
import mimetypes
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

VIEWER_DIR = Path(__file__).resolve().parent


def make_handler(models_dir: Path):
    models_dir = models_dir.resolve()
    static_files = {
        "index.html", "studio.css", "studio.js", "court_view.js", "court_overlay.js", "diagnostics.js",
        "court_specs.js", "webgpu_backend.js", "ball3d_lifter.js", "pages-models.json", "autoprofile.js",
    }
    clips_dir = (models_dir.parent / "showcase_clips").resolve()
    profile_path = (models_dir.parent / "last_webgpu_profile.json").resolve()

    class StudioHandler(SimpleHTTPRequestHandler):
        def end_headers(self) -> None:
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
            clean_path = self.path.split("?", 1)[0]
            if not clean_path.endswith(".onnx"):
                self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def do_POST(self) -> None:
            path = urlsplit(self.path).path
            if path == "/api/profile":
                length = int(self.headers.get("Content-Length", "0") or 0)
                body = self.rfile.read(length) if length > 0 else b"{}"
                profile_path.parent.mkdir(parents=True, exist_ok=True)
                profile_path.write_bytes(body)
                self._send_json({"ok": True, "bytes": len(body)})
                return
            self.send_error(404)

        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path == "/api/version":
                parts = []
                for p in sorted(VIEWER_DIR.iterdir()):
                    if p.is_file() and p.name in static_files:
                        parts.append(f"{p.name}:{p.stat().st_mtime_ns}")
                if models_dir.is_dir():
                    for p in sorted(models_dir.glob("*.onnx")):
                        parts.append(f"{p.name}:{p.stat().st_mtime_ns}")
                self._send_json({"version": "|".join(parts)})
                return
            if path == "/api/models":
                court_models = []
                def _ver_url(fname: str) -> str:
                    p = models_dir / fname
                    return f"/models/{fname}?v={p.stat().st_mtime_ns}"

                v8_step32 = _ver_url("omni_v8_640_ball_step_fp32.onnx") if (models_dir / "omni_v8_640_ball_step_fp32.onnx").is_file() else None
                v8_step16 = _ver_url("omni_v8_640_ball_step_fp16.onnx") if (models_dir / "omni_v8_640_ball_step_fp16.onnx").is_file() else None
                v8_courtdet16 = _ver_url("omni_v8_640_court_det_fp16.onnx") if (models_dir / "omni_v8_640_court_det_fp16.onnx").is_file() else None
                v7_step32 = _ver_url("omni_v7_640_ball_step_fp32.onnx") if (models_dir / "omni_v7_640_ball_step_fp32.onnx").is_file() else None
                v7_step16 = _ver_url("omni_v7_640_ball_step_fp16.onnx") if (models_dir / "omni_v7_640_ball_step_fp16.onnx").is_file() else None
                v6_step32 = _ver_url("omni_v6_640_ball_step_fp32.onnx") if (models_dir / "omni_v6_640_ball_step_fp32.onnx").is_file() else None
                v6_step16 = _ver_url("omni_v6_640_ball_step_fp16.onnx") if (models_dir / "omni_v6_640_ball_step_fp16.onnx").is_file() else None
                v5_step32 = _ver_url("omni_v5_640_ball_step_fp32.onnx") if (models_dir / "omni_v5_640_ball_step_fp32.onnx").is_file() else None
                v5_step16 = _ver_url("omni_v5_640_ball_step_fp16.onnx") if (models_dir / "omni_v5_640_ball_step_fp16.onnx").is_file() else None
                v2_step32 = _ver_url("omni_v2_640_ball_step_fp32.onnx") if (models_dir / "omni_v2_640_ball_step_fp32.onnx").is_file() else None
                v2_step16 = _ver_url("omni_v2_640_ball_step_fp16.onnx") if (models_dir / "omni_v2_640_ball_step_fp16.onnx").is_file() else None
                ball_step32 = _ver_url("omni_640_ball_step_fp32.onnx") if (models_dir / "omni_640_ball_step_fp32.onnx").is_file() else None
                ball_step16 = _ver_url("omni_640_ball_step_fp16.onnx") if (models_dir / "omni_640_ball_step_fp16.onnx").is_file() else None
                for cand, w, h, label, is_omni, step_url in (
                    ("omni_v8_640_full_fp16.onnx", 640, 384, "Sim2Rim-Omni v8 640×384 FP16 (TrackNetV5 MDD · Real-NBA)", True, v8_step16),
                    ("omni_v8_640_full_fp32.onnx", 640, 384, "Sim2Rim-Omni v8 640×384 FP32 (TrackNetV5 MDD · Exact)", True, v8_step32),
                    ("omni_v7_640_full_fp16.onnx", 640, 384, "Sim2Rim-Omni v7 640×384 FP16 (Real-NBA Bridge · Top5 MHT)", True, v7_step16),
                    ("omni_v7_640_full_fp32.onnx", 640, 384, "Sim2Rim-Omni v7 640×384 FP32 (Real-NBA Bridge · Exact)", True, v7_step32),
                    ("omni_v6_640_full_fp16.onnx", 640, 384, "Sim2Rim-Omni v6 640×384 FP16 (GlobalAttn · Top5 MHT)", True, v6_step16),
                    ("omni_v6_640_full_fp32.onnx", 640, 384, "Sim2Rim-Omni v6 640×384 FP32 (GlobalAttn · Exact)", True, v6_step32),
                    ("omni_v5_640_full_fp16.onnx", 640, 384, "Sim2Rim-Omni v5 640×384 FP16 (TrackNet 320×192 · 3Hz Mem)", True, v5_step16),
                    ("omni_v5_640_full_fp32.onnx", 640, 384, "Sim2Rim-Omni v5 640×384 FP32 (TrackNet 320×192 · Exact)", True, v5_step32),
                    ("omni_v2_640_full_fp16.onnx", 640, 384, "Sim2Rim-Omni v3 640×384 FP16 (512bb · Long-Mem)", True, v2_step16),
                    ("omni_v2_640_full_fp32.onnx", 640, 384, "Sim2Rim-Omni v3 640×384 FP32 (512bb · Exact)", True, v2_step32),
                    ("omni_640_full_fp16.onnx", 640, 384, "Sim2Rim-Omni v1 640×384 FP16 (384bb · Fast)", True, ball_step16),
                    ("omni_640_full_fp32.onnx", 640, 384, "Sim2Rim-Omni v1 640×384 FP32 (384bb)", True, ball_step32),
                    ("omni_edge_fp32.onnx", 640, 384, "Sim2Rim-Omni v1 640×384 FP32 (Baseline)", True, None),
                    ("court_320_o17_fp32.onnx", 320, 192, "Court 320×192 FP32 (38+ FPS)", False, None),
                    ("court_384_o17_fp32.onnx", 384, 224, "Court 384×224 FP32 (Sharp)", False, None),
                    ("court_512_o17_fp32.onnx", 512, 288, "Court 512×288 FP32 (HD Fast)", False, None),
                    ("court_384_o17_fp16.onnx", 384, 224, "Court 384×224 FP16", False, None),
                ):
                    if (models_dir / cand).is_file():
                        entry = {
                            "url": _ver_url(cand), "w": w, "h": h, "label": label,
                            "is_omni": is_omni, "ball_step_url": step_url,
                        }
                        if cand == "omni_v8_640_full_fp16.onnx" and v8_courtdet16:
                            entry["court_det_url"] = v8_courtdet16
                        court_models.append(entry)
                yolo_models = []
                for cand, w, h, label in (
                    ("yolo11n_seg_640_fp32.onnx", 640, 384, "YOLO11n-seg 640×384 FP32 (HD)"),
                    ("yolo11n_seg_480_fp32.onnx", 480, 288, "YOLO11n-seg 480×288 FP32 (Fast)"),
                    ("yolo11n_seg_384_fp32.onnx", 384, 224, "YOLO11n-seg 384×224 FP32"),
                    ("yolo26n_seg_384_fp32.onnx", 384, 224, "YOLO26n-seg 384×224 FP32"),
                ):
                    if (models_dir / cand).is_file():
                        yolo_models.append({"url": f"/models/{cand}", "w": w, "h": h, "label": label})
                court = court_models[0]["url"] if court_models else None
                cw = court_models[0]["w"] if court_models else 512
                ch = court_models[0]["h"] if court_models else 288
                yolo = yolo_models[0]["url"] if yolo_models else None
                yw = yolo_models[0]["w"] if yolo_models else 480
                yh = yolo_models[0]["h"] if yolo_models else 288
                ball3d_json_url = _ver_url("ball3d_lifter.json") if (models_dir / "ball3d_lifter.json").is_file() else None
                ball3d_bin_url = _ver_url("ball3d_lifter.bin") if (models_dir / "ball3d_lifter.bin").is_file() else None
                ball_models = []
                mono_roi224 = _ver_url("monotrack_nba_roi224_fp16.onnx") if (models_dir / "monotrack_nba_roi224_fp16.onnx").is_file() else None
                for cand, w, h, label in (
                    ("monotrack_nba_fp16.onnx", 512, 288, "Ball: MonoTrack-NBA 512×288 FP16 (Best · Fast ROI)"),
                    ("monotrack_nba_fp32.onnx", 512, 288, "Ball: MonoTrack-NBA 512×288 FP32 (Exact · 3-Frame)"),
                    ("wasb_nba_fp16.onnx", 512, 288, "Ball: WASB-NBA 512×288 FP16 (HRNet · 3-Frame)"),
                    ("restracknetv2_nba_fp16.onnx", 512, 288, "Ball: ResTrackNetV2-NBA 512×288 FP16 (Fastest · 3-Frame)"),
                ):
                    if (models_dir / cand).is_file():
                        bm = {"url": _ver_url(cand), "w": w, "h": h, "label": label}
                        if cand == "monotrack_nba_fp16.onnx" and mono_roi224:
                            bm["roi_url"] = mono_roi224
                            bm["roi_w"] = 224
                            bm["roi_h"] = 144
                        ball_models.append(bm)
                ball_models.append({"url": "", "w": 640, "h": 384, "label": "Ball: Built-in Omni BallStep"})
                self._send_json({
                    "court_onnx": court, "court_w": cw, "court_h": ch,
                    "court_models": court_models,
                    "yolo_onnx": yolo, "yolo_w": yw, "yolo_h": yh,
                    "yolo_models": yolo_models,
                    "ball_models": ball_models,
                    "ball3d_json_url": ball3d_json_url,
                    "ball3d_bin_url": ball3d_bin_url,
                })
                return

            super().do_GET()

        def _send_json(self, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def translate_path(self, path: str) -> str:
            clean = unquote(urlsplit(path).path)
            if clean.startswith("/models/"):
                name = clean.removeprefix("/models/")
                if name == Path(name).name and Path(name).suffix in {".onnx", ".bin", ".json"}:
                    return str(models_dir / name)
            if clean.startswith("/clips/"):
                name = clean.removeprefix("/clips/")
                if name == Path(name).name and Path(name).suffix in {".mp4", ".webm", ".jpg", ".png"}:
                    return str(clips_dir / name)
            name = clean.removeprefix("/") or "index.html"
            return str(VIEWER_DIR / (name if name in static_files else ".unavailable"))

        def guess_type(self, path: str) -> str:
            if path.endswith(".onnx"):
                return "application/octet-stream"
            if path.endswith(".js"):
                return "application/javascript"
            return mimetypes.guess_type(path)[0] or "application/octet-stream"

    return StudioHandler


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve Baseline Court Replay locally.")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--models-dir", type=Path, default=Path("out/court_kp_edge/web_models"))
    args = ap.parse_args()

    args.models_dir.mkdir(parents=True, exist_ok=True)
    handler = make_handler(args.models_dir)
    srv = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Baseline Court Replay running at http://{args.host}:{args.port}/")
    print(f"  models : {args.models_dir.resolve()}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
