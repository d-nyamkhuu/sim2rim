"""CLI wrapper around `sim2rim.export.verify.verify_clip` (also available via `sim2rim verify`)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim2rim.export.verify import verify_clip

if __name__ == "__main__":
    clip_dir = sys.argv[1]
    frame = int(sys.argv[2]) if len(sys.argv) > 2 else None
    rep = verify_clip(clip_dir, redraw_frame=frame)
    sys.exit(0 if rep.ok else 1)
