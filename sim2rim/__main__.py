"""Production CLI entry point for module and console invocations."""
import sys


def main():
    if sys.argv[1:2] == ["inspect"]:
        # Native recordings need only NumPy. The full CLI below imports the production extra.
        from .engine.__main__ import main as inspect
        return inspect()
    try:
        from .cli import main as run
    except ModuleNotFoundError as exc:
        if exc.name not in {"PIL", "cv2", "scipy", "trimesh", "pycocotools"}:
            raise
        raise SystemExit(
            f"sim2rim needs the production extra (missing {exc.name}). "
            "Run uv sync in a checkout or reinstall the wheel with [production]."
        ) from None
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
