"""Production CLI entry point for module and console invocations."""


def main():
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
