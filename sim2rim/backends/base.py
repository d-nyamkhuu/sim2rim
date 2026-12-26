"""Render backend protocol and registry."""
from __future__ import annotations

from typing import Protocol


class RenderBackend(Protocol):
    def run_clips(self, jobs: list[tuple], *, phase: str = "all", progress=print) -> list[tuple[str, str | None]]: ...


def get_backend(name: str = "local", **options) -> RenderBackend:
    if name == "local":
        from .local import LocalBackend
        return LocalBackend(**options)
    raise ValueError(f"Unknown backend {name!r}. Choose 'local'.")
