"""Rendering backend protocol and local / multi-GPU implementation."""
from .base import RenderBackend, get_backend
from .local import LocalBackend

__all__ = ["LocalBackend", "RenderBackend", "get_backend"]
