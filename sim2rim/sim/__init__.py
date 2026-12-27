"""Simulation entry point and production event vocabulary."""

__all__ = ["simulate"]


def __getattr__(name):
    if name == "simulate":
        from ..bridge import simulate

        return simulate
    raise AttributeError(name)
