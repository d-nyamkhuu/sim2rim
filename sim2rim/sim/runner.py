"""Compatibility imports for callers of the production simulation entry point."""

from ..bridge import DEFENSE_SCHEMES, OUTCOMES, START_MODES, simulate
from .events import EventNotFound

__all__ = ["DEFENSE_SCHEMES", "OUTCOMES", "START_MODES", "EventNotFound", "simulate"]
