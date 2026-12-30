"""Self-contained Hugging Face model package for Sim2Rim-Omni."""
from .configuration_sim2rim_omni import (
    DEFAULT_DET_CLASSES,
    DEFAULT_EXT57_NAMES,
    DEFAULT_ROBOFLOW33_INDICES,
    Sim2RimOmniConfig,
)
from .modeling_sim2rim_omni import (
    ONNXOmniStreamingWrapper,
    Sim2RimOmniModel,
    Sim2RimOmniOutput,
)

__all__ = [
    "DEFAULT_DET_CLASSES",
    "DEFAULT_EXT57_NAMES",
    "DEFAULT_ROBOFLOW33_INDICES",
    "ONNXOmniStreamingWrapper",
    "Sim2RimOmniConfig",
    "Sim2RimOmniModel",
    "Sim2RimOmniOutput",
]
