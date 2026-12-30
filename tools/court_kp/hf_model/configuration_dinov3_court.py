"""Hugging Face PretrainedConfig for DINOv3 57-keypoint basketball court detection.

Self-contained so it can be copied directly into a Hugging Face Hub model repository
and loaded with ``AutoConfig.from_pretrained(..., trust_remote_code=True)``.
"""
from __future__ import annotations

from typing import Any

from transformers import AutoConfig, PretrainedConfig

DEFAULT_EXT57_NAMES: list[str] = [
    "corner_near_L", "corner_far_L", "corner_near_R", "corner_far_R",
    "midcourt_near", "midcourt_far", "center",
    "center_circle_near", "center_circle_far", "center_circle_L", "center_circle_R",
    "baseline_center_L", "lane_baseline_near_L", "lane_baseline_far_L",
    "elbow_near_L", "elbow_far_L", "ft_line_center_L", "ft_circle_top_L",
    "three_corner_baseline_near_L", "three_corner_baseline_far_L",
    "three_arc_start_near_L", "three_arc_start_far_L", "three_top_L",
    "three_wing_near_L", "three_wing_far_L", "restricted_top_L", "basket_floor_L",
    "sideline_hash_near_L", "sideline_hash_far_L",
    "rim_center_L", "backboard_top_near_L", "backboard_top_far_L",
    "backboard_bottom_near_L", "backboard_bottom_far_L",
    "baseline_center_R", "lane_baseline_near_R", "lane_baseline_far_R",
    "elbow_near_R", "elbow_far_R", "ft_line_center_R", "ft_circle_top_R",
    "three_corner_baseline_near_R", "three_corner_baseline_far_R",
    "three_arc_start_near_R", "three_arc_start_far_R", "three_top_R",
    "three_wing_near_R", "three_wing_far_R", "restricted_top_R", "basket_floor_R",
    "sideline_hash_near_R", "sideline_hash_far_R",
    "rim_center_R", "backboard_top_near_R", "backboard_top_far_R",
    "backboard_bottom_near_R", "backboard_bottom_far_R",
]

DEFAULT_ROBOFLOW33_INDICES: list[int] = [
    1, 19, 13, 12, 18, 0, 26, 21, 20, 15, 16, 14, 28, 22, 27,
    5, 6, 4,
    51, 45, 50, 38, 39, 37, 44, 43, 49, 3, 42, 36, 35, 41, 2,
]


class DINOv3CourtConfig(PretrainedConfig):
    """Configuration for a DINOv3 (ConvNeXt or ViT) 57-keypoint court detector."""

    model_type = "dinov3_court_keypoints"

    def __init__(
        self,
        backbone_config: dict[str, Any] | PretrainedConfig | None = None,
        backbone_name_or_path: str = "facebook/dinov3-convnext-tiny-pretrain-lvd1689m",
        num_keypoints: int = 57,
        decoder_dim: int = 192,
        input_width: int = 640,
        input_height: int = 384,
        heatmap_stride: int = 4,
        vit_feature_layers: list[int] | None = None,
        keypoint_names: list[str] | None = None,
        roboflow33_indices: list[int] | None = None,
        image_mean: list[float] | None = None,
        image_std: list[float] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if isinstance(backbone_config, PretrainedConfig):
            self.backbone_config = backbone_config.to_dict()
        elif isinstance(backbone_config, dict):
            self.backbone_config = dict(backbone_config)
        else:
            self.backbone_config = None
        self.backbone_name_or_path = backbone_name_or_path
        self.num_keypoints = int(num_keypoints)
        self.decoder_dim = int(decoder_dim)
        self.input_width = int(input_width)
        self.input_height = int(input_height)
        self.heatmap_stride = int(heatmap_stride)
        self.vit_feature_layers = vit_feature_layers
        self.keypoint_names = list(keypoint_names) if keypoint_names is not None else list(DEFAULT_EXT57_NAMES[:num_keypoints])
        self.roboflow33_indices = (
            list(roboflow33_indices) if roboflow33_indices is not None else list(DEFAULT_ROBOFLOW33_INDICES)
        )
        self.image_mean = list(image_mean) if image_mean is not None else [0.485, 0.456, 0.406]
        self.image_std = list(image_std) if image_std is not None else [0.229, 0.224, 0.225]

    def build_backbone_config(self) -> PretrainedConfig:
        if self.backbone_config is None:
            raise ValueError(
                "DINOv3CourtConfig.backbone_config is None; initialize via "
                "DINOv3CourtKeypointModel.from_backbone(...) or populate backbone_config."
            )
        cfg_dict = dict(self.backbone_config)
        model_type = cfg_dict.pop("model_type")
        return AutoConfig.for_model(model_type, **cfg_dict)
