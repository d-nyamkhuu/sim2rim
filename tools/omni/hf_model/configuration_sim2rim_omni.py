"""Hugging Face PretrainedConfig for Sim2Rim-Omni unified multi-task DINOv3 model.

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

DEFAULT_DET_CLASSES: list[str] = ["player", "referee", "rim", "ball"]
DEFAULT_BALL_VIS_CLASSES: list[str] = ["out_of_frame", "clear", "hard_blur", "occluded"]


class Sim2RimOmniConfig(PretrainedConfig):
    """Configuration for the unified streaming multi-task DINOv3 model."""

    model_type = "sim2rim_omni"

    def __init__(
        self,
        backbone_config: dict[str, Any] | PretrainedConfig | None = None,
        backbone_name_or_path: str = "facebook/dinov3-convnext-tiny-pretrain-lvd1689m",
        # Input resolutions: full-res for High-Res Motion Stem, compact res for DINOv3 backbone
        input_width: int = 640,
        input_height: int = 384,
        backbone_width: int = 384,
        backbone_height: int = 224,
        # Shared FPN & task heads
        fpn_dim: int = 128,
        stem_dim: int = 32,
        num_keypoints: int = 57,
        # Head 2: NMS-free query Box-DETR
        num_det_classes: int = 4,
        num_queries: int = 64,
        det_dim: int = 192,
        det_heads: int = 6,
        det_ffn_dim: int = 512,
        det_decoder_layers: int = 3,
        # Head 3: Streaming Temporal Ball Tracker + Long-Horizon ConvGRU Memory
        ball_feat_dim: int = 32,
        ball_hidden_dim: int = 64,
        ball_mem_dim: int = 32,
        ball_use_pixel_diff: bool = False,
        ball_use_mdd: bool = False,
        ball_fuse_det_ball: bool = False,
        ball_use_global_attn: bool = False,
        ball_topk_peaks: int = 0,
        num_ball_vis_classes: int = 4,
        # Eval soft-argmax window
        eval_local_window_radius: int = 5,
        # Metadata
        keypoint_names: list[str] | None = None,
        roboflow33_indices: list[int] | None = None,
        det_class_names: list[str] | None = None,
        ball_vis_names: list[str] | None = None,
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
        self.input_width = int(input_width)
        self.input_height = int(input_height)
        self.backbone_width = int(backbone_width)
        self.backbone_height = int(backbone_height)
        self.fpn_dim = int(fpn_dim)
        self.stem_dim = int(stem_dim)
        self.num_keypoints = int(num_keypoints)
        self.num_det_classes = int(num_det_classes)
        self.num_queries = int(num_queries)
        self.det_dim = int(det_dim)
        self.det_heads = int(det_heads)
        self.det_ffn_dim = int(det_ffn_dim)
        self.det_decoder_layers = int(det_decoder_layers)
        self.ball_feat_dim = int(ball_feat_dim)
        self.ball_hidden_dim = int(ball_hidden_dim)
        self.ball_mem_dim = int(ball_mem_dim)
        self.ball_use_pixel_diff = bool(ball_use_pixel_diff)
        self.ball_use_mdd = bool(ball_use_mdd)
        self.ball_fuse_det_ball = bool(ball_fuse_det_ball)
        self.ball_use_global_attn = bool(ball_use_global_attn)
        self.ball_topk_peaks = int(ball_topk_peaks)
        self.num_ball_vis_classes = int(num_ball_vis_classes)
        self.eval_local_window_radius = int(eval_local_window_radius)
        self.keypoint_names = (
            list(keypoint_names) if keypoint_names is not None else list(DEFAULT_EXT57_NAMES[:num_keypoints])
        )
        self.roboflow33_indices = (
            list(roboflow33_indices) if roboflow33_indices is not None else list(DEFAULT_ROBOFLOW33_INDICES)
        )
        self.det_class_names = (
            list(det_class_names) if det_class_names is not None else list(DEFAULT_DET_CLASSES[:num_det_classes])
        )
        self.ball_vis_names = (
            list(ball_vis_names) if ball_vis_names is not None else list(DEFAULT_BALL_VIS_CLASSES[:num_ball_vis_classes])
        )
        self.image_mean = list(image_mean) if image_mean is not None else [0.485, 0.456, 0.406]
        self.image_std = list(image_std) if image_std is not None else [0.229, 0.224, 0.225]

    def build_backbone_config(self) -> PretrainedConfig:
        if self.backbone_config is None:
            raise ValueError(
                "Sim2RimOmniConfig.backbone_config is None; initialize via Sim2RimOmniModel.from_backbone(...)."
            )
        cfg_dict = dict(self.backbone_config)
        model_type = cfg_dict.pop("model_type")
        return AutoConfig.for_model(model_type, **cfg_dict)
