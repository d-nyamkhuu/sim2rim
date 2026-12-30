"""Sim2Rim-Omni: Unified streaming multi-task DINOv3 model.

Jointly predicts in a single DINOv3 backbone pass per frame:
  1. 57 extended court + 3D hoop keypoints (for full 3D camera calibration)
  2. NMS-free 4-class object detections (player, referee, rim, ball)
  3. 3-frame streaming temporal ball heatmap & visibility/occlusion state
"""
