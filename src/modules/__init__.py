# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

"""
Model architectures, fusion heads, and losses for the xBD experiments.

The package exposes the shared two-stage components while loading optional
transformer backbones only when they are requested.
"""

from src.modules.deeplab_v3p import DeepLabV3Plus
from src.modules.fuse_head import DamageHead, LocalizationHead
from src.modules.unet import UNet
from src.modules.dino_v2 import DINOv2
from src.modules.segformer import SegFormer
from src.modules.loss import LocalizationLoss, SegmentationLoss

__all__ = [
    "DINOv2",
    "DamageHead",
    "DeepLabV3Plus",
    "LocalizationHead",
    "LocalizationLoss",
    "SegFormer",
    "SegmentationLoss",
    "UNet",
]
