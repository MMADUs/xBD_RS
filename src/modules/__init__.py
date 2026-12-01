# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

"""
Model architectures, fusion heads, and losses for the xBD experiments.

The package exposes the shared two-stage components while loading optional
transformer backbones only when they are requested.
"""

from src.modules.deeplab_v3p import DeepLabV3Plus
from src.modules.fuse_head import DamageHead, LocalizationHead
from src.modules.unet import UNet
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


def __getattr__(name):
    if name == "DINOv2":
        from src.modules.dino_v2 import DINOv2

        return DINOv2

    if name == "SegFormer":
        from src.modules.segformer import SegFormer

        return SegFormer

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
