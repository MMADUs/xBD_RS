# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

"""
Prediction heads for localization and Siamese damage segmentation.

The localization head processes pre-disaster features, while the damage head
fuses shared-weight pre-disaster and post-disaster features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalizationHead(nn.Module):
    def __init__(self, feat_module):
        super().__init__()
        self.feat_module = feat_module
        self.head = nn.Conv2d(feat_module.out_channels, 1, kernel_size=1)

    def _extract_features(self, image):
        if hasattr(self.feat_module, "forward_features"):
            return self.feat_module.forward_features(image)

        return self.feat_module(image)

    def forward(self, pre):
        H, W = pre.size(2), pre.size(3)

        logits = self.head(self._extract_features(pre))

        return F.interpolate(
            logits,
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )


class DamageHead(nn.Module):
    def __init__(self, feat_module, num_classes=5):
        super().__init__()
        self.feat_module = feat_module
        self.head = nn.Conv2d(
            feat_module.out_channels * 2,
            num_classes,
            kernel_size=1,
        )

    def _extract_features(self, image):
        if hasattr(self.feat_module, "forward_features"):
            return self.feat_module.forward_features(image)

        return self.feat_module(image)

    def forward(self, x):
        if x.shape[1] != 6:
            raise ValueError(
                "DamageHead expects concatenated pre/post RGB images "
                f"with 6 channels, got {x.shape[1]}"
            )

        pre, post = x.split(3, dim=1)

        H, W = pre.size(2), pre.size(3)

        pre_feat = self._extract_features(pre)
        post_feat = self._extract_features(post)

        logits = self.head(torch.cat([pre_feat, post_feat], dim=1))

        return F.interpolate(
            logits,
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )
