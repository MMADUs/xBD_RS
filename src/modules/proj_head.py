# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

"""
Prediction heads for localization and Siamese damage segmentation.

The localization head processes pre-disaster features, while the damage head
fuses shared-weight pre-disaster and post-disaster features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_count(channels, maximum=8):
    """
    Return the largest useful GroupNorm group count for ``channels``.
    """
    for groups in range(min(maximum, channels), 0, -1):
        if channels % groups == 0:
            return groups

    return 1


class LocalizationHead(nn.Module):
    def __init__(self, feat_module, hidden_channels=None, dropout=0.1):
        super().__init__()
        self.feat_module = feat_module

        if hidden_channels is None:
            hidden_channels = feat_module.out_channels

        self.head = nn.Sequential(
            nn.Conv2d(
                feat_module.out_channels,
                hidden_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(_group_count(hidden_channels), hidden_channels),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )

    def forward(self, pre):
        H, W = pre.size(2), pre.size(3)

        logits = self.head(self.feat_module(pre))

        return F.interpolate(
            logits,
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )


class DamageHead(nn.Module):
    def __init__(
        self,
        feat_module,
        num_classes=5,
        hidden_channels=None,
        dropout=0.1,
    ):
        super().__init__()
        self.feat_module = feat_module

        if hidden_channels is None:
            hidden_channels = feat_module.out_channels

        self.head = nn.Sequential(
            nn.Conv2d(
                feat_module.out_channels * 2,
                hidden_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(_group_count(hidden_channels), hidden_channels),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(_group_count(hidden_channels), hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, num_classes, kernel_size=1),
        )

    def forward(self, x):
        if x.shape[1] != 6:
            raise ValueError(
                "DamageHead expects concatenated pre/post RGB images "
                f"with 6 channels, got {x.shape[1]}"
            )

        pre, post = x.split(3, dim=1)

        H, W = pre.size(2), pre.size(3)

        pre_feat = self.feat_module(pre)
        post_feat = self.feat_module(post)

        logits = self.head(torch.cat([pre_feat, post_feat], dim=1))

        return F.interpolate(
            logits,
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )
