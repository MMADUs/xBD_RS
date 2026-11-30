# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalizationHead(nn.Module):
    def __init__(self, feat_module):
        super().__init__()
        self.feat_module = feat_module
        self.head = nn.Conv2d(256, 1, kernel_size=1)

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
    def __init__(self, feat_module, num_classes=5):
        super().__init__()
        self.feat_module = feat_module
        self.head = nn.Conv2d(512, num_classes, kernel_size=1)

    def forward(self, x):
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
