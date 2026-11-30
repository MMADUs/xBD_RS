# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

import torch
import torch.nn as nn
from transformers import SegformerForSemanticSegmentation

from src.modules.fuse_head import LocalizationHead, DamageHead


class SegFormer(nn.Module):
    def __init__(self, checkpoint="nvidia/mit-b2"):
        super().__init__()
        self.model = SegformerForSemanticSegmentation.from_pretrained(checkpoint)

        self.out_channels = self.model.decode_head.classifier.in_channels
        self.model.decode_head.classifier = nn.Identity()

    def forward(self, x):
        return self.model(pixel_values=x).logits


@torch.inference_mode()
def test_given_size(B, H, W):
    model = SegFormer()

    local_head = LocalizationHead(feat_module=model).eval()
    damage_head = DamageHead(feat_module=model, num_classes=5).eval()

    pre_x = torch.randn(B, 3, H, W)
    post_x = torch.randn(B, 3, H, W)

    local_y = local_head(pre_x)
    damage_y = damage_head(torch.cat([pre_x, post_x], dim=1))

    print("local head out shape:", local_y.shape)
    print("damage head out shape:", damage_y.shape)


if __name__ == "__main__":
    print("full size test:")
    test_given_size(B=2, H=1024, W=1024)

    print("quartile size test:")
    test_given_size(B=2, H=512, W=512)
