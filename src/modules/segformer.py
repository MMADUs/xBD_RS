# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

"""
SegFormer feature extraction for two-stage building damage segmentation.

The module builds a MiT-B2 encoder and lightweight decoder from local
configuration or optional locally cached pretrained weights.
"""

import torch
import torch.nn as nn
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from src.modules.fuse_head import LocalizationHead, DamageHead


class SegFormer(nn.Module):
    """
    MiT-B2 feature extractor for the two-stage segmentation heads.

    Random initialization is the offline default. Set ``pretrained=True`` and
    provide a local checkpoint directory to load cached weights without network
    access.
    """

    def __init__(
        self,
        pretrained=False,
        checkpoint="nvidia/mit-b2",
        local_files_only=True,
    ):
        super().__init__()

        if pretrained:
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                checkpoint,
                local_files_only=local_files_only,
            )
        else:
            config = SegformerConfig(
                depths=[3, 4, 6, 3],
                hidden_sizes=[64, 128, 320, 512],
                decoder_hidden_size=768,
                num_attention_heads=[1, 2, 5, 8],
                sr_ratios=[8, 4, 2, 1],
            )
            self.model = SegformerForSemanticSegmentation(config)

        self.out_channels = self.model.config.decoder_hidden_size
        self.model.decode_head.classifier = nn.Identity()

    def forward(self, x):
        return self.model(pixel_values=x).logits


@torch.inference_mode()
def test_given_size(B, H, W):
    model = SegFormer(pretrained=False)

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
