# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.modules.fuse_head import LocalizationHead, DamageHead


class DINOv2(nn.Module):
    def __init__(self):
        super().__init__()
        # freeze DINO backbone
        self.encoder = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
        self.encoder.requires_grad_(False)
        self.encoder.eval()

        self.out_channels = 128

        self.decoder = nn.Sequential(
            nn.Conv2d(self.encoder.embed_dim, self.out_channels, kernel_size=1),
            nn.GroupNorm(8, self.out_channels),
            nn.GELU(),
            nn.Conv2d(self.out_channels, self.out_channels, kernel_size=3, padding=1),
            nn.GELU(),
        )

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, x):
        H, W = x.size(2), x.size(3)

        patch_size = 14
        resized_size = (H + (-H) % patch_size, W + (-W) % patch_size)

        if resized_size != (H, W):
            x = F.interpolate(
                x,
                size=resized_size,
                mode="bilinear",
                align_corners=False,
            )

        with torch.no_grad():
            features = self.encoder.get_intermediate_layers(
                x,
                n=1,
                reshape=True,
            )[0]

        return self.decoder(features)


@torch.inference_mode()
def test_given_size(B, H, W):
    model = DINOv2()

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