# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

"""
DINOv2 feature extraction for two-stage building damage segmentation.

The module supports offline random initialization, optional local pretrained
weights, and spatial feature decoding for localization and damage prediction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Dinov2Config, Dinov2Model

from src.modules.proj_head import LocalizationHead, DamageHead


class DINOv2(nn.Module):
    """
    DINOv2-S feature extractor with an offline random-initialization path.

    Set ``pretrained=True`` and provide a local checkpoint directory to use
    cached weights. A randomly initialized encoder remains trainable by default.
    """

    def __init__(
        self,
        pretrained=False,
        checkpoint="facebook/dinov2-small",
        local_files_only=True,
        freeze_encoder=False,
        feature_layers=(3, 6, 9, 12),
    ):
        super().__init__()

        if pretrained:
            self.encoder = Dinov2Model.from_pretrained(
                checkpoint,
                local_files_only=local_files_only,
            )
        else:
            config = Dinov2Config(
                image_size=518,
                patch_size=14,
                hidden_size=384,
                num_hidden_layers=12,
                num_attention_heads=6,
                mlp_ratio=4,
            )
            self.encoder = Dinov2Model(config)

        self.freeze_encoder = freeze_encoder
        self.patch_size = self.encoder.config.patch_size

        self.feature_layers = tuple(feature_layers)

        if not self.feature_layers:
            raise ValueError(
                "feature_layers must contain at least one transformer block"
            )

        if tuple(sorted(set(self.feature_layers))) != self.feature_layers:
            raise ValueError("feature_layers must be unique and ordered")

        if self.feature_layers[0] < 1 or self.feature_layers[-1] > len(
            self.encoder.encoder.layer
        ):
            raise ValueError(
                "feature_layers must refer to transformer blocks in the range "
                f"1..{len(self.encoder.encoder.layer)}, got {self.feature_layers}"
            )

        if self.freeze_encoder:
            self.encoder.requires_grad_(False)
            self.encoder.eval()

        self.out_channels = 128
        projection_channels = 64

        self.layer_projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        self.encoder.config.hidden_size,
                        projection_channels,
                        kernel_size=1,
                        bias=False,
                    ),
                    nn.GroupNorm(8, projection_channels),
                    nn.GELU(),
                )
                for _ in self.feature_layers
            ]
        )

        self.decoder = nn.Sequential(
            nn.Conv2d(
                projection_channels * len(self.feature_layers),
                self.out_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.GroupNorm(8, self.out_channels),
            nn.GELU(),
            nn.Conv2d(
                self.out_channels,
                self.out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(8, self.out_channels),
            nn.GELU(),
        )

    def train(self, mode=True):
        super().train(mode)

        if self.freeze_encoder:
            self.encoder.eval()

        return self

    def forward(self, x):
        H, W = x.size(2), x.size(3)

        resized_size = (
            H + (-H) % self.patch_size,
            W + (-W) % self.patch_size,
        )

        if resized_size != (H, W):
            x = F.interpolate(
                x,
                size=resized_size,
                mode="bilinear",
                align_corners=False,
            )

        encoder_output = self.encoder(
            pixel_values=x,
            output_hidden_states=True,
        )

        patch_height = resized_size[0] // self.patch_size
        patch_width = resized_size[1] // self.patch_size

        patch_count = patch_height * patch_width
        spatial_features = []

        for layer_number, projection in zip(
            self.feature_layers,
            self.layer_projections,
        ):
            # Hidden-state index 0 is the patch embedding output, so index N is
            # the output of transformer block N. The spatial tokens are always
            # at the end, after optional CLS/register tokens.
            layer_tokens = self.encoder.layernorm(
                encoder_output.hidden_states[layer_number]
            )
            patch_tokens = layer_tokens[:, -patch_count:]
            features = patch_tokens.transpose(1, 2).reshape(
                x.shape[0],
                self.encoder.config.hidden_size,
                patch_height,
                patch_width,
            )
            spatial_features.append(projection(features))

        return self.decoder(torch.cat(spatial_features, dim=1))


@torch.inference_mode()
def test_given_size(B, H, W):
    model = DINOv2(pretrained=False)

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
