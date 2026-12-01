# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

"""
U-Net feature extraction for two-stage building damage segmentation.

The architecture uses a ResNet50 encoder with skip-connected decoding and
exposes its final decoder features to the localization and damage heads.
"""

import torch
import torch.nn as nn
import torchvision.models as models

from src.modules.adapter import adapt_first_conv
from src.modules.fuse_head import DamageHead, LocalizationHead


class DecoderBlock(nn.Module):
    def __init__(
        self, 
        in_channels, 
        skip_channels, 
        out_channels,
    ):
        super().__init__()

        self.up_sample = nn.Upsample(
            scale_factor=2, mode="bilinear", align_corners=True
        )

        # concatenate upsampled features with skip connection features
        in_plus_skip = in_channels + skip_channels

        self.conv1 = nn.Conv2d(in_plus_skip, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)

    def forward(self, x, skip):
        x = self.up_sample(x)

        x = torch.cat([x, skip], dim=1)

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)

        return x


class UNet(nn.Module):
    def __init__(self, num_classes, in_channels=3, pretrained=False):
        super().__init__()

        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        resnet = models.resnet50(weights=weights)
        resnet.conv1 = adapt_first_conv(resnet.conv1, in_channels)

        self.out_channels = 64

        self.layer0 = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
        )
        self.maxpool = resnet.maxpool

        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        self.decoder4 = DecoderBlock(
            in_channels=2048,
            skip_channels=1024,
            out_channels=512,
        )
        self.decoder3 = DecoderBlock(
            in_channels=512,
            skip_channels=512,
            out_channels=256,
        )
        self.decoder2 = DecoderBlock(
            in_channels=256,
            skip_channels=256,
            out_channels=128,
        )
        self.decoder1 = DecoderBlock(
            in_channels=128,
            skip_channels=64,
            out_channels=64,
        )

        self.final_up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)

        self.segmentation_head = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward_features(self, x):
        # encoder
        x0 = self.layer0(x)
        x1 = self.layer1(self.maxpool(x0))
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)

        # decoder
        d4 = self.decoder4(x4, x3)
        d3 = self.decoder3(d4, x2)
        d2 = self.decoder2(d3, x1)
        d1 = self.decoder1(d2, x0)

        return self.final_up(d1)

    def forward(self, x):
        out = self.forward_features(x)

        return self.segmentation_head(out)


@torch.inference_mode()
def test_given_size(B, H, W):
    model = UNet(num_classes=5, in_channels=3, pretrained=False)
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
