# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

"""
DeepLabV3+ feature extractor for two-stage building damage segmentation.

The module combines a ResNet50 encoder, atrous spatial pyramid pooling, and a
decoder that produces features for the localization and damage heads.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights

from src.modules.adapter import adapt_first_conv
from src.modules.proj_head import LocalizationHead, DamageHead


class ASPP(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels=256,
        rates=[6, 12, 18],
    ):
        super().__init__()

        self.blocks = nn.ModuleList()

        # 1x1 convolution block
        self.blocks.append(
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
        )

        # dilated convolution blocks
        for r in rates:
            self.blocks.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels,
                        out_channels,
                        kernel_size=3,
                        padding=r,
                        dilation=r,
                        bias=False,
                    ),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
            )

        # image pooling block
        self.image_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        in_project = out_channels * (
            len(rates) + 2
        )  # 1x1 conv + total rate + image pool = total rate + 2 (1x1 conv + image pool)

        self.project = nn.Sequential(
            nn.Conv2d(in_project, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )

    def forward(self, x):
        H, W = x.size(2), x.size(3)

        result = []

        for block in self.blocks:
            out = block(x)
            result.append(out)

        # pool and interpolate
        image_feat = self.image_pool(x)
        image_feat = F.interpolate(
            image_feat,
            size=(H, W),
            mode="bilinear",
            align_corners=True,
        )
        result.append(image_feat)

        # concatenate and project
        result = torch.cat(result, dim=1)
        result = self.project(result)

        return result


class DeepLabDecoder(nn.Module):
    def __init__(
        self,
        low_channels,
        out_channels=48,
        final_channels=256,
    ):
        super().__init__()

        self.low_proj = nn.Sequential(
            nn.Conv2d(low_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        # concat low and high features for fuse
        low_high = out_channels + final_channels

        self.fuse = nn.Sequential(
            nn.Conv2d(low_high, final_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(final_channels),
            nn.ReLU(inplace=True),
            # idk why we have 2 conv here, maybe 1 works ?
            nn.Conv2d(
                final_channels, final_channels, kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(final_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, low_feat, high_feat):
        # project low-level features and upsample high-level features
        low = self.low_proj(low_feat)
        high = F.interpolate(
            high_feat,
            size=low.size()[2:],
            mode="bilinear",
            align_corners=True,
        )

        # fuse low and high features
        fused = torch.cat([low, high], dim=1)
        fused = self.fuse(fused)

        return fused


class DeepLabV3Plus(nn.Module):
    def __init__(self, in_channels=3, pretrained=False):
        super().__init__()

        self.out_channels = 256
        weights = ResNet50_Weights.DEFAULT if pretrained else None

        resnet = resnet50(
            weights=weights,
            replace_stride_with_dilation=[False, False, True],
        )
        resnet.conv1 = adapt_first_conv(resnet.conv1, in_channels)

        self.layer0 = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
        )

        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        self.aspp = ASPP(in_channels=2048, out_channels=self.out_channels)

        self.decoder = DeepLabDecoder(
            low_channels=256,
            out_channels=48,
            final_channels=self.out_channels,
        )

    def forward(self, x):
        x0 = self.layer0(x)
        x1 = self.layer1(x0)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)

        aspp_out = self.aspp(x4)

        return self.decoder(x1, aspp_out)


@torch.inference_mode()
def test_given_size(B, H, W):
    model = DeepLabV3Plus(pretrained=False)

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
