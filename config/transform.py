# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

"""
Build synchronized transforms for paired xBD images.
"""

import albumentations as A
import cv2
from albumentations.pytorch import ToTensorV2

# best to make this as default no matter if we're using imagenet or not
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_transforms(height, width):
    """
    Build training and validation transforms for an output size.

    Args:
        height:
            output image height
        width:
            output image width
    """
    train_transform = A.Compose(
        [
            A.Resize(height, width),
            A.RandomScale(
                scale_limit=(-0.2, 0.2),
                interpolation=cv2.INTER_LINEAR,
                mask_interpolation=cv2.INTER_NEAREST,
                p=0.5,
            ),
            A.PadIfNeeded(
                min_height=height,
                min_width=width,
                position="random",
                border_mode=cv2.BORDER_REFLECT_101,
                fill_mask=0,
            ),
            A.RandomCrop(height=height, width=width),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(
                brightness_limit=0.15,
                contrast_limit=0.15,
                p=0.3,
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ],
        additional_targets={"pre_image": "image"},
    )

    val_transform = A.Compose(
        [
            A.Resize(height, width),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ],
        additional_targets={"pre_image": "image"},
    )

    return train_transform, val_transform
