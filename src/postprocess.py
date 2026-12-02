# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

"""
Post-processing utilities for localization-guided damage masks.

Its individual operations are:
1. Probability thresholding
2. Binary morphological dilation using a 5x5 structuring element
3. Localization-mask gating of damage predictions
"""

import torch.nn.functional as F

DILATION_KERNEL_SIZE = 5
BACKGROUND_CLASS = 0


def build_localization_mask(
    localization_probabilities,
    threshold,
    dilation=True,
):
    """
    Convert localization probabilities into a binary building mask.

    Args:
        localization_probabilities:
            probabilities shaped ``[B, 1, H, W]`` or ``[B, H, W]``
        threshold:
            optimized probability threshold used to identify buildings
        dilation:
            whether to expand the building mask with one 5 x 5 dilation
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be between 0 and 1, got {threshold}")

    if localization_probabilities.ndim == 4:
        if localization_probabilities.shape[1] != 1:
            raise ValueError(
                "Localization probabilities must have one channel, got "
                f"{localization_probabilities.shape[1]}."
            )

        localization_probabilities = localization_probabilities.squeeze(1)

    if localization_probabilities.ndim != 3:
        raise ValueError(
            "Localization probabilities must have shape [B, 1, H, W] " "or [B, H, W]."
        )

    if not localization_probabilities.is_floating_point():
        raise TypeError("Localization probabilities must be floating tensors.")

    building_mask = localization_probabilities >= threshold

    if dilation:
        building_mask = (
            F.max_pool2d(
                building_mask.unsqueeze(1).float(),
                kernel_size=DILATION_KERNEL_SIZE,
                stride=1,
                padding=DILATION_KERNEL_SIZE // 2,
            )
            .squeeze(1)
            .bool()
        )

    return building_mask


def refine_damage_predictions(
    localization_probabilities,
    damage_probabilities,
    threshold,
    dilation=True,
):
    """
    Restrict damage predictions to the localized building region.

    Damage classes are selected with ``argmax``. Pixels outside the binary
    localization mask are then forced to class 0 (background).

    Args:
        localization_probabilities:
            building probabilities shaped ``[B, 1, H, W]`` or ``[B, H, W]``
        damage_probabilities:
            multiclass probabilities shaped ``[B, C, H, W]``
        threshold:
            optimized localization probability threshold
        dilation:
            whether to expand the building mask with one 5 x 5 dilation
    """
    if damage_probabilities.ndim != 4:
        raise ValueError("Damage probabilities must have shape [B, C, H, W].")

    if damage_probabilities.shape[1] < 2:
        raise ValueError("Damage probabilities must contain multiple classes.")

    if not damage_probabilities.is_floating_point():
        raise TypeError("Damage probabilities must be floating tensors.")

    building_mask = build_localization_mask(
        localization_probabilities,
        threshold=threshold,
        dilation=dilation,
    )

    if building_mask.device != damage_probabilities.device:
        raise ValueError(
            "Localization and damage probabilities must be on the same device."
        )

    if building_mask.shape != (
        damage_probabilities.shape[0],
        damage_probabilities.shape[2],
        damage_probabilities.shape[3],
    ):
        raise ValueError(
            "Localization and damage probabilities must have matching batch "
            "and spatial dimensions."
        )

    damage_mask = damage_probabilities.argmax(dim=1)

    return damage_mask.masked_fill(~building_mask, BACKGROUND_CLASS)
