# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

"""
Color palettes and visualization conversion for xBD damage masks.
"""

import numpy as np
import torch

DAMAGE_CLASS_NAMES = {
    0: "background",
    1: "no_damage",
    2: "minor_damage",
    3: "major_damage",
    4: "destroyed",
}

DAMAGE_COLORS_RGB = {
    0: (0, 0, 0),
    1: (0, 255, 0),
    2: (255, 255, 0),
    3: (255, 165, 0),
    4: (255, 0, 0),
}

_RGB_PALETTE = np.asarray(
    [DAMAGE_COLORS_RGB[class_id] for class_id in range(5)],
    dtype=np.uint8,
)


def _to_np_mask(damage_mask):
    if isinstance(damage_mask, torch.Tensor):
        if (
            damage_mask.dtype == torch.bool
            or damage_mask.is_floating_point()
            or damage_mask.is_complex()
        ):
            raise TypeError("damage_mask must contain integer class IDs.")

        return damage_mask.detach().cpu().numpy()

    if isinstance(damage_mask, np.ndarray):
        if not np.issubdtype(damage_mask.dtype, np.integer):
            raise TypeError("damage_mask must contain integer class IDs.")

        return damage_mask

    raise TypeError("damage_mask must be a PyTorch tensor or NumPy array.")


def color_code_damage_mask(damage_mask, transparent_background=False):
    """
    Convert integer damage masks into RGB or RGBA visualizations.

    Args:
        damage_mask:
            PyTorch or NumPy integer mask shaped ``[H, W]`` or ``[B, H, W]``
        transparent_background:
            whether class 0 should use zero alpha in an RGBA result

    Returns:
        NumPy ``uint8`` image shaped ``[H, W, C]`` or ``[B, H, W, C]``,
        where ``C`` is 3 for RGB and 4 for RGBA.
    """
    damage_mask = _to_np_mask(damage_mask)

    if damage_mask.ndim not in {2, 3}:
        raise ValueError(
            "damage_mask must have shape [H, W] or [B, H, W], "
            f"got {damage_mask.shape}."
        )

    if damage_mask.size == 0:
        raise ValueError("damage_mask must not be empty.")

    invalid = (damage_mask < 0) | (damage_mask >= len(_RGB_PALETTE))

    if invalid.any():
        invalid_ids = np.unique(damage_mask[invalid]).tolist()

        raise ValueError(
            "damage_mask contains unsupported class IDs: "
            f"{invalid_ids}. Expected classes 0-4."
        )

    color_map = _RGB_PALETTE[damage_mask]

    if not transparent_background:
        return color_map

    alpha = np.full(damage_mask.shape + (1,), 255, dtype=np.uint8)
    alpha[damage_mask == 0] = 0

    return np.concatenate((color_map, alpha), axis=-1)
