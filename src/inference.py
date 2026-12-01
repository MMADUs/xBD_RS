# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

"""
Probability inference utilities for the two-stage xBD pipeline.
"""

from collections.abc import Sequence

import torch

FULL_IMAGE_SIZE = 1024
QUARTER_TILE_SIZE = 512

# Each tuple is (counter-clockwise 90-degree rotations, horizontal flip).
TTA_TRANSFORMS = tuple(
    (rotation, horizontal_flip)
    for rotation in range(4)
    for horizontal_flip in (False, True)
)


def _validate_inputs(pre_images, post_images):
    if pre_images.ndim != 4 or post_images.ndim != 4:
        raise ValueError("pre_images and post_images must have shape [B, 3, H, W].")

    if pre_images.shape != post_images.shape:
        raise ValueError(
            "pre_images and post_images must have matching shapes, got "
            f"{tuple(pre_images.shape)} and {tuple(post_images.shape)}."
        )

    if pre_images.shape[1] != 3:
        raise ValueError(
            "Inference expects RGB images with 3 channels, got "
            f"{pre_images.shape[1]}."
        )

    if not pre_images.is_floating_point() or not post_images.is_floating_point():
        raise TypeError("Inference inputs must be normalized floating-point tensors.")


def _validate_spatial_size(images, expected_size):
    actual_size = tuple(images.shape[-2:])
    required_size = (expected_size, expected_size)

    if actual_size != required_size:
        raise ValueError(f"Expected spatial size {required_size}, got {actual_size}.")


def _resolve_device(model, inputs, device):
    if device is not None:
        return torch.device(device)

    try:
        return next(model.parameters()).device
    except StopIteration:
        return inputs.device


def _to_probabilities(logits):
    if not isinstance(logits, torch.Tensor) or logits.ndim != 4:
        raise ValueError("The model must return logits shaped [B, C, H, W].")

    logits = logits.float()

    if logits.shape[1] == 1:
        return torch.sigmoid(logits)

    return torch.softmax(logits, dim=1)


def _predict_probabilities(model, inputs):
    was_training = model.training
    model.eval()

    try:
        with torch.inference_mode():
            return _to_probabilities(model(inputs))
    finally:
        model.train(was_training)


def _apply_spatial_transform(inputs, rotation, horizontal_flip):
    transformed = torch.rot90(inputs, rotation, dims=(-2, -1))

    if horizontal_flip:
        transformed = torch.flip(transformed, dims=(-1,))

    return transformed


def _invert_spatial_transform(outputs, rotation, horizontal_flip):
    restored = outputs

    if horizontal_flip:
        restored = torch.flip(restored, dims=(-1,))

    return torch.rot90(restored, -rotation, dims=(-2, -1))


def test_time_augmentation(model, inputs):
    """
    Predict probabilities using eight rotations and reflections.

    Each augmented prediction is restored to its original orientation before
    the probabilities are averaged. Binary model outputs receive a sigmoid;
    multiclass outputs receive a channel-wise softmax.

    Args:
        model:
            model returning logits shaped ``[B, C, H, W]``
        inputs:
            normalized input tensor shaped ``[B, C, H, W]``

    Returns:
        Averaged probability tensor shaped ``[B, C, H, W]``.
    """
    if inputs.ndim != 4:
        raise ValueError("TTA inputs must have shape [B, C, H, W].")

    was_training = model.training
    model.eval()
    probability_sum = None

    try:
        with torch.inference_mode():
            for rotation, horizontal_flip in TTA_TRANSFORMS:
                augmented = _apply_spatial_transform(
                    inputs,
                    rotation,
                    horizontal_flip,
                )

                probabilities = _to_probabilities(model(augmented))
                probabilities = _invert_spatial_transform(
                    probabilities,
                    rotation,
                    horizontal_flip,
                )

                if probabilities.shape[-2:] != inputs.shape[-2:]:
                    raise ValueError(
                        "The model changed the prediction size during TTA."
                    )

                if probability_sum is None:
                    probability_sum = probabilities
                else:
                    probability_sum = probability_sum + probabilities
    finally:
        model.train(was_training)

    return probability_sum / len(TTA_TRANSFORMS)


def recombine_quarter_tiles(quarter_tiles: Sequence[torch.Tensor]):
    """
    Reassemble four 512 x 512 tiles into a 1024 x 1024 map.

    Tiles must be ordered as top-left, top-right, bottom-left, and
    bottom-right. Any leading dimensions, such as batch and class, are
    preserved.

    Args:
        quarter_tiles:
            sequence of four tensors ending in ``[512, 512]``

    Returns:
        Recombined tensor ending in ``[1024, 1024]``.
    """
    if len(quarter_tiles) != 4:
        raise ValueError(f"Expected four quarter tiles, got {len(quarter_tiles)}.")

    reference_shape = quarter_tiles[0].shape

    if len(reference_shape) < 2:
        raise ValueError("Quarter tiles must have at least two dimensions.")

    for tile in quarter_tiles:
        if tile.shape != reference_shape:
            raise ValueError("All quarter tiles must have matching shapes.")

        _validate_spatial_size(tile, QUARTER_TILE_SIZE)

    top = torch.cat((quarter_tiles[0], quarter_tiles[1]), dim=-1)
    bottom = torch.cat((quarter_tiles[2], quarter_tiles[3]), dim=-1)

    return torch.cat((top, bottom), dim=-2)


def _run_two_stage_models(
    localization_model,
    damage_model,
    pre_images,
    post_images,
    use_tta,
):
    damage_inputs = torch.cat((pre_images, post_images), dim=1)
    predict = test_time_augmentation if use_tta else _predict_probabilities

    return {
        "localization": predict(localization_model, pre_images),
        "damage": predict(damage_model, damage_inputs),
    }


def full_size_inference(
    localization_model,
    damage_model,
    pre_images,
    post_images,
    use_tta=False,
    device=None,
):
    """
    Run two-stage inference directly on 1024 x 1024 image batches.

    Args:
        localization_model:
            Stage 1 model accepting pre-disaster RGB images
        damage_model:
            Stage 2 model accepting concatenated pre/post RGB images
        pre_images:
            normalized tensor shaped ``[B, 3, 1024, 1024]``
        post_images:
            normalized tensor shaped ``[B, 3, 1024, 1024]``
        use_tta:
            whether to average eight rotation/reflection predictions
        device:
            inference device; defaults to the localization model device

    Returns:
        Mapping containing localization and damage probability tensors.
    """
    _validate_inputs(pre_images, post_images)
    _validate_spatial_size(pre_images, FULL_IMAGE_SIZE)

    resolved_device = _resolve_device(localization_model, pre_images, device)

    localization_model.to(resolved_device)
    damage_model.to(resolved_device)

    pre_images = pre_images.to(resolved_device)
    post_images = post_images.to(resolved_device)

    return _run_two_stage_models(
        localization_model,
        damage_model,
        pre_images,
        post_images,
        use_tta,
    )


def _split_quarter_tiles(images):
    return (
        images[..., :QUARTER_TILE_SIZE, :QUARTER_TILE_SIZE],
        images[..., :QUARTER_TILE_SIZE, QUARTER_TILE_SIZE:],
        images[..., QUARTER_TILE_SIZE:, :QUARTER_TILE_SIZE],
        images[..., QUARTER_TILE_SIZE:, QUARTER_TILE_SIZE:],
    )


def quartile_inference(
    localization_model,
    damage_model,
    pre_images,
    post_images,
    use_tta=False,
    device=None,
):
    """Run two-stage inference on four tiles and recombine the probabilities.

    Each 1024 x 1024 input is split into four non-overlapping 512 x 512 tiles.
    Tiles are inferred separately to reduce peak model memory, then
    ``recombine_quarter_tiles`` restores both probability maps to full size.

    Args:
        localization_model:
            Stage 1 model accepting pre-disaster RGB images
        damage_model:
            Stage 2 model accepting concatenated pre/post RGB images
        pre_images:
            normalized tensor shaped ``[B, 3, 1024, 1024]``
        post_images:
            normalized tensor shaped ``[B, 3, 1024, 1024]``
        use_tta:
            whether to average eight rotation/reflection predictions per tile
        device:
            inference device; defaults to the localization model device

    Returns:
        Mapping containing recombined localization and damage probabilities.
    """
    _validate_inputs(pre_images, post_images)
    _validate_spatial_size(pre_images, FULL_IMAGE_SIZE)

    resolved_device = _resolve_device(localization_model, pre_images, device)

    localization_model.to(resolved_device)
    damage_model.to(resolved_device)

    pre_images = pre_images.to(resolved_device)
    post_images = post_images.to(resolved_device)

    localization_tiles = []
    damage_tiles = []

    for pre_tile, post_tile in zip(
        _split_quarter_tiles(pre_images),
        _split_quarter_tiles(post_images),
    ):
        probabilities = _run_two_stage_models(
            localization_model,
            damage_model,
            pre_tile,
            post_tile,
            use_tta,
        )
        localization_tiles.append(probabilities["localization"])
        damage_tiles.append(probabilities["damage"])

    return {
        "localization": recombine_quarter_tiles(localization_tiles),
        "damage": recombine_quarter_tiles(damage_tiles),
    }
