# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

"""Validation-based threshold optimization for building localization."""

import json
from pathlib import Path

import torch
from tqdm import tqdm

from src.inference import (
    FULL_IMAGE_SIZE,
    QUARTER_TILE_SIZE,
    recombine_quarter_tiles,
    test_time_augmentation,
)


DEFAULT_THRESHOLDS = tuple(value / 100 for value in range(5, 100, 5))
INFERENCE_MODES = {"full", "quartile"}
SELECTION_METRICS = {"f1", "iou"}


def _validate_options(thresholds, metric, inference_mode):
    if metric not in SELECTION_METRICS:
        raise ValueError(
            f"metric must be one of {sorted(SELECTION_METRICS)}, got {metric!r}"
        )

    if inference_mode not in INFERENCE_MODES:
        raise ValueError(
            "inference_mode must be 'full' or 'quartile', "
            f"got {inference_mode!r}"
        )

    threshold_values = sorted({float(value) for value in thresholds})

    if not threshold_values:
        raise ValueError("At least one threshold is required.")

    if threshold_values[0] < 0.0 or threshold_values[-1] > 1.0:
        raise ValueError("Thresholds must be between 0 and 1.")

    return threshold_values


def _resolve_device(model, device):
    if device is not None:
        return torch.device(device)

    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _prepare_images(images, device):
    if images.ndim != 4:
        raise ValueError("Validation images must have shape [B, C, H, W].")

    if images.shape[1] == 6:
        images = images[:, :3]
    elif images.shape[1] != 3:
        raise ValueError(
            "Localization validation expects 3-channel pre-disaster images, "
            f"got {images.shape[1]} channels."
        )

    if not images.is_floating_point():
        raise TypeError("Validation images must be normalized floating tensors.")

    return images.to(device, non_blocking=True)


def _prepare_targets(targets, device):
    if targets.ndim == 4 and targets.shape[1] == 1:
        targets = targets.squeeze(1)

    if targets.ndim != 3:
        raise ValueError("Validation masks must have shape [B, H, W].")

    return targets.to(device, non_blocking=True).long()


def _predict_localization(model, images, use_tta):
    if use_tta:
        probabilities = test_time_augmentation(model, images)
    else:
        logits = model(images)

        if not isinstance(logits, torch.Tensor) or logits.ndim != 4:
            raise ValueError(
                "The localization model must return logits shaped [B, 1, H, W]."
            )

        probabilities = torch.sigmoid(logits.float())

    if probabilities.shape[1] != 1:
        raise ValueError(
            "Threshold optimization requires one localization channel, got "
            f"{probabilities.shape[1]}."
        )

    return probabilities.squeeze(1)


def _split_quarter_tiles(images):
    return (
        images[..., :QUARTER_TILE_SIZE, :QUARTER_TILE_SIZE],
        images[..., :QUARTER_TILE_SIZE, QUARTER_TILE_SIZE:],
        images[..., QUARTER_TILE_SIZE:, :QUARTER_TILE_SIZE],
        images[..., QUARTER_TILE_SIZE:, QUARTER_TILE_SIZE:],
    )


def _predict_for_mode(model, images, inference_mode, use_tta):
    height, width = images.shape[-2:]

    if inference_mode == "full":
        if (height, width) != (FULL_IMAGE_SIZE, FULL_IMAGE_SIZE):
            raise ValueError(
                "Full-size threshold optimization expects 1024 x 1024 "
                f"images, got {height} x {width}."
            )

        return _predict_localization(model, images, use_tta)

    if (height, width) == (QUARTER_TILE_SIZE, QUARTER_TILE_SIZE):
        return _predict_localization(model, images, use_tta)

    if (height, width) != (FULL_IMAGE_SIZE, FULL_IMAGE_SIZE):
        raise ValueError(
            "Quartile threshold optimization expects either pre-split "
            "512 x 512 tiles or 1024 x 1024 images, "
            f"got {height} x {width}."
        )

    tile_probabilities = [
        _predict_localization(model, tile, use_tta)
        for tile in _split_quarter_tiles(images)
    ]

    return recombine_quarter_tiles(tile_probabilities)


def _suffix_counts(histogram):
    return torch.flip(
        torch.cumsum(torch.flip(histogram, dims=(0,)), dim=0),
        dims=(0,),
    )


def _batch_counts(probabilities, targets, thresholds, ignore_index):
    if probabilities.shape != targets.shape:
        raise ValueError(
            "Localization probabilities and masks must have matching shapes, "
            f"got {tuple(probabilities.shape)} and {tuple(targets.shape)}."
        )

    valid = targets != ignore_index
    probabilities = probabilities[valid]
    buildings = targets[valid] > 0
    num_thresholds = thresholds.numel()

    if probabilities.numel() == 0:
        empty = torch.zeros(
            num_thresholds,
            device=thresholds.device,
            dtype=torch.long,
        )
        return empty, empty.clone(), empty.clone(), 0

    positive_buckets = torch.bucketize(
        probabilities[buildings].contiguous(),
        thresholds,
        right=True,
    )
    negative_buckets = torch.bucketize(
        probabilities[~buildings].contiguous(),
        thresholds,
        right=True,
    )

    positive_histogram = torch.bincount(
        positive_buckets,
        minlength=num_thresholds + 1,
    )
    negative_histogram = torch.bincount(
        negative_buckets,
        minlength=num_thresholds + 1,
    )

    true_positive = _suffix_counts(positive_histogram)[1:]
    false_positive = _suffix_counts(negative_histogram)[1:]
    false_negative = buildings.sum() - true_positive

    return (
        true_positive,
        false_positive,
        false_negative,
        probabilities.numel(),
    )


def _safe_divide(numerator, denominator):
    return torch.where(
        denominator > 0,
        numerator / denominator,
        torch.zeros_like(numerator),
    )


def _build_result(
    thresholds,
    true_positive,
    false_positive,
    false_negative,
    metric,
    inference_mode,
    use_tta,
    valid_pixels,
):
    true_positive = true_positive.double()
    false_positive = false_positive.double()
    false_negative = false_negative.double()

    f1 = _safe_divide(
        2 * true_positive,
        2 * true_positive + false_positive + false_negative,
    )
    iou = _safe_divide(
        true_positive,
        true_positive + false_positive + false_negative,
    )
    scores = f1 if metric == "f1" else iou

    best_index = max(
        range(len(thresholds)),
        key=lambda index: (
            scores[index].item(),
            -abs(thresholds[index] - 0.5),
            -thresholds[index],
        ),
    )

    sweep = []

    for index, threshold in enumerate(thresholds):
        sweep.append(
            {
                "threshold": threshold,
                "f1": f1[index].item(),
                "iou": iou[index].item(),
                "true_positive": int(true_positive[index].item()),
                "false_positive": int(false_positive[index].item()),
                "false_negative": int(false_negative[index].item()),
            }
        )

    return {
        "localization_threshold": thresholds[best_index],
        "selection_metric": metric,
        "best_score": scores[best_index].item(),
        "inference_mode": inference_mode,
        "use_tta": use_tta,
        "valid_pixels": valid_pixels,
        "building_pixels": int(
            true_positive[best_index].item()
            + false_negative[best_index].item()
        ),
        "sweep": sweep,
    }


def optimize_localization_threshold(
    model,
    validation_loader,
    output_path,
    thresholds=DEFAULT_THRESHOLDS,
    metric="f1",
    inference_mode="full",
    use_tta=False,
    device=None,
    ignore_index=-1,
):
    """Select and save the best localization threshold on validation data.

    The validation inference mode and TTA flag should match the later test
    inference settings. Quartile mode accepts either complete 1024 x 1024
    images or dataset-provided 512 x 512 quarter tiles.

    Args:
        model:
            trained localization model returning one-channel logits
        validation_loader:
            loader yielding normalized pre-disaster images and masks
        output_path:
            JSON path used to save the selected threshold and sweep details
        thresholds:
            localization probability thresholds to evaluate
        metric:
            building metric used for selection, either ``f1`` or ``iou``
        inference_mode:
            use direct ``full`` inference or tiled ``quartile`` inference
        use_tta:
            whether to use the eight-way test-time augmentation function
        device:
            inference device; defaults to the model device
        ignore_index:
            validation-mask value excluded from optimization

    Returns:
        Dictionary containing the selected threshold and complete sweep.
    """
    threshold_values = _validate_options(thresholds, metric, inference_mode)
    resolved_device = _resolve_device(model, device)
    threshold_tensor = torch.tensor(
        threshold_values,
        device=resolved_device,
        dtype=torch.float32,
    )
    true_positive = torch.zeros(len(threshold_values), dtype=torch.long)
    false_positive = torch.zeros(len(threshold_values), dtype=torch.long)
    false_negative = torch.zeros(len(threshold_values), dtype=torch.long)
    valid_pixels = 0

    model.to(resolved_device)
    was_training = model.training
    model.eval()

    try:
        with torch.inference_mode():
            for images, targets in tqdm(
                validation_loader,
                desc="localization threshold optimization",
            ):
                images = _prepare_images(images, resolved_device)
                targets = _prepare_targets(targets, resolved_device)
                probabilities = _predict_for_mode(
                    model,
                    images,
                    inference_mode,
                    use_tta,
                )
                batch_counts = _batch_counts(
                    probabilities,
                    targets,
                    threshold_tensor,
                    ignore_index,
                )

                true_positive += batch_counts[0].cpu()
                false_positive += batch_counts[1].cpu()
                false_negative += batch_counts[2].cpu()
                valid_pixels += batch_counts[3]
    finally:
        model.train(was_training)

    building_pixels = true_positive[0] + false_negative[0]

    if valid_pixels == 0:
        raise ValueError("The validation loader contained no valid target pixels.")

    if building_pixels.item() == 0:
        raise ValueError("The validation loader contained no building pixels.")

    result = _build_result(
        threshold_values,
        true_positive,
        false_positive,
        false_negative,
        metric,
        inference_mode,
        use_tta,
        valid_pixels,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as output_file:
        json.dump(result, output_file, indent=2)

    return result
