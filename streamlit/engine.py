# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

"""Inference and visualization helpers for the Streamlit demo."""

from __future__ import annotations

import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.conf_utils import load_config  # noqa: E402
from config.transform import get_transforms  # noqa: E402
from main import _build_feature_model, _validate_config  # noqa: E402
from src.inference import full_size_inference, quartile_inference  # noqa: E402
from src.modules import DamageHead, LocalizationHead  # noqa: E402
from src.postprocess import (  # noqa: E402
    build_localization_mask,
    refine_damage_predictions,
)
from src.utils import resolve_device  # noqa: E402

LOCALIZATION_CONFIG_PATH = (
    PROJECT_ROOT / "config" / "hparam" / "dino_v2_localization.json"
)
SEGMENTATION_CONFIG_PATH = (
    PROJECT_ROOT / "config" / "hparam" / "dino_v2_segmentation.json"
)

CLASS_NAMES = (
    "Background",
    "No damage",
    "Minor damage",
    "Major damage",
    "Destroyed",
)
CLASS_COLORS = np.array(
    [
        [0, 0, 0],
        [46, 204, 113],
        [241, 196, 15],
        [230, 126, 34],
        [231, 76, 60],
    ],
    dtype=np.uint8,
)
LOCALIZATION_COLOR = np.array([45, 212, 191], dtype=np.uint8)


@dataclass
class ModelBundle:
    """Loaded models and the metadata needed by the demo."""

    localization_model: torch.nn.Module
    damage_model: torch.nn.Module
    device: torch.device
    image_size: int
    threshold: float
    threshold_metric: str
    threshold_score: float
    model_name: str


@dataclass
class PredictionResult:
    """CPU-side images and masks returned by a demo prediction."""

    pre_image: np.ndarray
    post_image: np.ndarray
    localization_probability: np.ndarray
    localization_mask: np.ndarray
    raw_mask: np.ndarray
    refined_mask: np.ndarray
    raw_overlay: np.ndarray
    refined_overlay: np.ndarray
    localization_overlay: np.ndarray


def _stage_directory(config: dict, stage: str) -> Path:
    output_dir = Path(config["output_dir"])
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    return output_dir / config["experiment_name"] / config["model"] / stage


def _checkpoint_path(config: dict, stage: str) -> Path:
    filename = config["ckpt_basename"] + config["ckpt_format"]
    return _stage_directory(config, stage) / filename


def _offline_build_config(config: dict) -> dict:
    """Build the architecture without downloading pretrained weights."""
    offline_config = config.copy()
    offline_config["pretrained"] = False
    offline_config["model_checkpoint"] = None
    offline_config["local_files_only"] = True
    return offline_config


def _load_state(model: torch.nn.Module, checkpoint_path: Path) -> None:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    state_dict = checkpoint.get("model", checkpoint)
    model.load_state_dict(state_dict, strict=True)


def load_models(device_name: str = "auto") -> ModelBundle:
    """Load both best checkpoints without requiring network access."""
    localization_config = load_config(LOCALIZATION_CONFIG_PATH)
    segmentation_config = load_config(SEGMENTATION_CONFIG_PATH)

    _validate_config(localization_config, task="localization")
    _validate_config(segmentation_config, task="damage")

    if localization_config["model"] != segmentation_config["model"]:
        raise ValueError("Localization and damage configurations use different models.")

    if localization_config["image_size"] != segmentation_config["image_size"]:
        raise ValueError("Localization and damage configurations use different sizes.")

    localization_checkpoint_path = _checkpoint_path(
        localization_config,
        "localization",
    )
    damage_checkpoint_path = _checkpoint_path(
        segmentation_config,
        "multiclass",
    )
    threshold_path = localization_checkpoint_path.parent / "threshold_optimization.json"

    required_paths = (
        localization_checkpoint_path,
        damage_checkpoint_path,
        threshold_path,
    )
    missing_paths = [path for path in required_paths if not path.is_file()]

    if missing_paths:
        formatted = "\n".join(f"- {path}" for path in missing_paths)
        raise FileNotFoundError(f"Required demo artifacts are missing:\n{formatted}")

    localization_model = LocalizationHead(
        _build_feature_model(_offline_build_config(localization_config))
    )
    damage_model = DamageHead(
        _build_feature_model(_offline_build_config(segmentation_config)),
        num_classes=segmentation_config["num_classes"],
    )

    _load_state(localization_model, localization_checkpoint_path)
    _load_state(damage_model, damage_checkpoint_path)

    device = resolve_device(device_name)
    localization_model = localization_model.to(device).eval()
    damage_model = damage_model.to(device).eval()

    with open(threshold_path, "r", encoding="utf-8") as threshold_file:
        threshold_result = json.load(threshold_file)

    return ModelBundle(
        localization_model=localization_model,
        damage_model=damage_model,
        device=device,
        image_size=segmentation_config["image_size"],
        threshold=float(threshold_result["localization_threshold"]),
        threshold_metric=str(threshold_result["selection_metric"]),
        threshold_score=float(threshold_result["best_score"]),
        model_name=segmentation_config["model"],
    )


def read_image(uploaded_file) -> np.ndarray:
    """Read an uploaded image as an RGB uint8 array."""
    uploaded_file.seek(0)
    with Image.open(uploaded_file) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        return np.asarray(image, dtype=np.uint8).copy()


def validate_pair(
    pre_image: np.ndarray,
    post_image: np.ndarray,
    expected_size: int,
) -> None:
    """Ensure the two satellite images are compatible with the model."""
    if pre_image.ndim != 3 or pre_image.shape[2] != 3:
        raise ValueError("The pre-disaster image must be an RGB image.")

    if post_image.ndim != 3 or post_image.shape[2] != 3:
        raise ValueError("The post-disaster image must be an RGB image.")

    if pre_image.shape != post_image.shape:
        raise ValueError(
            "The pre- and post-disaster images must have identical dimensions. "
            f"Received {pre_image.shape[:2]} and {post_image.shape[:2]}."
        )

    expected_shape = (expected_size, expected_size)
    if pre_image.shape[:2] != expected_shape:
        raise ValueError(
            f"This model expects aligned {expected_size} x {expected_size} images. "
            f"Received {pre_image.shape[1]} x {pre_image.shape[0]}."
        )


def _prepare_tensors(
    pre_image: np.ndarray,
    post_image: np.ndarray,
    image_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, evaluation_transform = get_transforms(image_size, image_size)
    transformed = evaluation_transform(
        image=post_image,
        pre_image=pre_image,
    )

    return (
        transformed["pre_image"].unsqueeze(0),
        transformed["image"].unsqueeze(0),
    )


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """Convert an integer class mask into an RGB image."""
    if mask.ndim != 2:
        raise ValueError("A segmentation mask must have shape [H, W].")

    clipped = np.clip(mask, 0, len(CLASS_COLORS) - 1)
    return CLASS_COLORS[clipped]


def overlay_mask(
    image: np.ndarray,
    mask: np.ndarray,
    opacity: float,
) -> np.ndarray:
    """Blend non-background damage classes over an RGB image."""
    colored = colorize_mask(mask).astype(np.float32)
    output = image.astype(np.float32).copy()
    foreground = mask > 0
    output[foreground] = (1.0 - opacity) * output[foreground] + opacity * colored[
        foreground
    ]
    return np.clip(output, 0, 255).astype(np.uint8)


def overlay_localization(
    image: np.ndarray,
    mask: np.ndarray,
    opacity: float,
) -> np.ndarray:
    """Blend a binary building mask over the pre-disaster image."""
    output = image.astype(np.float32).copy()
    foreground = mask.astype(bool)
    output[foreground] = (1.0 - opacity) * output[
        foreground
    ] + opacity * LOCALIZATION_COLOR.astype(np.float32)
    return np.clip(output, 0, 255).astype(np.uint8)


def predict(
    bundle: ModelBundle,
    pre_image: np.ndarray,
    post_image: np.ndarray,
    threshold: float,
    dilation: bool,
    use_tta: bool,
    inference_mode: Literal["full", "quartile"],
    opacity: float,
) -> PredictionResult:
    """Run the two-stage pipeline and prepare display-ready outputs."""
    validate_pair(pre_image, post_image, bundle.image_size)
    pre_tensor, post_tensor = _prepare_tensors(
        pre_image,
        post_image,
        bundle.image_size,
    )

    inference_function = (
        full_size_inference if inference_mode == "full" else quartile_inference
    )
    probabilities = inference_function(
        localization_model=bundle.localization_model,
        damage_model=bundle.damage_model,
        pre_images=pre_tensor,
        post_images=post_tensor,
        use_tta=use_tta,
        device=bundle.device,
    )

    localization_probabilities = probabilities["localization"]
    damage_probabilities = probabilities["damage"]

    localization_mask = build_localization_mask(
        localization_probabilities,
        threshold=threshold,
        dilation=dilation,
    )
    raw_mask = damage_probabilities.argmax(dim=1)
    refined_mask = refine_damage_predictions(
        localization_probabilities,
        damage_probabilities,
        threshold=threshold,
        dilation=dilation,
    )

    localization_probability_array = (
        localization_probabilities[0, 0].detach().cpu().numpy()
    )
    localization_mask_array = (
        localization_mask[0].detach().cpu().numpy().astype(np.uint8)
    )
    raw_mask_array = raw_mask[0].detach().cpu().numpy().astype(np.uint8)
    refined_mask_array = refined_mask[0].detach().cpu().numpy().astype(np.uint8)

    return PredictionResult(
        pre_image=pre_image,
        post_image=post_image,
        localization_probability=localization_probability_array,
        localization_mask=localization_mask_array,
        raw_mask=raw_mask_array,
        refined_mask=refined_mask_array,
        raw_overlay=overlay_mask(post_image, raw_mask_array, opacity),
        refined_overlay=overlay_mask(post_image, refined_mask_array, opacity),
        localization_overlay=overlay_localization(
            pre_image,
            localization_mask_array,
            opacity,
        ),
    )


def mask_distribution(mask: np.ndarray) -> list[tuple[str, int, float]]:
    """Summarize non-background predicted pixels by damage class."""
    counts = np.bincount(mask.ravel(), minlength=len(CLASS_NAMES))
    building_pixels = int(counts[1:].sum())
    distribution = []

    for class_id in range(1, len(CLASS_NAMES)):
        count = int(counts[class_id])
        percentage = 100.0 * count / building_pixels if building_pixels else 0.0
        distribution.append((CLASS_NAMES[class_id], count, percentage))

    return distribution


def png_bytes(image: np.ndarray) -> bytes:
    """Encode a uint8 image as PNG bytes."""
    buffer = io.BytesIO()
    Image.fromarray(image.astype(np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()
