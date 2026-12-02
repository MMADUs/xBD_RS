# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

"""
Command-line entry point for model training.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import DEFAULT_CONFIG_PATH, load_config
from config.transform import get_transforms
from src.preprocess import XBDDataset
from src.ft_trainer import FineTuningTrainer
from src.modules import (
    DINOv2,
    DamageHead,
    DeepLabV3Plus,
    LocalizationHead,
    SegFormer,
    UNet,
)
from src.pretrainer import LocalizationPretrainer
from src.utils import set_random_seed

MODEL_CHOICES = {"unet", "deeplab", "segformer", "dinov2"}
STAGE_CHOICES = {"all", "localization", "fine_tuning"}


def _parse_json_or_string(value):
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _argument_type(default_value):
    if isinstance(default_value, int):
        return int
    if isinstance(default_value, float):
        return float
    if isinstance(default_value, (dict, list)):
        return json.loads
    if default_value is None:
        return _parse_json_or_string
    return str


def _build_parser(config):
    parser = argparse.ArgumentParser(description="xBD two-stage trainer script")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="JSON configuration file",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="print the merged configuration and exit",
    )

    for key, default_value in config.items():
        option = "--" + key.replace("_", "-")

        if isinstance(default_value, bool):
            parser.add_argument(
                option,
                dest=key,
                action=argparse.BooleanOptionalAction,
                default=argparse.SUPPRESS,
                help=f"override {key} (default: {default_value})",
            )
        else:
            parser.add_argument(
                option,
                dest=key,
                type=_argument_type(default_value),
                default=argparse.SUPPRESS,
                help=f"override {key} (default: {default_value})",
            )

    return parser


def parse_config(argv=None):
    """
    Load JSON defaults and apply matching command-line overrides.
    """
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))

    known_args, _ = config_parser.parse_known_args(argv)
    config = load_config(known_args.config)
    parser = _build_parser(config)

    args = vars(parser.parse_args(argv))
    print_config = args.pop("print_config")

    args.pop("config")
    config.update(args)

    if print_config:
        print(json.dumps(config, indent=2))
        return None

    return config


def _resolve_device(device_name):
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    device = torch.device(device_name)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    return device


def _validate_config(config):
    if config["model"] not in MODEL_CHOICES:
        raise ValueError(
            f"model must be one of {sorted(MODEL_CHOICES)}, " f"got {config['model']!r}"
        )

    if config["stage"] not in STAGE_CHOICES:
        raise ValueError(
            f"stage must be one of {sorted(STAGE_CHOICES)}, " f"got {config['stage']!r}"
        )

    if config["input_mode"] != "pre_post":
        raise ValueError("Two-stage training requires input_mode='pre_post'.")

    if config["image_size"] not in {
        XBDDataset.PATCH_SIZE,
        XBDDataset.IMAGE_SIZE,
    }:
        raise ValueError(
            f"image_size must be {XBDDataset.PATCH_SIZE} or "
            f"{XBDDataset.IMAGE_SIZE}, got {config['image_size']}"
        )


def _build_feature_model(config):
    model_name = config["model"]
    pretrained = config["pretrained"]
    checkpoint = config.get("model_checkpoint")

    # unet
    if model_name == "unet":
        return UNet(
            num_classes=config["num_classes"],
            in_channels=3,
            pretrained=pretrained,
        )

    # deeplab
    if model_name == "deeplab":
        return DeepLabV3Plus(in_channels=3, pretrained=pretrained)

    # segformer
    if model_name == "segformer":
        model_args = {
            "pretrained": pretrained,
            "local_files_only": config.get("local_files_only", True),
        }

        if checkpoint is not None:
            model_args["checkpoint"] = checkpoint

        return SegFormer(**model_args)

    # dino v2
    if model_name == "dinov2":
        model_args = {
            "pretrained": pretrained,
            "local_files_only": config.get("local_files_only", True),
            "freeze_encoder": config.get("freeze_encoder", False),
        }

        if checkpoint is not None:
            model_args["checkpoint"] = checkpoint

        return DINOv2(**model_args)

    raise ValueError(f"Unsupported model: {model_name}")


def _build_loaders(config, target_mode):
    image_size = config["image_size"]
    patch_division = image_size == XBDDataset.PATCH_SIZE

    train_transform, val_transform = get_transforms(image_size, image_size)

    train_dataset = XBDDataset(
        root=config["train_dir"],
        input_mode=config["input_mode"],
        target_mode=target_mode,
        patch_division=patch_division,
        transform=train_transform,
        ignore_index=config["ignore_index"],
    )
    val_dataset = XBDDataset(
        root=config["val_dir"],
        input_mode=config["input_mode"],
        target_mode=target_mode,
        patch_division=patch_division,
        transform=val_transform,
        ignore_index=config["ignore_index"],
    )

    num_workers = config["num_workers"]
    loader_options = {
        "num_workers": num_workers,
        "pin_memory": config["pin_memory"],
        "persistent_workers": config["persistent_workers"] and num_workers > 0,
    }

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        drop_last=config["train_drop_last"],
        **loader_options,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["val_batch_size"],
        shuffle=False,
        drop_last=False,
        **loader_options,
    )

    return train_loader, val_loader


def _localization_checkpoint_path(config):
    filename = config["ckpt_basename"] + config["ckpt_format"]
    return Path(config["output_dir"]) / config["model"] / "localization" / filename


def _run_localization(config, train_loader, val_loader):
    model = LocalizationHead(_build_feature_model(config))
    trainer = LocalizationPretrainer(
        model=model,
        model_name=config["model"],
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
    )
    trainer.train()

    return _localization_checkpoint_path(config)


def _run_fine_tuning(config, train_loader, val_loader, checkpoint_path):
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Localization checkpoint not found: {checkpoint_path}")

    model = DamageHead(
        _build_feature_model(config),
        num_classes=config["num_classes"],
    )
    trainer = FineTuningTrainer(
        model=model,
        model_name=config["model"],
        train_loader=train_loader,
        val_loader=val_loader,
        num_classes=config["num_classes"],
        config=config,
        localization_checkpoint=checkpoint_path,
    )
    trainer.train()


def main(argv=None):
    config = parse_config(argv)

    if config is None:
        return

    _validate_config(config)

    config["device"] = _resolve_device(config["device"])
    config["output_dir"] = str(Path(config["output_dir"]) / config["experiment_name"])

    set_random_seed(config["random_seed"])

    print(
        f"model={config['model']} | stage={config['stage']} | "
        f"device={config['device']}"
    )

    checkpoint_path = config.get("localization_checkpoint")

    # localization pre-training
    if config["stage"] in {"all", "localization"}:
        train_loader, val_loader = _build_loaders(config, "localization")
        checkpoint_path = _run_localization(config, train_loader, val_loader)

    # damage segmentation fine-tuning
    if config["stage"] in {"all", "fine_tuning"}:
        train_loader, val_loader = _build_loaders(config, "damage")

        if checkpoint_path is None:
            checkpoint_path = _localization_checkpoint_path(config)

        _run_fine_tuning(
            config,
            train_loader,
            val_loader,
            checkpoint_path,
        )


if __name__ == "__main__":
    main()
