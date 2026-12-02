# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

"""
Command-line entry point for model training.
"""

from pathlib import Path

from torch.utils.data import DataLoader

from config.args_parser import parse_config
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
from src.utils import limited_random_subset, resolve_device, set_random_seed

MODEL_CHOICES = {
    "unet",
    "deeplab",
    "segformer",
    "dinov2",
}
TEST_SAMPLE_COUNT = 100


def _validate_config(config, task):
    if config["model"] not in MODEL_CHOICES:
        raise ValueError(
            f"model must be one of {sorted(MODEL_CHOICES)}, " f"got {config['model']!r}"
        )

    if config["image_size"] not in {
        XBDDataset.PATCH_SIZE,
        XBDDataset.IMAGE_SIZE,
    }:
        raise ValueError(
            f"image_size must be {XBDDataset.PATCH_SIZE} or "
            f"{XBDDataset.IMAGE_SIZE}, got {config['image_size']}"
        )

    if task == "damage" and config["num_classes"] != len(
        XBDDataset.CLASS_NAMES["damage"]
    ):
        raise ValueError(
            "Damage segmentation requires five classes, " f"got {config['num_classes']}"
        )


def _build_feature_model(config):
    model_name = config["model"]
    pretrained = config["pretrained"]
    checkpoint = config.get("model_checkpoint")

    # unet
    if model_name == "unet":
        return UNet(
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


def _build_loaders(config, task, sample_limit=None):
    image_size = config["image_size"]
    patch_division = image_size == XBDDataset.PATCH_SIZE

    train_transform, val_transform = get_transforms(image_size, image_size)

    train_dataset = XBDDataset(
        root=config["train_dir"],
        task=task,
        patch_division=patch_division,
        transform=train_transform,
        ignore_index=config["ignore_index"],
    )
    val_dataset = XBDDataset(
        root=config["val_dir"],
        task=task,
        patch_division=patch_division,
        transform=val_transform,
        ignore_index=config["ignore_index"],
    )

    if sample_limit is not None:
        train_dataset = limited_random_subset(
            train_dataset,
            max_samples=sample_limit,
            seed=config["random_seed"],
        )
        val_dataset = limited_random_subset(
            val_dataset,
            max_samples=sample_limit,
            seed=config["random_seed"],
        )
        print(
            f"[test] {task}: {len(train_dataset)} training samples, "
            f"{len(val_dataset)} validation samples"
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
        drop_last=(
            config["train_drop_last"]
            and len(train_dataset) >= config["batch_size"]
        ),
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


def _prepare_runtime_config(config, test_mode=False):
    config = config.copy()
    config["device"] = resolve_device(config["device"])
    experiment_name = config["experiment_name"]

    if test_mode:
        experiment_name += "_test"

    config["output_dir"] = str(Path(config["output_dir"]) / experiment_name)
    return config


def main(argv=None):
    configs = parse_config(argv)

    if configs is None:
        return

    stage = configs["stage"]
    test_mode = configs["test"]

    sample_limit = TEST_SAMPLE_COUNT if test_mode else None
    
    localization_config = configs["localization"]
    segmentation_config = configs["segmentation"]

    if stage in {"all", "localization"}:
        _validate_config(localization_config, task="localization")

    if stage in {"all", "fine_tuning"}:
        _validate_config(segmentation_config, task="damage")

    if stage == "all" and localization_config["model"] != segmentation_config["model"]:
        raise ValueError(
            "Two-stage training requires matching localization and "
            "segmentation model architectures."
        )

    if localization_config is not None:
        localization_config = _prepare_runtime_config(
            localization_config,
            test_mode=test_mode,
        )

    if segmentation_config is not None:
        segmentation_config = _prepare_runtime_config(
            segmentation_config,
            test_mode=test_mode,
        )

    checkpoint_path = (
        segmentation_config.get("localization_checkpoint")
        if segmentation_config is not None
        else None
    )

    # localization pre-training
    if stage in {"all", "localization"}:
        set_random_seed(localization_config["random_seed"])
        print(
            f"model={localization_config['model']} | stage=localization | "
            f"device={localization_config['device']}"
        )
        train_loader, val_loader = _build_loaders(
            localization_config,
            task="localization",
            sample_limit=sample_limit,
        )
        checkpoint_path = _run_localization(
            localization_config,
            train_loader,
            val_loader,
        )

    # damage segmentation fine-tuning
    if stage in {"all", "fine_tuning"}:
        set_random_seed(segmentation_config["random_seed"])
        print(
            f"model={segmentation_config['model']} | stage=fine_tuning | "
            f"device={segmentation_config['device']}"
        )
        train_loader, val_loader = _build_loaders(
            segmentation_config,
            task="damage",
            sample_limit=sample_limit,
        )

        if checkpoint_path is None:
            raise ValueError(
                "Segmentation-only training requires localization_checkpoint "
                "in the segmentation config."
            )

        _run_fine_tuning(
            segmentation_config,
            train_loader,
            val_loader,
            checkpoint_path,
        )


if __name__ == "__main__":
    main()
