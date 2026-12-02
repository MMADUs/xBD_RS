# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_device(device_name):
    """
    Resolve an explicit device or select CUDA automatically when available.
    """
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    device = torch.device(device_name)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    return device


def limited_random_subset(dataset, max_samples: int, seed: int):
    """
    Return at most ``max_samples`` deterministic random dataset entries.
    """
    if max_samples <= 0:
        raise ValueError(f"max_samples must be positive, got {max_samples}")

    if len(dataset) <= max_samples:
        return dataset

    indices = random.Random(seed).sample(range(len(dataset)), k=max_samples)
    return Subset(dataset, indices)


def print_parameter_summary(model: nn.Module) -> None:
    """Print trainable and total parameter counts for a model."""
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    percentage = 100.0 * trainable / total if total else 0.0

    print(
        f"Parameters: {trainable:,} trainable / {total:,} total "
        f"({percentage:.2f}% trainable)"
    )


def set_random_seed(seed: int):
    """
    Set random seed for reproducibility.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def freeze_backbone(model: nn.Module):
    """
    Freeze common ResNet-style encoder layers for warmup training.
    """
    frozen_params = 0

    # name for resnet encoder layer
    for name in ("layer0", "layer1", "layer2", "layer3", "layer4"):
        layer = getattr(model, name, None)

        if layer is None:
            continue

        # freeze param by disabling grad
        for param in layer.parameters():
            param.requires_grad = False
            frozen_params += param.numel()

    print(f"[freeze] Backbone frozen ({frozen_params:,} parameters).")


def unfreeze_all(model: nn.Module, new_lr: float, optimizer):
    """
    Unfreeze every parameter and add them to the optimizer.
    """
    # check existing optimizer params to avoid duplicates
    existing_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}

    # gather new params that are not already in the optimizer
    new_params = []
    for param in model.parameters():
        param.requires_grad = True
        
        if id(param) not in existing_ids:
            new_params.append(param)

    # add new param group with the specified learning rate
    if new_params:
        optimizer.add_param_group({"params": new_params, "lr": new_lr})

    print(f"[unfreeze] All layers unfrozen. New LR for new params: {new_lr}")


def get_amp_dtype(device):
    """
    Choose an autocast dtype that works across CPU and different CUDA GPUs.
    """
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        return torch.float16

    return torch.bfloat16


class DeviceDataLoader:
    """
    DeviceDataLoader is a wrapper around torch DataLoader that moves data to the specified device.

    Args:
        dl:
            torch DataLoader to wrap
        device:
            torch device to move data to
    """

    def __init__(self, dl: DataLoader, device):
        self.dl = dl
        self.device = device

    def _to_device(self, batch):
        if isinstance(batch, torch.Tensor):
            return batch.to(self.device)
        elif isinstance(batch, dict):
            return {k: self._to_device(v) for k, v in batch.items()}
        else:
            return batch  # leave other types untouched

    def __iter__(self):
        for batch in self.dl:
            yield self._to_device(batch)

    def __len__(self):
        return len(self.dl)


def get_class_weights(config, num_classes):
    """
    Convert class metadata from config into an ordered CE weight list.
    """
    classes = config.get("classes")

    if not classes:
        return None

    weights = [1.0] * num_classes

    for class_meta in classes.values():
        class_id = class_meta["id"]

        if 0 <= class_id < num_classes:
            weights[class_id] = class_meta.get("weight", 1.0)

    return weights


def time_formatter(sec_elapsed: float) -> str:
    h = int(sec_elapsed / (60 * 60))
    m = int((sec_elapsed % (60 * 60)) / 60)
    s = sec_elapsed % 60
    return f"{h}:{m}:{round(s, 1)}"
