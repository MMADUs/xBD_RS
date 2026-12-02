# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

"""
Stage 2 trainer for Siamese building-damage segmentation.
"""

import math
import pickle
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from src.callbacks import EarlyStopping, TrainCheckpoint, TrainingCallback
from src.metrics import compute_segmentation_metrics, update_confusion_matrix
from src.modules import SegmentationLoss
from src.utils import (
    get_amp_dtype,
    get_class_weights,
    print_parameter_summary,
    time_formatter,
)


class FineTuningTrainer:
    """
    Fine-tune a damage head using paired pre/post-disaster images.

    Args:
        model:
            damage model producing logits shaped ``[B, C, H, W]``
        model_name:
            model alias used for output paths
        train_loader:
            training loader yielding paired images and damage masks
        val_loader:
            validation loader yielding paired images and damage masks
        num_classes:
            number of damage segmentation classes
        config:
            training configuration mapping
        localization_checkpoint:
            optional Stage 1 checkpoint used to initialize the shared feature
            extractor
    """

    def __init__(
        self,
        model,
        model_name,
        train_loader,
        val_loader,
        num_classes,
        config,
        localization_checkpoint=None,
    ):
        if len(train_loader) == 0 or len(val_loader) == 0:
            raise ValueError("Training and validation loaders must not be empty.")

        self.config = config
        self.device = config["device"]
        self.amp_dtype = get_amp_dtype(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.num_classes = num_classes
        self.model = model
        self.feature_module = getattr(model, "feat_module", None)
        self.features_frozen = False

        if localization_checkpoint is not None:
            self.load_localization_checkpoint(localization_checkpoint)

        self.model = self.model.to(self.device)
        self._configure_trainable_parameters()

        self.criterion = SegmentationLoss(
            num_classes=num_classes,
            ce_weight=config.get("ce_weight", 1.0),
            dice_weight=config.get("dice_weight", 1.0),
            focal_weight=config.get("focal_weight", 1.0),
            focal_gamma=config.get("focal_gamma", 2.0),
            label_smoothing=config.get("label_smoothing", 0.0),
            ignore_index=config["ignore_index"],
            class_weights=get_class_weights(config, num_classes),
        ).to(self.device)

        self.optimizer = self._build_optimizer()
        self.scheduler = LambdaLR(self.optimizer, lr_lambda=self._lr_factor)
        self.scaler = GradScaler(
            self.device.type,
            enabled=self.device.type == "cuda" and self.amp_dtype == torch.float16,
        )

        stage_dir = Path(config["output_dir"]) / model_name / "multiclass"
        stage_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = stage_dir / (config["ckpt_basename"] + config["ckpt_format"])

        self.callbacks = TrainingCallback(
            checkpoint=TrainCheckpoint(filepath=checkpoint_path, mode="max"),
            early_stop=EarlyStopping(
                patience=config["early_stopping_patience"],
                mode="max",
            ),
        )
        self.history_path = stage_dir / f"{model_name}_multiclass_history.pkl"
        self.history = []

    def load_localization_checkpoint(self, checkpoint_path, prefix="feat_module."):
        """
        Load Stage 1 feature weights into the Siamese feature module.
        """
        if self.feature_module is None:
            raise ValueError(
                "Checkpoint transfer requires a model with a feat_module attribute."
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        state_dict = checkpoint.get("model", checkpoint)
        feature_state = {
            key.removeprefix(prefix): value
            for key, value in state_dict.items()
            if key.startswith(prefix)
        }

        if not feature_state:
            raise ValueError(
                "Localization checkpoint does not contain feat_module weights."
            )

        self.feature_module.load_state_dict(feature_state, strict=True)

    def _configure_trainable_parameters(self):
        if not self.config.get("two_phase", False):
            return

        if self.feature_module is None:
            raise ValueError(
                "Two-phase fine-tuning requires a model with a feat_module attribute."
            )

        self.feature_module.requires_grad_(False)
        self.features_frozen = True

    def _build_optimizer(self):
        weight_decay = self.config["weight_decay"]

        if self.feature_module is None or not self.config.get("two_phase", False):
            return AdamW(
                self.model.parameters(),
                lr=self.config["lr"],
                weight_decay=weight_decay,
            )

        feature_ids = {id(parameter) for parameter in self.feature_module.parameters()}
        head_params = [
            parameter
            for parameter in self.model.parameters()
            if id(parameter) not in feature_ids
        ]

        feature_params = list(self.feature_module.parameters())

        if not head_params or not feature_params:
            raise ValueError("Could not separate feature and damage-head parameters.")

        return AdamW(
            [
                {
                    "params": head_params,
                    "lr": self.config["lr"],
                },
                {
                    "params": feature_params,
                    "lr": self.config.get("unfreeze_lr", self.config["lr"]),
                },
            ],
            weight_decay=weight_decay,
        )

    def _lr_factor(self, epoch_index):
        epochs = self.config["epochs"]

        warmup_epochs = min(self.config.get("lr_warmup_epochs", 0), epochs - 1)
        minimum_ratio = self.config.get("min_lr_ratio", 1e-2)

        if warmup_epochs > 0 and epoch_index < warmup_epochs:
            return (epoch_index + 1) / warmup_epochs

        cosine_epochs = max(epochs - warmup_epochs, 1)
        progress = min(
            max(epoch_index - warmup_epochs, 0) / cosine_epochs,
            1.0,
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))

        return minimum_ratio + (1.0 - minimum_ratio) * cosine

    def _unfreeze_features_if_needed(self, epoch):
        if not self.config.get("two_phase", False):
            return

        frozen_epochs = min(
            self.config.get("warmup_epochs", 0),
            self.config["epochs"] - 1,
        )

        unfreeze_epoch = frozen_epochs + 1

        if epoch == unfreeze_epoch:
            self.feature_module.requires_grad_(True)
            self.features_frozen = False
            print(f"[unfreeze] Shared feature module unfrozen at epoch {epoch}.")
            print_parameter_summary(self.model)

    def _prepare_batch(self, images, masks):
        images = images.to(self.device, non_blocking=True)
        masks = masks.to(self.device, non_blocking=True).long()

        if images.shape[1] != 6:
            raise ValueError(
                "Damage fine-tuning expects concatenated pre/post RGB images "
                f"with 6 channels, got {images.shape[1]}."
            )

        return images, masks

    def _run_epoch(self, loader, training, description):
        self.model.train(training)

        if training and self.features_frozen:
            self.feature_module.eval()

        totals = {
            "loss": 0.0,
            "focal": 0.0,
            "dice": 0.0,
            "cross_entropy": 0.0,
        }
        confmat = torch.zeros(
            self.num_classes,
            self.num_classes,
            device=self.device,
            dtype=torch.long,
        )

        batch_iter = tqdm(loader, desc=description)

        grad_context = torch.enable_grad() if training else torch.no_grad()

        with grad_context:
            for images, masks in batch_iter:
                images, masks = self._prepare_batch(images, masks)

                if training:
                    self.optimizer.zero_grad(set_to_none=True)

                with autocast(device_type=self.device.type, dtype=self.amp_dtype):
                    logits = self.model(images)
                    losses = self.criterion.components(logits, masks)

                if training:
                    self.scaler.scale(losses["loss"]).backward()
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config["grad_clip"],
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                predictions = logits.argmax(dim=1)

                update_confusion_matrix(
                    confmat,
                    predictions,
                    masks,
                    num_classes=self.num_classes,
                    ignore_index=self.config["ignore_index"],
                )

                for name in totals:
                    totals[name] += losses[name].item()

                batch_iter.set_postfix(loss=f"{losses['loss'].item():.4f}")

        averaged_losses = {name: value / len(loader) for name, value in totals.items()}
        metrics = compute_segmentation_metrics(confmat)

        return averaged_losses, metrics

    def train(self):
        print("Starting damage segmentation fine-tuning...")
        print_parameter_summary(self.model)
        print()

        start_time = time.time()

        for epoch in range(1, self.config["epochs"] + 1):
            epoch_start = time.time()
            self._unfreeze_features_if_needed(epoch)

            train_loss, train_metrics = self._run_epoch(
                self.train_loader,
                training=True,
                description=f"fine-tuning epoch {epoch}",
            )

            val_loss, val_metrics = self._run_epoch(
                self.val_loader,
                training=False,
                description="fine-tuning validation",
            )

            self.scheduler.step()

            epoch_record = {
                "epoch": epoch,
                "learning_rates": [
                    group["lr"] for group in self.optimizer.param_groups
                ],
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
            }
            self.history.append(epoch_record)

            elapsed = time_formatter(time.time() - epoch_start)

            print(
                f"Epoch {epoch}/{self.config['epochs']} - {elapsed} | "
                f"train_loss={train_loss['loss']:.6f} | "
                f"val_loss={val_loss['loss']:.6f} | "
                f"val_F1={val_metrics['f1']:.4f} | "
                f"val_mIoU={val_metrics['miou']:.4f} | "
                f"val_building_IoU={val_metrics['building_iou']:.4f} | "
                f"val_damage_mIoU={val_metrics['damage_miou']:.4f}"
            )

            metadata = {
                "stage": "fine_tuning",
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
            }

            should_stop = self.callbacks.step(
                monitor_value=val_metrics["f1"],
                model_dict=self.model.state_dict(),
                metadata=metadata,
                optimizer_dict={
                    "adamw": self.optimizer,
                    "scheduler": self.scheduler,
                    "grad_scaler": self.scaler,
                },
            )

            if should_stop:
                break

            print()

        with open(self.history_path, "wb") as history_file:
            pickle.dump(self.history, history_file)

        elapsed = time_formatter(time.time() - start_time)

        print(f"Damage fine-tuning complete in {elapsed}.")
        print(f"History saved to {self.history_path}")

        return self.history
