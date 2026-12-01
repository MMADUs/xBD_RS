# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

"""
Stage 1 trainer for binary pre-disaster building localization.
"""

import pickle
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm import tqdm

from src.callbacks import EarlyStopping, TrainCheckpoint, TrainingCallback
from src.metrics import compute_localization_metrics, update_confusion_matrix
from src.modules import LocalizationLoss
from src.utils import get_amp_dtype, time_formatter


class LocalizationPretrainer:
    """
    Train a localization head on pre-disaster images and building masks.

    Paired six-channel input is accepted for compatibility with the current
    dataset and reduced to its first three pre-disaster channels. Multiclass
    damage masks are collapsed to background/building targets internally.

    Args:
        model:
            localization model producing logits shaped ``[B, 1, H, W]``
        model_name:
            model alias used for output paths
        train_loader:
            training loader yielding image and mask tensors
        val_loader:
            validation loader yielding image and mask tensors
        config:
            training configuration mapping
    """

    def __init__(
        self,
        model,
        model_name,
        train_loader,
        val_loader,
        config,
    ):
        if len(train_loader) == 0 or len(val_loader) == 0:
            raise ValueError("Training and validation loaders must not be empty.")

        self.config = config
        self.device = config["device"]
        self.amp_dtype = get_amp_dtype(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.model = model.to(self.device)
        self.threshold = config.get("localization_threshold", 0.5)

        self.criterion = LocalizationLoss(
            focal_weight=config.get("focal_weight", 1.0),
            dice_weight=config.get("dice_weight", 1.0),
            focal_gamma=config.get("focal_gamma", 2.0),
            focal_alpha=config.get("localization_focal_alpha"),
            ignore_index=config["ignore_index"],
        ).to(self.device)

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        if not trainable_params:
            raise ValueError("No trainable parameters found for optimizer setup.")

        self.optimizer = AdamW(
            trainable_params,
            lr=config["lr"],
            weight_decay=config["weight_decay"],
        )
        self.scheduler = self._build_scheduler()
        self.scaler = GradScaler(
            self.device.type,
            enabled=self.device.type == "cuda" and self.amp_dtype == torch.float16,
        )

        stage_dir = Path(config["output_dir"]) / model_name / "localization"
        stage_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = stage_dir / (config["ckpt_basename"] + config["ckpt_format"])

        self.callbacks = TrainingCallback(
            checkpoint=TrainCheckpoint(filepath=checkpoint_path, mode="max"),
            early_stop=EarlyStopping(
                patience=config["early_stopping_patience"],
                mode="max",
            ),
        )
        self.history_path = stage_dir / f"{model_name}_localization_history.pkl"
        self.history = []

    def _build_scheduler(self):
        epochs = self.config["epochs"]

        warmup_epochs = min(self.config.get("lr_warmup_epochs", 0), epochs - 1)
        minimum_lr = self.config["lr"] * self.config.get("min_lr_ratio", 1e-2)

        if warmup_epochs <= 0:
            return CosineAnnealingLR(
                self.optimizer,
                T_max=max(epochs, 1),
                eta_min=minimum_lr,
            )

        warmup = LinearLR(
            self.optimizer,
            start_factor=1.0 / warmup_epochs,
            end_factor=1.0,
            total_iters=warmup_epochs,
        )
        cosine = CosineAnnealingLR(
            self.optimizer,
            T_max=max(epochs - warmup_epochs, 1),
            eta_min=minimum_lr,
        )

        return SequentialLR(
            self.optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_epochs],
        )

    def _prepare_batch(self, images, masks):
        images = images.to(self.device, non_blocking=True)
        masks = masks.to(self.device, non_blocking=True).long()

        if images.shape[1] == 6:
            images = images[:, :3]
        elif images.shape[1] != 3:
            raise ValueError(
                "Localization expects 3-channel pre-disaster images or paired "
                f"6-channel images, got {images.shape[1]} channels."
            )

        ignore_index = self.config["ignore_index"]
        valid = masks != ignore_index

        building_masks = (masks > 0).long()
        building_masks = building_masks.masked_fill(~valid, ignore_index)

        return images, building_masks

    def _run_epoch(self, loader, training, description):
        self.model.train(training)

        totals = {
            "loss": 0.0,
            "focal": 0.0,
            "dice": 0.0,
        }
        confmat = torch.zeros(2, 2, device=self.device, dtype=torch.long)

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

                predictions = (
                    torch.sigmoid(logits.float().squeeze(1)) >= self.threshold
                ).long()

                update_confusion_matrix(
                    confmat,
                    predictions,
                    masks,
                    num_classes=2,
                    ignore_index=self.config["ignore_index"],
                )

                for name in totals:
                    totals[name] += losses[name].item()

                batch_iter.set_postfix(loss=f"{losses['loss'].item():.4f}")

        averaged_losses = {name: value / len(loader) for name, value in totals.items()}
        metrics = compute_localization_metrics(confmat)

        return averaged_losses, metrics

    def train(self):
        """
        Run localization training and return epoch history.
        """
        print("Starting localization pretraining...\n")

        start_time = time.time()

        for epoch in range(1, self.config["epochs"] + 1):
            epoch_start = time.time()

            train_loss, train_metrics = self._run_epoch(
                self.train_loader,
                training=True,
                description=f"localization epoch {epoch}",
            )

            val_loss, val_metrics = self._run_epoch(
                self.val_loader,
                training=False,
                description="localization validation",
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
                f"val_IoU={val_metrics['iou']:.4f}"
            )

            metadata = {
                "stage": "localization",
                "epoch": epoch,
                "threshold": self.threshold,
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

        print(f"Localization training complete in {elapsed}.")
        print(f"History saved to {self.history_path}")

        return self.history
