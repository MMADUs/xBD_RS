# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

"""
Loss functions for two-stage building damage segmentation.

Stage 1 localization combines binary focal and Dice losses for building masks.
Stage 2 damage segmentation combines multiclass focal, Dice, and cross-entropy
losses for background and four building-damage classes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Multiclass focal loss with optional class weights.

    Args:
        gamma:
            focal loss power factor
        ignore_index:
            class index to ignore in the loss computation
        class_weights:
            each class weights in the loss computation
        label_smoothing:
            cross entropy label smoothing args
    """

    def __init__(
        self,
        gamma: float = 2.0,
        ignore_index: int = -1,
        class_weights: list[float] | None = None,
        label_smoothing: float = 0.0,
    ):
        super().__init__()

        self.gamma = gamma
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing

        if class_weights is None:
            self.class_weights = None
        else:
            weights = torch.as_tensor(class_weights, dtype=torch.float32)
            self.register_buffer("class_weights", weights)

    def forward(self, logits, targets):
        valid = targets != self.ignore_index

        if not valid.any():
            return logits.sum(dtype=torch.float32) * 0.0

        safe_targets = targets.masked_fill(~valid, 0)

        cross_entropy = F.cross_entropy(
            logits,
            safe_targets,
            weight=self.class_weights,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )

        probabilities = F.softmax(logits, dim=1, dtype=torch.float32)

        target_probabilities = probabilities.gather(
            dim=1,
            index=safe_targets.unsqueeze(1),
        ).squeeze(1)

        focal_factor = (1.0 - target_probabilities).pow(self.gamma)
        focal = focal_factor * cross_entropy

        if self.class_weights is None:
            denominator = valid.sum()
        else:
            target_weights = self.class_weights[safe_targets]
            denominator = target_weights[valid].sum()

        return focal[valid].sum() / denominator.clamp_min(1.0)


class DiceLoss(nn.Module):
    """
    Multiclass Dice Loss averaged over classes (macro).

    Args:
        num_classes:
            number of classes in the segmentation task
        smooth:
            smoothing factor to avoid division by zero
        ignore_index:
            class index to ignore in the loss computation
    """

    def __init__(
        self,
        num_classes: int,
        smooth: float = 1.0,
        ignore_index: int = -1,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        """
        Args:
            logits:
                [B, C, H, W] raw model outputs
            targets:
                [B, H, W] integer class labels
        """
        valid = targets != self.ignore_index
        safe_targets = targets.masked_fill(~valid, 0)

        probs = F.softmax(logits, dim=1, dtype=torch.float32)

        targets_oh = F.one_hot(safe_targets, self.num_classes)
        targets_oh = targets_oh.permute(0, 3, 1, 2).float()

        mask = valid.unsqueeze(1)
        probs = probs * mask
        targets_oh = targets_oh * mask

        # flatten spatial dims
        probs_flat = probs.view(probs.shape[0], self.num_classes, -1)  # [B, C, N]
        targets_flat = targets_oh.view(targets_oh.shape[0], self.num_classes, -1)

        intersection = (probs_flat * targets_flat).sum(dim=2)  # [B, C]
        union = probs_flat.sum(dim=2) + targets_flat.sum(dim=2)  # [B, C]

        dice_per_class = (2.0 * intersection + self.smooth) / (union + self.smooth)

        valid_images = valid.flatten(1).any(dim=1)
        loss_per_image = 1.0 - dice_per_class.mean(dim=1)

        return (loss_per_image * valid_images).sum() / valid_images.sum().clamp_min(1)


def _binary_inputs(logits, targets):
    if logits.ndim == 4 and logits.shape[1] == 1:
        logits = logits.squeeze(1)

    if targets.ndim == 4 and targets.shape[1] == 1:
        targets = targets.squeeze(1)

    if logits.shape != targets.shape:
        raise ValueError(
            "Binary logits and targets must have matching shapes, "
            f"got {tuple(logits.shape)} and {tuple(targets.shape)}"
        )

    return logits, targets


class BinaryFocalLoss(nn.Module):
    """
    Binary focal loss for building localization.

    Args:
        gamma:
            focal loss power factor
        alpha:
            optional weight for building pixels, between 0 and 1
        ignore_index:
            target value excluded from the loss computation
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float | None = None,
        ignore_index: int = -1,
    ):
        super().__init__()

        if alpha is not None and not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be between 0 and 1, got {alpha}")

        self.gamma = gamma
        self.alpha = alpha
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        logits, targets = _binary_inputs(logits, targets)
        valid = targets != self.ignore_index

        if not valid.any():
            return logits.sum(dtype=torch.float32) * 0.0

        safe_targets = targets.masked_fill(~valid, 0).float()
        float_logits = logits.float()

        cross_entropy = F.binary_cross_entropy_with_logits(
            float_logits,
            safe_targets,
            reduction="none",
        )

        probabilities = torch.sigmoid(float_logits)
        target_probabilities = probabilities * safe_targets + (1.0 - probabilities) * (
            1.0 - safe_targets
        )

        focal = (1.0 - target_probabilities).pow(self.gamma) * cross_entropy

        if self.alpha is not None:
            alpha_factor = self.alpha * safe_targets + (1.0 - self.alpha) * (
                1.0 - safe_targets
            )
            focal = alpha_factor * focal

        return focal[valid].mean()


class BinaryDiceLoss(nn.Module):
    """
    Soft Dice loss for the building class.

    Args:
        smooth:
            smoothing factor to avoid division by zero
        ignore_index:
            target value excluded from the loss computation
    """

    def __init__(self, smooth: float = 1.0, ignore_index: int = -1):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        logits, targets = _binary_inputs(logits, targets)
        valid = targets != self.ignore_index
        safe_targets = targets.masked_fill(~valid, 0).float()

        probabilities = torch.sigmoid(logits.float()) * valid
        safe_targets = safe_targets * valid

        probabilities = probabilities.flatten(1)
        safe_targets = safe_targets.flatten(1)

        intersection = (probabilities * safe_targets).sum(dim=1)
        denominator = probabilities.sum(dim=1) + safe_targets.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)

        valid_images = valid.flatten(1).any(dim=1)
        loss = (1.0 - dice) * valid_images

        return loss.sum() / valid_images.sum().clamp_min(1)


class LocalizationLoss(nn.Module):
    """
    Equal-weight binary focal and Dice loss for Stage 1.

    Args:
        focal_weight:
            weight for the binary focal loss
        dice_weight:
            weight for the binary Dice loss
        focal_gamma:
            focal loss power factor
        focal_alpha:
            optional weight for building pixels, between 0 and 1
        ignore_index:
            target value excluded from both loss computations
    """

    def __init__(
        self,
        focal_weight: float = 1.0,
        dice_weight: float = 1.0,
        focal_gamma: float = 2.0,
        focal_alpha: float | None = None,
        ignore_index: int = -1,
    ):
        super().__init__()

        self.focal_weight = focal_weight
        self.dice_weight = dice_weight

        self.focal = BinaryFocalLoss(
            gamma=focal_gamma,
            alpha=focal_alpha,
            ignore_index=ignore_index,
        )
        self.dice = BinaryDiceLoss(ignore_index=ignore_index)

    def components(self, logits, targets):
        focal_loss = self.focal(logits, targets)
        dice_loss = self.dice(logits, targets)

        total_loss = self.focal_weight * focal_loss + self.dice_weight * dice_loss

        return {
            "loss": total_loss,
            "focal": focal_loss,
            "dice": dice_loss,
        }

    def forward(self, logits, targets):
        losses = self.components(logits, targets)

        return losses["loss"], losses["focal"], losses["dice"]


class SegmentationLoss(nn.Module):
    """
    Damage segmentation loss combining focal, Dice, and cross-entropy.

    Args:
        num_classes:
            number of classes in the segmentation task
        ce_weight:
            weight for the cross-entropy loss
        dice_weight:
            weight for the Dice loss
        focal_weight:
            weight for the focal loss
        focal_gamma:
            focal loss power factor
        label_smoothing:
            label smoothing factor
        ignore_index:
            class index to ignore in the loss computation
        class_weights:
            each class weight in the loss computation
    """

    def __init__(
        self,
        num_classes: int,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        focal_weight: float = 1.0,
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.0,
        ignore_index: int = -1,
        class_weights: list[float] | None = None,
    ):
        super().__init__()

        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.label_smoothing = label_smoothing
        self.ignore_index = ignore_index

        self.focal = FocalLoss(
            gamma=focal_gamma,
            ignore_index=ignore_index,
            class_weights=class_weights,
            label_smoothing=label_smoothing,
        )
        self.dice = DiceLoss(num_classes=num_classes, ignore_index=ignore_index)

    def components(self, logits, targets):
        if not (targets != self.ignore_index).any():
            zero = logits.sum(dtype=torch.float32) * 0.0

            return {
                "loss": zero,
                "focal": zero,
                "dice": zero,
                "cross_entropy": zero,
            }

        ce_loss = F.cross_entropy(
            logits,
            targets,
            weight=self.focal.class_weights,
            label_smoothing=self.label_smoothing,
            ignore_index=self.ignore_index,
        )
        focal_loss = self.focal(logits, targets)
        dice_loss = self.dice(logits, targets)

        total_loss = (
            self.focal_weight * focal_loss
            + self.dice_weight * dice_loss
            + self.ce_weight * ce_loss
        )

        return {
            "loss": total_loss,
            "focal": focal_loss,
            "dice": dice_loss,
            "cross_entropy": ce_loss,
        }

    def forward(self, logits, targets):
        losses = self.components(logits, targets)
        
        return losses["loss"], losses["cross_entropy"], losses["dice"]
