# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

"""Compact confusion-matrix metrics used during model training."""

import torch


def update_confusion_matrix(confmat, preds, labels, num_classes, ignore_index=-1):
    """Accumulate predictions into a rows-as-labels confusion matrix.

    Args:
        confmat:
            square confusion matrix to update in place
        preds:
            integer prediction tensor
        labels:
            integer target tensor with the same number of elements as preds
        num_classes:
            number of prediction and target classes
        ignore_index:
            target value excluded from metric computation
    """
    preds = preds.reshape(-1)
    labels = labels.reshape(-1)

    valid = (
        (labels != ignore_index)
        & (labels >= 0)
        & (labels < num_classes)
        & (preds >= 0)
        & (preds < num_classes)
    )

    if valid.any():
        indices = num_classes * labels[valid] + preds[valid]

        confmat += torch.bincount(
            indices,
            minlength=num_classes**2,
        ).reshape(num_classes, num_classes)

    return confmat


def _per_class_scores(confmat):
    true_positive = confmat.diag()

    false_positive = confmat.sum(dim=0) - true_positive
    false_negative = confmat.sum(dim=1) - true_positive

    denominator = true_positive + false_positive + false_negative

    iou = torch.zeros_like(true_positive)
    f1 = torch.zeros_like(true_positive)
    present = denominator > 0

    iou[present] = true_positive[present] / denominator[present]
    f1[present] = 2 * true_positive[present] / (
        2 * true_positive[present]
        + false_positive[present]
        + false_negative[present]
    )

    return iou, f1, present


def _mean_present(scores, present):
    selected = scores[present]
    return selected.mean().item() if selected.numel() else 0.0


def _building_iou(confmat):
    actual_building = confmat[1:, :].sum()
    predicted_building = confmat[:, 1:].sum()

    intersection = confmat[1:, 1:].sum()
    union = actual_building + predicted_building - intersection

    return (intersection / union).item() if union.item() > 0 else 0.0


def _damage_miou(iou, present, damage_class_ids):
    class_ids = torch.as_tensor(
        damage_class_ids,
        device=iou.device,
        dtype=torch.long,
    )
    class_ids = class_ids[(class_ids >= 0) & (class_ids < iou.numel())]

    if not class_ids.numel():
        return 0.0

    return _mean_present(iou[class_ids], present[class_ids])


def compute_localization_metrics(confmat):
    """Compute building F1 and IoU for binary localization.

    Args:
        confmat:
            2-by-2 confusion matrix for background and building
    """
    if confmat.shape != (2, 2):
        raise ValueError(
            "Localization metrics require a 2-by-2 confusion matrix, "
            f"got {tuple(confmat.shape)}"
        )

    iou, f1, _ = _per_class_scores(confmat.float())

    return {
        "f1": f1[1].item(),
        "iou": iou[1].item(),
    }


def compute_segmentation_metrics(confmat, damage_class_ids=(1, 2, 3, 4)):
    """Compute compact metrics for multiclass damage segmentation.

    Args:
        confmat:
            square confusion matrix for all segmentation classes
        damage_class_ids:
            building class IDs included in damage mIoU
    """
    if confmat.ndim != 2 or confmat.shape[0] != confmat.shape[1]:
        raise ValueError(f"Expected a square confusion matrix, got {confmat.shape}")

    confmat = confmat.float()
    iou, f1, present = _per_class_scores(confmat)
    
    return {
        "f1": _mean_present(f1, present),
        "miou": _mean_present(iou, present),
        "building_iou": _building_iou(confmat),
        "damage_miou": _damage_miou(iou, present, damage_class_ids),
    }


def compute_training_metrics(confmat, damage_class_ids=(1, 2, 3, 4)):
    """Backward-compatible alias for damage-segmentation metrics."""
    return compute_segmentation_metrics(confmat, damage_class_ids)
