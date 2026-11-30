# Copyright 2025-2026 Muhammad Nizwa. All rights reserved.

"""
Collection of evaluation metrics function

1. Localization training stage: per class score + building IoU
2. Damage training stage: per class score + damage mIoU + building IoU
"""

import torch


def update_confusion_matrix(confmat, preds, labels, num_classes, ignore_index=-1):
    """
    Update a confusion matrix from segmentation predictions without storing pixels.
    """
    preds = preds.reshape(-1)
    labels = labels.reshape(-1)

    if ignore_index >= 0:
        keep = labels != ignore_index
        preds = preds[keep]
        labels = labels[keep]

    valid = (
        (labels >= 0) & (labels < num_classes) & (preds >= 0) & (preds < num_classes)
    )

    if valid.any().item():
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

    iou_denominator = true_positive + false_positive + false_negative
    f1_denominator = 2 * true_positive + false_positive + false_negative

    present = iou_denominator > 0

    iou = torch.zeros_like(true_positive)
    f1 = torch.zeros_like(true_positive)

    iou[present] = true_positive[present] / iou_denominator[present]
    f1[present] = 2 * true_positive[present] / f1_denominator[present]

    return iou, f1, present


def _mean_present(scores, present):
    scores = scores[present]
    return scores.mean().item() if scores.numel() > 0 else 0.0


def _building_iou(confmat):
    # rows are ground truth, columns are predictions, and class 0 is background.
    actual_building = confmat[1:, :].sum()
    predicted_building = confmat[:, 1:].sum()
    intersection = confmat[1:, 1:].sum()

    union = actual_building + predicted_building - intersection

    return (intersection / union).item() if union.item() > 0 else 0.0


def _damage_miou(iou, present, damage_class_ids):
    damage_ids = torch.as_tensor(damage_class_ids, device=iou.device, dtype=torch.long)
    damage_ids = damage_ids[damage_ids < iou.numel()]

    return _mean_present(iou[damage_ids], present[damage_ids])


def compute_training_metrics(confmat, damage_class_ids=(2, 3, 4)):
    """
    Compute macro F1, macro IoU, building IoU, and damage-only mIoU.
    """
    confmat = confmat.float()
    iou, f1, present = _per_class_scores(confmat)

    return {
        "f1": _mean_present(f1, present),
        "miou": _mean_present(iou, present),
        "building_iou": _building_iou(confmat),
        "damage_miou": _damage_miou(iou, present, damage_class_ids),
    }
