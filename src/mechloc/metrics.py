"""Localization metrics on the 224 x 224 photograph grid."""
from __future__ import annotations

import numpy as np

SIZE = 224
THRESHOLDS = tuple(np.arange(0.05, 1.0, 0.05))


def quant(box, size: int = SIZE) -> np.ndarray:
    """Round normalized boxes to the pixel grid.

    The lower corner is clipped to [0, size-2] and the upper corner to
    [lower+1, size] along each axis, which guarantees at least one pixel and
    uses exclusive upper bounds.
    """
    b = np.asarray(box, dtype=float).copy()
    lower = np.clip(np.rint(b[..., :2] * size), 0, size - 2)
    upper = np.clip(np.rint(b[..., 2:] * size), lower + 1, size)
    return np.concatenate([lower, upper], -1) / size


def iou(box: np.ndarray, gt: np.ndarray) -> float:
    inter = np.clip(np.minimum(box[2:], gt[2:]) - np.maximum(box[:2], gt[:2]), 0, None).prod()
    union = (box[2:] - box[:2]).prod() + (gt[2:] - gt[:2]).prod() - inter
    return float(inter / union) if union > 0 else 0.0


def best_iou(box, gts) -> float:
    """Best overlap over the valid reference boxes of one finding."""
    box = quant(box)
    return max(iou(box, quant(g)) for g in gts)


def ncd(box, gts) -> float:
    """Normalized center distance to the maximum-IoU reference."""
    box = quant(box)
    scores = [iou(box, quant(g)) for g in gts]
    ref = quant(gts[int(np.argmax(scores))])
    area = max((ref[2] - ref[0]) * (ref[3] - ref[1]), 1e-9)
    c1 = (box[:2] + box[2:]) / 2
    c2 = (ref[:2] + ref[2:]) / 2
    return float(np.linalg.norm(c1 - c2) / np.sqrt(area))


def ior(box, gts) -> float:
    """Intersection over prediction area for the maximum-IoU reference."""
    box = quant(box)
    scores = [iou(box, quant(g)) for g in gts]
    ref = quant(gts[int(np.argmax(scores))])
    inter = np.clip(np.minimum(box[2:], ref[2:]) - np.maximum(box[:2], ref[:2]), 0, None).prod()
    return float(inter / max((box[2:] - box[:2]).prod(), 1e-9))


def acc_curve(boxes, gts_list, taus=THRESHOLDS) -> dict:
    """Fraction of images with IoU >= tau, evaluated per threshold.

    MaxBoxAcc is the maximum of this curve over the reported threshold set;
    it is reported alongside a fixed-threshold value because the maximum is
    optimistically biased by construction.
    """
    ious = np.array([best_iou(b, g) for b, g in zip(boxes, gts_list)])
    return {float(t): float((ious >= t).mean()) for t in taus}
