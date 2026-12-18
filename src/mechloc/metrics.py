"""Localization metrics on the 224 x 224 photograph grid."""
from __future__ import annotations

import numpy as np

SIZE = 224
THRESHOLDS = tuple(i / 100 for i in range(5, 100, 5))


def quant(box, size: int = SIZE) -> np.ndarray:
    """Round normalized boxes to the pixel grid.

    The lower corner is clipped to [0, size-2] and the upper corner to
    [lower+1, size] along each axis, which guarantees at least one pixel and
    uses exclusive upper bounds.
    """
    b = np.asarray(box, dtype=float)
    if b.ndim == 0 or b.shape[-1] != 4:
        raise ValueError("predicted boxes must have shape (..., 4)")
    if not np.isfinite(b).all():
        raise ValueError("non-finite predicted box")
    lower = np.clip(np.rint(b[..., :2] * size), 0, size - 2)
    upper = np.clip(np.rint(b[..., 2:] * size), lower + 1, size)
    return np.concatenate([lower, upper], -1) / size


def iou(box: np.ndarray, gt: np.ndarray) -> float:
    inter = np.clip(np.minimum(box[2:], gt[2:]) - np.maximum(box[:2], gt[:2]), 0, None).prod()
    union = (box[2:] - box[:2]).prod() + (gt[2:] - gt[:2]).prod() - inter
    return float(inter / union) if union > 0 else 0.0


def valid_references(gts) -> np.ndarray:
    """Keep finite, positive-area reference boxes in normalized coordinates."""
    refs = np.asarray(gts, dtype=float)
    if refs.size == 0:
        return np.empty((0, 4))
    if refs.ndim != 2 or refs.shape[1] != 4:
        raise ValueError("references must have shape (N, 4)")
    return refs[np.isfinite(refs).all(1) & ((0 <= refs) & (refs <= 1)).all(1)
                & (refs[:, 2:] > refs[:, :2]).all(1)]


def require_positive(gts) -> np.ndarray:
    refs = valid_references(gts)
    if len(refs) == 0:
        raise ValueError("localization metrics require at least one valid positive reference box")
    return refs


def _overlaps(box, gts):
    # The official scorer rounds predictions, but uses the supplied pixel-space
    # reference endpoints without quantizing them a second time.
    if np.shape(box) != (4,):
        raise ValueError("expected one predicted box of shape (4,)")
    pred = quant(box) * SIZE
    refs = require_positive(gts) * SIZE
    inter = np.clip(np.minimum(pred[2:], refs[:, 2:]) - np.maximum(pred[:2], refs[:, :2]), 0, None).prod(1)
    area = (refs[:, 2:] - refs[:, :2]).prod(1)
    pred_area = (pred[2:] - pred[:2]).prod()
    return pred, refs, area, inter / (pred_area + area - inter), inter / pred_area


def best_iou(box, gts) -> float:
    """Maximum IoU over valid reference boxes of one positive finding."""
    return float(_overlaps(box, gts)[3].max())


def ncd(box, gts) -> float:
    """Center distance to a maximum-IoU reference; break ties by smaller NCD."""
    pred, refs, area, overlap, _ = _overlaps(box, gts)
    c1 = (pred[:2] + pred[2:]) / 2
    c2 = (refs[:, :2] + refs[:, 2:]) / 2
    d = np.linalg.norm(c1 - c2, axis=1) / np.sqrt(area)
    return float(d[np.lexsort((d, -overlap))[0]])


def ior(box, gts) -> float:
    """Maximum intersection over prediction area, selected independently of IoU."""
    return float(_overlaps(box, gts)[4].max())


def threshold_ious(predict_box, gts) -> dict:
    """Score one photograph; predict_box(tau) reruns all threshold-dependent stages."""
    refs = require_positive(gts)
    curve = {}
    for tau in THRESHOLDS:
        box = np.array(predict_box(tau), dtype=float, copy=True)
        curve[tau] = best_iou(box, refs)
        if tau == 0.45:
            fixed = box
    return {"iou45": curve[0.45], "o_iou": max(curve.values()),
            "t_iou": float(np.mean(list(curve.values()))), "ncd": ncd(fixed, refs),
            "ior": ior(fixed, refs), "curve": curve}


def acc_curve(boxes, gts_list, taus=THRESHOLDS) -> dict:
    """Fraction of images with IoU >= tau for fixed predictions (not O/T-IoU)."""
    if len(boxes) != len(gts_list) or not len(boxes):
        raise ValueError("a nonempty reference list is required for each box")
    ious = np.array([best_iou(b, g) for b, g in zip(boxes, gts_list)])
    return {float(t): float((ious >= t).mean()) for t in taus}
