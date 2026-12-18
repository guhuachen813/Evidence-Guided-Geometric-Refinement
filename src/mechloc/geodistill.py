"""Geometry distillation (GeoDistill).

The head predicts a box from the frozen final features. It is first fitted on
clean-image expert boxes, then distilled into photograph space: the teacher's
four corners are transported through the registered homography and enclosed by
an axis-aligned box, which becomes the student target.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class GeoHead(nn.Module):
    """1x1 conv -> ReLU -> GAP -> linear -> sigmoid, giving (cx, cy, w, h)."""

    def __init__(self, in_channels: int = 1024, mid: int = 16):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, mid, 1)
        self.fc = nn.Linear(mid, 4)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv(feat))
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return torch.sigmoid(self.fc(x))


def to_corners(v: torch.Tensor) -> torch.Tensor:
    """(cx, cy, w, h) -> (x0, y0, x1, y1), clipped to [0, 1]."""
    return torch.cat([v[:, :2] - v[:, 2:] / 2, v[:, :2] + v[:, 2:] / 2], 1).clamp(0, 1)


def transport_box(box: torch.Tensor, H: np.ndarray, size: int = 224) -> torch.Tensor:
    """Transport the four corners of a clean-image box into photograph space.

    ``box`` is normalized (x0, y0, x1, y1) on the clean image; ``H`` maps clean
    pixel coordinates to photograph pixel coordinates. The returned box is the
    axis-aligned enclosure of the transported corners, normalized to [0, 1].
    """
    b = box.detach().cpu().numpy() * size
    pts = np.array([[b[0], b[1], 1], [b[2], b[1], 1], [b[0], b[3], 1], [b[2], b[3], 1]], float).T
    q = H @ pts
    q = q[:2] / q[2]
    q = np.clip(q / size, 0, 1)
    return torch.tensor([q[0].min(), q[1].min(), q[0].max(), q[1].max()], dtype=box.dtype)


def giou(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Generalized IoU for normalized corner boxes."""
    ix0 = torch.maximum(pred[:, 0], target[:, 0])
    iy0 = torch.maximum(pred[:, 1], target[:, 1])
    ix1 = torch.minimum(pred[:, 2], target[:, 2])
    iy1 = torch.minimum(pred[:, 3], target[:, 3])
    inter = (ix1 - ix0).clamp(min=0) * (iy1 - iy0).clamp(min=0)
    ap = (pred[:, 2] - pred[:, 0]).clamp(min=0) * (pred[:, 3] - pred[:, 1]).clamp(min=0)
    at = (target[:, 2] - target[:, 0]).clamp(min=0) * (target[:, 3] - target[:, 1]).clamp(min=0)
    union = (ap + at - inter).clamp_min(1e-8)
    cx0 = torch.minimum(pred[:, 0], target[:, 0])
    cy0 = torch.minimum(pred[:, 1], target[:, 1])
    cx1 = torch.maximum(pred[:, 2], target[:, 2])
    cy1 = torch.maximum(pred[:, 3], target[:, 3])
    hull = (cx1 - cx0).clamp_min(1e-8) * (cy1 - cy0).clamp_min(1e-8)
    return inter / union - (hull - union) / hull


def box_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean absolute corner error plus one minus GIoU."""
    return (pred - target).abs().mean() + (1 - giou(pred, target)).mean()


def flip_boxes_horizontal(boxes: torch.Tensor) -> torch.Tensor:
    """Reflect normalized (x0, y0, x1, y1) boxes across x = 0.5."""
    x0, y0, x1, y1 = boxes.unbind(dim=1)
    return torch.stack([1 - x1, y0, 1 - x0, y1], dim=1)


def distillation_loss(head: GeoHead, feat: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Average losses for original and width-flipped cached features.

    ``feat`` has shape (N, C, H, W) and ``target`` contains normalized corner
    boxes. Both passes use the same head; the reflected pass predicts a box
    from flipped features and compares it to the reflected teacher box.
    """
    pred = to_corners(head(feat))
    pred_flipped = to_corners(head(feat.flip(-1)))
    return 0.5 * (box_loss(pred, target) + box_loss(pred_flipped, flip_boxes_horizontal(target)))
