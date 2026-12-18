"""Evidence-guided box refinement (EviRefine).

The corrector takes the standardized evidence descriptor, a one-hot finding
code and the GeoDistill base box, and returns a corrected box in normalized
corner coordinates. The update is applied to the center and size of the base
box in logit space and is bounded by alpha = 0.5, so each coordinate can be
rescaled by a factor between exp(-0.5) and exp(+0.5).
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .descriptor import ARMS, N_FEATURES, apply_arm

FINDINGS = ["cardi", "eff", "atel", "ede"]

N_ONEHOT = 4
ALPHA = 0.5


def center_size(box: torch.Tensor) -> torch.Tensor:
    """(x0, y0, x1, y1) -> (cx, cy, w, h)."""
    return torch.cat([(box[:, :2] + box[:, 2:]) / 2, box[:, 2:] - box[:, :2]], 1)


def corners(cs: torch.Tensor) -> torch.Tensor:
    """(cx, cy, w, h) -> (x0, y0, x1, y1), clipped to the unit square."""
    return torch.cat([cs[:, :2] - cs[:, 2:] / 2, cs[:, :2] + cs[:, 2:] / 2], 1).clamp(0, 1)


class EviRefine(nn.Module):
    """Two-layer residual predictor with a finding-specific bias.

    The 91 inputs (87 evidence values and four finding indicators) give
    1,556 parameters at the default width.
    """

    def __init__(self, hidden: int = 16, arms: str = "complete"):
        super().__init__()
        if arms not in (*ARMS, "constant_residual"):
            raise ValueError(f"unknown EviRefine arm: {arms}")
        self.arms = arms
        self.bias = nn.Parameter(torch.zeros(len(FINDINGS), 4))
        if arms != "constant_residual":
            self.net = nn.Sequential(
                nn.Linear(N_FEATURES + N_ONEHOT, hidden),
                nn.ReLU(),
                nn.Linear(hidden, 4),
            )
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor, finding: torch.Tensor, b_geo: torch.Tensor):
        """z: standardized descriptor, finding: long tensor, b_geo: base box."""
        r = self.bias[finding]
        if self.arms != "constant_residual":
            if self.arms != "complete":
                # Retained box coordinates have already been standardized.
                coords = z[:, 20:24] if self.arms == "without_response" else None
                z = apply_arm(z, self.arms, coords)
            code = F.one_hot(finding, N_ONEHOT).to(z.dtype)
            r = r + self.net(torch.cat([z, code], 1))
        v = center_size(b_geo).clamp(1e-3, 1 - 1e-3)
        v = torch.sigmoid(torch.logit(v) + ALPHA * torch.tanh(r))
        return corners(v)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
