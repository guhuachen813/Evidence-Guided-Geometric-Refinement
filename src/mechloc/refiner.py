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

FINDINGS = ["cardi", "eff", "atel", "ede"]

# Descriptor layout used by the reported models: 131 slots, of which 87 carry
# evidence and 44 are held at zero (see descriptor.py). A deployment build can
# drop the 44 inert slots and feed 87 + 4 one-hot values instead; the mapping
# from a 131-slot checkpoint to that compact head is given in compact_head().
N_SLOTS = 131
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

    Parameters: 135*16+16 + 16*4+4 + 4*4 = 2,260 with the 131-slot layout,
    1,556 for the compact 91-input head.
    """

    def __init__(self, n_slots: int = N_SLOTS, hidden: int = 16, arms: str = "complete"):
        super().__init__()
        self.n_slots = n_slots
        self.arms = arms
        self.bias = nn.Parameter(torch.zeros(len(FINDINGS), 4))
        if arms != "constant_residual":
            self.net = nn.Sequential(
                nn.Linear(n_slots + N_ONEHOT, hidden),
                nn.ReLU(),
                nn.Linear(hidden, 4),
            )
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor, finding: torch.Tensor, b_geo: torch.Tensor):
        """z: standardized descriptor, finding: long tensor, b_geo: base box."""
        r = self.bias[finding]
        if self.arms != "constant_residual":
            code = F.one_hot(finding, N_ONEHOT).float()
            r = r + self.net(torch.cat([z, code], 1))
        v = center_size(b_geo).clamp(1e-3, 1 - 1e-3)
        v = torch.sigmoid(torch.logit(v) + ALPHA * torch.tanh(r))
        return corners(v)


def compact_head(state: dict, keep: list[int]) -> dict:
    """Map a 131-slot checkpoint onto the compact head.

    ``keep`` lists the 87 active slot indices; the one-hot block follows them.
    The returned state dict has the same function because the dropped inputs
    are identically zero.
    """
    idx = list(keep) + [N_SLOTS + i for i in range(N_ONEHOT)]
    out = {k: v.clone() for k, v in state.items() if not k.startswith("net.0.")}
    for k, v in state.items():
        if k == "net.0.weight":
            out[k] = v[:, idx].clone()
        elif k == "net.0.bias":
            out[k] = v.clone()
    return out


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
