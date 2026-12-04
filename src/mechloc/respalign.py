"""Response alignment (RespAlign).

A low-rank residual adapter is fitted on registered pairs against a clean-image
class response. At inference the adapter is folded into the target-class readout
and the response is obtained by reweighting the intermediate representation A
with the positive gradient of the adapted logit (LayerCAM-style attribution).
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

# Index of the third transition block in torchvision's DenseNet-121 feature
# stack. Its output is 512 x 7 x 7 for a 224 x 224 input and is the map A used
# by the attribution.
LAYER = 9
TAU = 0.45


class Adapter(nn.Module):
    """F + W2(W1 F + a1), with rank at most 16 and an identity initialization."""

    def __init__(self, channels: int = 1024, rank: int = 16):
        super().__init__()
        self.w1 = nn.Conv2d(channels, rank, 1)
        self.w2 = nn.Conv2d(rank, channels, 1, bias=False)
        nn.init.zeros_(self.w2.weight)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return feat + self.w2(self.w1(feat))


def adapter_parameters(channels: int = 1024, rank: int = 16) -> int:
    return channels * rank + rank + rank * channels


def fold_readout(w: torch.Tensor, adapter: Adapter) -> tuple[torch.Tensor, torch.Tensor]:
    """Absorb the adapter into a target-class readout vector.

    Returns (w_eff, kappa) with s = mean_uv(w_eff^T F_uv) + kappa.
    """
    w1 = adapter.w1.weight[:, :, 0, 0]
    a1 = adapter.w1.bias
    w2 = adapter.w2.weight[:, :, 0, 0]
    w_eff = w + w1.T @ w2.T @ w
    kappa = w @ (w2 @ a1)
    return w_eff, kappa


@torch.no_grad()
def class_response(model, adapter: Adapter, x: torch.Tensor, cls: int = 1,
                   layer: int = LAYER):
    """Forward-only class activation on the adapted final features.

    This is the quantity used as the paired training target (Eq. 13).
    """
    feat = adapter(model.features(x))
    logit = model.classifier(F.adaptive_avg_pool2d(feat, 1).flatten(1))
    return logit[:, cls]


def spatial_attribution(model, adapter: Adapter, x: torch.Tensor, cls: int = 1,
                        layer: int = LAYER) -> torch.Tensor:
    """LayerCAM-style reweighting at A through the adapted readout (Eq. 15).

    Returns the response map M normalized to [0, 1] at the input resolution.
    """
    store = {}

    def hook(_m, _i, out):
        store["A"] = out
        out.register_hook(lambda g: store.__setitem__("g", g))

    handle = model.features[layer].register_forward_hook(hook)
    try:
        feat = model.features(x)
    finally:
        handle.remove()
    adapted = adapter(feat)
    logit = model.classifier(F.adaptive_avg_pool2d(adapted, 1).flatten(1))[:, cls]
    model.zero_grad(set_to_none=True)
    adapter.zero_grad(set_to_none=True)
    logit.sum().backward()
    A, g = store["A"].detach(), store["g"].detach()
    m0 = F.relu((F.relu(g) * A).sum(1, keepdim=True))
    m0 = (m0 - m0.amin(dim=(2, 3), keepdim=True)) / (
        (m0.amax(dim=(2, 3), keepdim=True) - m0.amin(dim=(2, 3), keepdim=True)).clamp(min=1e-8))
    return F.interpolate(m0, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]


def decode_box(M: torch.Tensor, tau: float = TAU):
    """Enclosure of pixels above tau * max(M), in normalized exclusive bounds."""
    h, w = M.shape
    mask = M >= tau * float(M.max())
    rows = torch.nonzero(mask.any(1)).flatten()
    cols = torch.nonzero(mask.any(0)).flatten()
    if rows.numel() == 0:
        return torch.tensor([0.0, 0.0, 1.0, 1.0])
    return torch.tensor([cols[0], rows[0], cols[-1] + 1, rows[-1] + 1], dtype=M.dtype) / torch.tensor([w, h, w, h])
