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
                   layer: int = LAYER) -> torch.Tensor:
    """Return the adapted class logit for diagnostics, not a training CAM."""
    feat = adapter(model.features(x))
    return model.classifier(feat.mean((2, 3)))[:, cls]


def training_response(feat: torch.Tensor, weight: torch.Tensor, size: int = 224) -> torch.Tensor:
    """Differentiable CAM used for paired supervision on final features."""
    cam = torch.einsum("k,bkyx->byx", weight, feat).relu()
    cam = cam / cam.amax(dim=(1, 2), keepdim=True).clamp_min(1e-8)
    return F.interpolate(cam[:, None], size=(size, size), mode="bilinear", align_corners=False)[:, 0]


def alignment_loss(adapter: Adapter, classifier: nn.Linear, f_photo: torch.Tensor,
                   f_clean: torch.Tensor, cam_target: torch.Tensor, prob_target: torch.Tensor,
                   support: torch.Tensor, cls: int = 1, identity: float = 0.5) -> torch.Tensor:
    """Response, probability, support and identity terms.

    Training takes frozen cached features and photograph-space targets. The
    pointwise adapter and training CAM commute with horizontal feature flips.
    Flipping both response and target preserves MSE, so the historical 1.0
    and 0.5 response terms combine to 1.5.
    """
    f_photo, f_clean = f_photo.detach(), f_clean.detach()
    cam_target, prob_target, support = cam_target.detach(), prob_target.detach(), support.detach()
    w = classifier.weight[cls].detach()
    size = cam_target.shape[-1]
    adapted = adapter(f_photo)
    cam = training_response(adapted, w, size)
    bias = None if classifier.bias is None else classifier.bias.detach()
    prob = F.linear(adapted.mean((2, 3)), classifier.weight.detach(), bias).softmax(1)[:, cls]
    mask = F.interpolate(support[:, None], size=(size, size), mode="bilinear", align_corners=False)[:, 0]
    loss = (1.5 * F.mse_loss(cam, cam_target) + 0.5 * F.mse_loss(prob, prob_target)
            + 0.1 * (cam * (1 - mask)).mean())
    if identity:
        loss = loss + identity * F.mse_loss(training_response(adapter(f_clean), w, size),
                                           training_response(f_clean, w, size))
    return loss


def spatial_attribution(model, adapter: Adapter, x: torch.Tensor, cls: int = 1,
                        layer: int = LAYER) -> torch.Tensor:
    """LayerCAM-style readout with gradients only from the late tap A onward.

    Use an eval-mode torchvision DenseNet. Supports ordinary tensors and
    callers using no_grad or inference_mode. Parameter .grad is untouched.
    """
    if not 0 <= layer < len(model.features):
        raise ValueError("layer must index the DenseNet feature stack")
    with torch.inference_mode(False):
        with torch.no_grad():
            A = model.features[:layer + 1](x).detach().requires_grad_(True)
            w, _ = fold_readout(model.classifier.weight[cls], adapter)
        with torch.enable_grad():
            feat = model.features[layer + 1:](A)
            # The absent bias and adapter offset are constant with respect to A.
            score = F.linear(feat.mean((2, 3)), w)
            g, = torch.autograd.grad(score.sum(), A)
        with torch.no_grad():
            m = F.relu((F.relu(g) * A).sum(1, keepdim=True))
            m = m - m.amin(dim=(2, 3), keepdim=True)
            m = m / m.amax(dim=(2, 3), keepdim=True).clamp_min(1e-8)
            return F.interpolate(m, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]


def decode_box(M: torch.Tensor, tau: float = TAU):
    """Enclosure of pixels above tau * max(M), in normalized exclusive bounds."""
    h, w = M.shape
    mask = M >= tau * float(M.max())
    rows = torch.nonzero(mask.any(1)).flatten()
    cols = torch.nonzero(mask.any(0)).flatten()
    if rows.numel() == 0:
        return M.new_tensor([0.0, 0.0, 1.0, 1.0])
    return torch.stack([cols[0], rows[0], cols[-1] + 1, rows[-1] + 1]).to(M.dtype) / M.new_tensor([w, h, w, h])
