"""Evidence descriptor for EviRefine.

The descriptor has 87 values, in the following order:

    d = [ pool(J | b_G) , q , { r(S) } , pool(J | U) , pool(M | U) ]

* ``pool(J | b_G)``: 4x4 average pooling of the grayscale photograph inside the
  GeoDistill box (16 values).
* ``q``: box-geometric vector, 15 values.
* ``{r(S)}``: four response statistics over each of the six regions defined by
  the two branch boxes (24 values).
* ``pool(J | U)``: 4x4 average pooling of the photograph inside the enclosure of
  the union of the two boxes (16 values).
* ``pool(M | U)``: the same pooling of the RespAlign response map (16 values).

"""
from __future__ import annotations

import torch
import torch.nn.functional as F

EPS = 1e-9
N_FEATURES = 87

# Evidence groups in descriptor order.
SL = {
    "J_G": (0, 16),
    "geo": (16, 31),
    "region": (31, 55),
    "J_U": (55, 71),
    "M_U": (71, 87),
}


def regions(b_resp: torch.Tensor, b_geo: torch.Tensor, size: int):
    """Boolean masks for the six evidence regions on the `size` grid."""
    g = torch.zeros(size, size, dtype=torch.bool)
    r = torch.zeros(size, size, dtype=torch.bool)
    for box, mask in ((b_geo, g), (b_resp, r)):
        x0, y0, x1, y1 = (box * size).round().long().clamp(0, size)
        mask[y0:y1, x0:x1] = True
    return [r, g, r & g, r & ~g, g & ~r, r | g]


def region_stats(M: torch.Tensor, masks) -> torch.Tensor:
    """Area fraction, mean, max and share of total response."""
    total = float(M.sum()) + EPS
    out = []
    for m in masks:
        n = int(m.sum())
        if n == 0:
            out += [0.0, 0.0, 0.0, 0.0]
            continue
        v = M[m]
        out += [n / (M.shape[0] * M.shape[1]), float(v.mean()), float(v.max()), float(v.sum()) / total]
    return torch.tensor(out, dtype=M.dtype)


def geometry_vector(b_resp: torch.Tensor, b_geo: torch.Tensor) -> torch.Tensor:
    """Corners of both boxes, center offset, log size ratio, IoU, areas."""
    def wh(b):
        return b[2:] - b[:2]

    def area(b):
        w, h = wh(b)
        return float(w * h)

    inter = torch.clamp(torch.minimum(b_resp[2:], b_geo[2:]) - torch.maximum(b_resp[:2], b_geo[:2]), min=0).prod()
    union = area(b_resp) + area(b_geo) - float(inter)
    iou = float(inter) / union if union > 0 else 0.0
    sr = wh(b_resp) / wh(b_geo).clamp(min=EPS)
    return torch.cat([
        b_resp, b_geo,
        (b_resp[:2] + b_resp[2:]) / 2 - (b_geo[:2] + b_geo[2:]) / 2,
        torch.log(sr),
        torch.tensor([iou, area(b_resp), area(b_geo)], dtype=b_geo.dtype),
    ])


def _crop_pool(image: torch.Tensor, box: torch.Tensor, grid: int = 4) -> torch.Tensor:
    """4x4 average pooling inside a normalized box of an H x W image."""
    H, W = image.shape
    x0, y0, x1, y1 = (box * torch.tensor([W, H, W, H], dtype=image.dtype)).round().long().tolist()
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, max(x1, x0 + 1)), min(H, max(y1, y0 + 1))
    crop = image[y0:y1, x0:x1][None, None]
    return F.adaptive_avg_pool2d(crop, grid).flatten()


def build_descriptor(photo: torch.Tensor, response: torch.Tensor,
                     b_resp: torch.Tensor, b_geo: torch.Tensor) -> torch.Tensor:
    """Assemble the 87-value descriptor.

    photo:    (H, W) grayscale photograph in [0, 1]
    response: (H, W) normalized RespAlign map
    b_resp, b_geo: normalized (x0, y0, x1, y1)
    """
    if photo.shape != response.shape:
        raise ValueError("photo and response must share a grid")
    size = photo.shape[0]
    u = torch.tensor([min(float(b_resp[0]), float(b_geo[0])), min(float(b_resp[1]), float(b_geo[1])),
                      max(float(b_resp[2]), float(b_geo[2])), max(float(b_resp[3]), float(b_geo[3]))])
    masks = regions(b_resp, b_geo, size)
    return torch.cat([
        _crop_pool(photo, b_geo),
        geometry_vector(b_resp, b_geo),
        region_stats(response, masks),
        _crop_pool(photo, u),
        _crop_pool(response, u),
    ]).float()  # 16 + 15 + 24 + 16 + 16 = 87


# Ablation arms of Section 4.5.
ARMS = {
    "complete": [],
    "without_appearance": [SL["J_G"], SL["J_U"]],
    "without_response": [SL["geo"], SL["region"], SL["J_U"], SL["M_U"]],
    "without_region": [SL["region"], SL["M_U"]],
}


def apply_arm(z: torch.Tensor, arm: str, b_geo: torch.Tensor | None = None) -> torch.Tensor:
    """Zero the evidence groups removed by an ablation arm.

    The response-removal arm keeps the four GeoDistill coordinates inside the
    geometric vector and zeroes the remaining eleven entries.
    """
    z = z.clone()
    for lo, hi in ARMS[arm]:
        z[:, lo:hi] = 0
    if arm == "without_response":
        if b_geo is None:
            raise ValueError("without_response needs the GeoDistill box")
        z[:, 20:24] = b_geo
    return z
