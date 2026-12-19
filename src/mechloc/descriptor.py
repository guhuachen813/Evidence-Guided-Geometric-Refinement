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
LEGACY_DESCRIPTOR = "legacy-float-v1"
INTEGER_DESCRIPTOR = "integer-half-open-v2"
DESCRIPTOR_VERSIONS = (LEGACY_DESCRIPTOR, INTEGER_DESCRIPTOR)
DEFAULT_DESCRIPTOR = INTEGER_DESCRIPTOR

# Evidence groups in descriptor order.
SL = {
    "J_G": (0, 16),
    "geo": (16, 31),
    "region": (31, 55),
    "J_U": (55, 71),
    "M_U": (71, 87),
}


def _integer_box(box, size):
    pixels = box.double() * size
    rounded = pixels.round()
    if not torch.isfinite(pixels).all() or (pixels - rounded).abs().max() > size * 6e-8:
        raise ValueError("integer descriptor requires boxes quantized on the image grid")
    if ((rounded < 0) | (rounded > size)).any() or not (rounded[2:] > rounded[:2]).all():
        raise ValueError("invalid half-open pixel box")
    return rounded.long()


def _union_box(b_resp, b_geo):
    return torch.cat([torch.minimum(b_resp[:2], b_geo[:2]), torch.maximum(b_resp[2:], b_geo[2:])])


def _region_masks(r, g):
    return [r, g, r & g, r & ~g, g & ~r, r | g]


def regions(b_resp: torch.Tensor, b_geo: torch.Tensor, size: int, *, version=DEFAULT_DESCRIPTOR):
    """Boolean masks for the six evidence regions on the `size` grid."""
    if version == INTEGER_DESCRIPTOR:
        return _pixel_regions(_integer_box(b_resp, size), _integer_box(b_geo, size), size)
    if version != LEGACY_DESCRIPTOR:
        raise ValueError(f"unknown descriptor version: {version}")

    # Match the frozen extractor's mixed-precision normalized comparisons.
    xy = torch.arange(size, device=b_geo.device, dtype=torch.float64) / size

    def mask(box):
        x = (xy >= box[0].double()) & (xy < box[2].double())
        y = (xy >= box[1].double()) & (xy < box[3].double())
        return y[:, None] & x[None, :]

    return _region_masks(mask(b_resp), mask(b_geo))


def _pixel_regions(b_resp, b_geo, size):
    xy = torch.arange(size, device=b_geo.device)

    def mask(box):
        x = (xy >= box[0]) & (xy < box[2])
        y = (xy >= box[1]) & (xy < box[3])
        return y[:, None] & x[None, :]

    return _region_masks(mask(b_resp), mask(b_geo))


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
    return M.new_tensor(out)


def geometry_vector(b_resp: torch.Tensor, b_geo: torch.Tensor) -> torch.Tensor:
    """Corners of both boxes, center offset, log size ratio, IoU, areas."""
    def wh(b):
        return b[2:] - b[:2]

    def area(b):
        w, h = wh(b)
        return float(w * h)

    inter = torch.clamp(torch.minimum(b_resp[2:], b_geo[2:]) - torch.maximum(b_resp[:2], b_geo[:2]), min=0).prod()
    union = area(b_resp) + area(b_geo) - float(inter)
    iou = float(inter) / (union + 1e-8)
    sr = wh(b_resp) / wh(b_geo).clamp(min=EPS)
    return torch.cat([
        b_resp, b_geo,
        (b_resp[:2] + b_resp[2:]) / 2 - (b_geo[:2] + b_geo[2:]) / 2,
        torch.log(sr),
        b_geo.new_tensor([iou, area(b_resp), area(b_geo)]),
    ])


def _pool_pixels(image, bounds, grid=4):
    x0, y0, x1, y1 = bounds
    crop = image[y0:y1, x0:x1][None, None]
    return F.adaptive_avg_pool2d(crop, grid).flatten()


def _crop_pool(image: torch.Tensor, box: torch.Tensor, grid: int = 4, *, version=DEFAULT_DESCRIPTOR) -> torch.Tensor:
    """4x4 average pooling inside a normalized box of an H x W image."""
    H, W = image.shape
    if version == INTEGER_DESCRIPTOR:
        if H != W:
            raise ValueError("integer descriptor needs a square image grid")
        return _pool_pixels(image, _integer_box(box, H).tolist(), grid)
    if version != LEGACY_DESCRIPTOR:
        raise ValueError(f"unknown descriptor version: {version}")
    scaled = box * box.new_tensor([W, H, W, H])
    x0, y0 = scaled[:2].floor().long().tolist()
    x1, y1 = scaled[2:].ceil().long().tolist()
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, max(x1, x0 + 1)), min(H, max(y1, y0 + 1))
    return _pool_pixels(image, (x0, y0, x1, y1), grid)


def build_descriptor(photo: torch.Tensor, response: torch.Tensor,
                     b_resp: torch.Tensor, b_geo: torch.Tensor, *, version=DEFAULT_DESCRIPTOR) -> torch.Tensor:
    """Assemble the 87-value descriptor.

    photo:    (H, W) grayscale photograph in [0, 1]
    response: (H, W) normalized RespAlign map
    b_resp, b_geo: normalized (x0, y0, x1, y1), grid-quantized for v2
    """
    if photo.ndim != 2 or photo.shape != response.shape or photo.shape[0] != photo.shape[1]:
        raise ValueError("photo and response must share a square grid")
    size = photo.shape[0]
    if version == INTEGER_DESCRIPTOR:
        # Convert each endpoint once; masks and pooling share these bounds.
        resp_px, geo_px = _integer_box(b_resp, size), _integer_box(b_geo, size)
        masks = _pixel_regions(resp_px, geo_px, size)
        union_px = _union_box(resp_px, geo_px).tolist()
        J_G = _pool_pixels(photo, geo_px.tolist())
        J_U = _pool_pixels(photo, union_px)
        M_U = _pool_pixels(response, union_px)
    else:
        masks = regions(b_resp, b_geo, size, version=version)
        u = _union_box(b_resp, b_geo)
        J_G = _crop_pool(photo, b_geo, version=version)
        J_U = _crop_pool(photo, u, version=version)
        M_U = _crop_pool(response, u, version=version)
    return torch.cat([
        J_G, geometry_vector(b_resp, b_geo), region_stats(response, masks), J_U, M_U,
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
