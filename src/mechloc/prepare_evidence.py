"""Prepare keyed EviRefine training descriptors from photograph-space maps."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mechloc.cache_io import DESCRIPTOR_VERSION, read_keyed_arrays, read_samples, sample_ids  # noqa: E402
from mechloc.descriptor import DESCRIPTOR_VERSIONS, build_descriptor  # noqa: E402
from mechloc.metrics import SIZE, quant  # noqa: E402
from mechloc.respalign import TAU, decode_box  # noqa: E402


def load_maps(path, frame):
    fields = ("photo", "response", "b_geo")
    arrays = read_keyed_arrays(path, frame, fields)
    n = len(frame)
    for name, shape in zip(fields, ((n, SIZE, SIZE), (n, SIZE, SIZE), (n, 4))):
        values = arrays[name]
        if (values.shape != shape or values.dtype.kind not in "fiu"
                or not np.isfinite(values).all() or not ((0 <= values) & (values <= 1)).all()):
            raise ValueError(f"{name} must be a finite real array of shape {shape} in [0,1]")
    photos, responses, geo = (torch.as_tensor(arrays[k], dtype=torch.float32) for k in fields)
    if not (geo[:, 2:] > geo[:, :2]).all():
        raise ValueError("b_geo must contain positive-area corner boxes at evaluation precision")
    return photos, responses, geo


def quantize_geo(box, photo):
    return photo.new_tensor(quant(box, size=photo.shape[-1]))


def evidence_at(photo, response, b_geo, tau=TAU, *, version=DESCRIPTOR_VERSION):
    """Construct evidence given an already-quantized geometric box."""
    b_resp = decode_box(response, tau)
    return build_descriptor(photo, response, b_resp, b_geo, version=version), b_resp


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--maps", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--descriptor-version", choices=DESCRIPTOR_VERSIONS, default=DESCRIPTOR_VERSION)
    args = ap.parse_args()
    frame = read_samples(args.samples)
    photo, response, geo = load_maps(args.maps, frame)
    geo = quantize_geo(geo, photo)
    descriptors, boxes = zip(*(evidence_at(p, r, b, version=args.descriptor_version) for p, r, b in zip(photo, response, geo)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, sample_ids=sample_ids(frame), grid_size=SIZE,
                        descriptor_version=args.descriptor_version, z=torch.stack(descriptors).numpy(),
                        b_resp=torch.stack(boxes).numpy(), b_geo=geo.numpy())


if __name__ == "__main__":
    main()
