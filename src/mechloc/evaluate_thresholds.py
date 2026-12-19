"""Run the 19-threshold EGRLoc scan on prepared photograph-space features."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mechloc.cache_io import DESCRIPTOR_VERSION, read_samples  # noqa: E402
from mechloc.descriptor import ARMS, DESCRIPTOR_VERSIONS, LEGACY_DESCRIPTOR, N_FEATURES, apply_arm  # noqa: E402
from mechloc.prepare_evidence import evidence_at, load_maps, quantize_geo  # noqa: E402
from mechloc.metrics import SIZE, threshold_ious, valid_references  # noqa: E402
from mechloc.refiner import EviRefine, FINDINGS  # noqa: E402


@torch.no_grad()
def evaluate_photo(photo, response, b_geo, finding, refs, model, mu, sd, *, version=DESCRIPTOR_VERSION):
    """Use one fixed response/GeoDistill pass; rerun decoding and refinement per threshold."""
    b_geo = quantize_geo(b_geo, photo)[None]
    fi = torch.tensor([FINDINGS.index(finding)])

    def predict(tau):
        z, _ = evidence_at(photo, response, b_geo[0], tau, version=version)
        z = z[None]
        if model.arms in ARMS:
            z = apply_arm(z, model.arms, b_geo)
        return model(((z - mu) / sd).clamp(-10, 10), fi, b_geo)[0].numpy()

    return threshold_ious(predict, refs)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--samples', type=Path, required=True)
    ap.add_argument('--maps', type=Path, required=True)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    frame = read_samples(args.samples, required=('gt',))
    if 'train' in frame:
        flags = frame['train'].astype(str).str.strip().str.lower()
        if not flags.isin(['true', 'false', '1', '0']).all():
            ap.error('invalid train flag; use true/false or 1/0')
        if flags.isin(['true', '1']).any():
            ap.error('samples CSV contains training records; provide held-out records only')
    photos, responses, b_geo = load_maps(args.maps, frame)
    n = len(frame)
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    # Untagged checkpoints predate integer pixel sampling.
    version = ck.get('descriptor_version', LEGACY_DESCRIPTOR)
    if version not in DESCRIPTOR_VERSIONS or ck.get('grid_size', SIZE) != SIZE:
        ap.error('checkpoint does not match this descriptor version or grid size')
    model = EviRefine(arms=ck.get('arm', 'complete')).eval()
    model.load_state_dict(ck['state'])
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        ap.error('checkpoint contains non-finite model parameters')
    mu, sd = ck['mu'], ck['sd']
    if (mu.shape != (N_FEATURES,) or sd.shape != mu.shape or not torch.isfinite(mu).all()
            or not torch.isfinite(sd).all() or not (sd > 0).all()):
        ap.error('invalid checkpoint descriptor statistics')
    results = []
    for i, row in frame.iterrows():
        raw = row['gt']
        gts = json.loads(raw) if isinstance(raw, str) and raw.strip() else None
        refs = valid_references(np.asarray([] if gts is None else gts, dtype=float) / SIZE)
        if len(refs):
            scores = evaluate_photo(photos[i], responses[i], b_geo[i], row['finding'], refs, model, mu, sd, version=version)
            scores['curve'] = json.dumps(scores['curve'])
            results.append({k: row[k] for k in ('ds', 'finding', 'patient', 'key') if k in row} | scores)
    if not results:
        ap.error('no records with valid positive reference boxes')
    print(f'scored {len(results)} records; excluded {n - len(results)} without valid positive references')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.out, index=False)


if __name__ == '__main__':
    main()
