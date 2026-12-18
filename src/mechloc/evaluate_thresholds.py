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
from mechloc.descriptor import ARMS, N_FEATURES, apply_arm, build_descriptor  # noqa: E402
from mechloc.metrics import SIZE, quant, threshold_ious, valid_references  # noqa: E402
from mechloc.refiner import EviRefine, FINDINGS  # noqa: E402
from mechloc.respalign import decode_box  # noqa: E402


@torch.no_grad()
def evaluate_photo(photo, response, b_geo, finding, refs, model, mu, sd):
    """Use one fixed response/GeoDistill pass; rerun decoding and refinement per threshold."""
    b_geo = torch.as_tensor(quant(b_geo), dtype=photo.dtype)[None]
    fi = torch.tensor([FINDINGS.index(finding)])

    def predict(tau):
        b_resp = decode_box(response, tau)
        z = build_descriptor(photo, response, b_resp, b_geo[0])[None]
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
    frame = pd.read_csv(args.samples)
    if not {'gt', 'finding'} <= set(frame.columns):
        ap.error('samples CSV requires gt and finding columns')
    if 'train' in frame:
        flags = frame['train'].astype(str).str.strip().str.lower()
        if not flags.isin(['true', 'false', '1', '0']).all():
            ap.error('invalid train flag; use true/false or 1/0')
        if flags.isin(['true', '1']).any():
            ap.error('samples CSV contains training records; provide held-out records only')
    with np.load(args.maps, allow_pickle=False) as f:
        photos, responses, b_geo = (torch.as_tensor(f[k], dtype=torch.float32) for k in ('photo', 'response', 'b_geo'))
    n = len(frame)
    if photos.shape != (n, SIZE, SIZE) or responses.shape != photos.shape or b_geo.shape != (n, 4):
        ap.error('expected aligned photo/response (N,224,224) and b_geo (N,4) arrays')
    if not all(torch.isfinite(a).all() and ((0 <= a) & (a <= 1)).all() for a in (photos, responses, b_geo)):
        ap.error('photo, response and b_geo must be finite and in [0,1]')
    if not (b_geo[:, 2:] > b_geo[:, :2]).all():
        ap.error('b_geo must contain positive-area corner boxes')
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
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
        gts = json.loads(raw) if isinstance(raw, str) else None
        refs = valid_references(np.asarray([] if gts is None else gts, dtype=float) / SIZE)
        if len(refs):
            scores = evaluate_photo(photos[i], responses[i], b_geo[i], row['finding'], refs, model, mu, sd)
            scores['curve'] = json.dumps(scores['curve'])
            results.append({k: row[k] for k in ('ds', 'finding', 'patient', 'key') if k in row} | scores)
    if not results:
        ap.error('no records with valid positive reference boxes')
    print(f'scored {len(results)} records; excluded {n - len(results)} without valid positive references')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.out, index=False)


if __name__ == '__main__':
    main()
