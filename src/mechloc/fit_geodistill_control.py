"""Fit the matched-reference-budget GeoDistill control for a single finding."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mechloc.cache_io import read_keyed_arrays, read_samples  # noqa: E402
from mechloc.geodistill import GeoHead, to_corners  # noqa: E402
from mechloc.metrics import SIZE, valid_references  # noqa: E402
from mechloc.train_refiner import cell_weights, target_loss, target_tensor  # noqa: E402


def fit_control(frame, features, initial, finding, *, seed=42, max_epochs=300):
    """Select epochs within the source training partition, then refit once."""
    flags = frame.train.astype(str).str.strip().str.lower().map({'true': True, 'false': False, '1': True, '0': False})
    if flags.isna().any() or (flags.groupby([frame.ds, frame.patient]).nunique() > 1).any():
        raise ValueError('invalid split flag or a group spans training and holdout')
    source = frame.loc[flags]
    if source.empty or max_epochs < 5 or max_epochs > 300:
        raise ValueError('nonempty training partition and 5–300 epochs required')
    folds = np.full(len(frame), -1)
    # Build folds from all source groups, before selecting the finding, as in Table 3.
    for _, part in source.groupby('ds'):
        groups = np.sort(part.patient.unique())
        np.random.default_rng(45).shuffle(groups)
        lookup = {g: i % 3 for i, g in enumerate(groups)}
        folds[part.index] = part.patient.map(lookup).to_numpy()
    mask = flags.to_numpy() & frame.finding.eq(finding).to_numpy()
    meta = frame.loc[mask].reset_index(drop=True)
    folds = folds[mask]
    if set(folds) != {0, 1, 2}:
        raise ValueError('the finding must have training records in all three validation folds')
    if np.asarray(features).dtype.kind not in 'fiu':
        raise ValueError('f_photo must contain real numbers')
    feature = torch.as_tensor(features[mask], dtype=torch.float32)
    if feature.ndim != 4 or min(feature.shape) < 1 or not torch.isfinite(feature).all():
        raise ValueError('f_photo must supply finite NCHW final frozen DenseNet features')
    refs = [valid_references(np.asarray(json.loads(v), dtype=float) / SIZE) * SIZE for v in meta['gt']]
    target = target_tensor(refs, SIZE)
    if 'd1.weight' in initial:
        initial = {k.replace('d1.', 'conv.').replace('d2.', 'fc.'): v for k, v in initial.items()}

    def run(tr, va, epochs):
        torch.manual_seed(seed)
        model = GeoHead(in_channels=feature.shape[1])
        model.load_state_dict(initial)
        opt = torch.optim.Adam(model.parameters(), lr=.01, weight_decay=.001)
        weight = cell_weights(meta.iloc[tr].reset_index(drop=True))
        best, best_epoch, stale = -1., 0, 0
        for ep in range(1, epochs+1):
            boxes = to_corners(model(feature[tr]))
            loss = (weight * target_loss(boxes, target[tr])).sum()
            if not torch.isfinite(loss):
                raise RuntimeError(f'non-finite direct fine-tuning loss at epoch {ep}')
            opt.zero_grad()
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise RuntimeError(f'non-finite direct fine-tuning gradients at epoch {ep}')
            opt.step()
            if any(not torch.isfinite(p).all() for p in model.parameters()):
                raise RuntimeError(f'non-finite direct fine-tuning parameters at epoch {ep}')
            if va is not None and ep % 5 == 0:
                with torch.no_grad():
                    raw = to_corners(model(feature[va])).numpy()
                # Historical selection quantizes float32 corners before scoring.
                pixel = raw * SIZE
                lo = np.clip(np.rint(pixel[:, :2]), 0, SIZE-2)
                hi = np.clip(np.rint(pixel[:, 2:]), lo+1, SIZE)
                pred = (np.concatenate((lo, hi), axis=1) / SIZE)[:, None, :]
                ref = target[va].numpy()
                inter = np.maximum(0, np.minimum(pred[..., 2:], ref[..., 2:])
                                      - np.maximum(pred[..., :2], ref[..., :2])).prod(-1)
                union = ((pred[..., 2:] - pred[..., :2]).prod(-1)
                         + (ref[..., 2:] - ref[..., :2]).prod(-1) - inter)
                ious = (inter / (union + 1e-9)).max(1)
                grouped = meta.iloc[va][['ds', 'patient']].assign(iou=ious)
                value = float(grouped.groupby(['ds', 'patient']).iou.mean().groupby('ds').mean().mean())
                if value > best + 1e-5:
                    best, best_epoch, stale = value, ep, 0
                else:
                    stale += 1
                    if stale >= 8:
                        break
        return model, best_epoch

    epochs = [run(np.flatnonzero(folds != f), np.flatnonzero(folds == f), max_epochs)[1] for f in range(3)]
    locked = int(np.median(epochs))
    fitted, _ = run(np.arange(len(meta)), None, locked)
    return fitted, dict(finding=finding, seed=seed, fold_epochs=epochs, final_epoch=locked,
                        training_records=len(meta))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('samples', 'features', 'initial', 'out'):
        ap.add_argument(f'--{name}', required=True, type=Path)
    ap.add_argument('--finding', choices=('cardi','eff','atel','ede'), required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--max-epochs', type=int, default=300)
    args = ap.parse_args()
    frame = read_samples(args.samples, required=('patient','gt','train'))
    feat = read_keyed_arrays(args.features, frame, ('f_photo',))['f_photo']
    initial = torch.load(args.initial, map_location='cpu', weights_only=True)
    model, audit = fit_control(frame, feat, initial, args.finding, seed=args.seed, max_epochs=args.max_epochs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)
    args.out.with_suffix('.json').write_text(json.dumps(audit, indent=2)+'\n')


if __name__ == '__main__':
    main()
