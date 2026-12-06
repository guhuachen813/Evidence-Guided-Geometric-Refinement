"""Fit EviRefine on a prepared evidence table.

Expected inputs
---------------
``--samples``  CSV with columns: ds, finding, patient, key, gt, train
               ``gt`` is a JSON list of reference boxes, ``train`` is a boolean.
``--features`` NPZ with arrays ``z`` (N x 87 evidence values), ``b_geo``
               (N x 4 GeoDistill boxes) and ``b_resp`` (N x 4 RespAlign boxes).

The training protocol follows Section 4.2: full-batch Adam with learning rate
0.01 and weight decay 0.001, up to 300 epochs, an early-stopping check every
five epochs with patience 8, a three-fold median epoch count, and three seeds.
Statistics are fitted on the training partition only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mechloc.descriptor import N_FEATURES  # noqa: E402
from mechloc.metrics import best_iou  # noqa: E402
from mechloc.refiner import FINDINGS, EviRefine  # noqa: E402


def load(samples: Path, features: Path):
    meta = pd.read_csv(samples)
    with np.load(features) as npz:
        arr = {name: npz[name] for name in ("z", "b_geo", "b_resp")}
    for name, width in (("z", N_FEATURES), ("b_geo", 4), ("b_resp", 4)):
        if arr[name].shape != (len(meta), width):
            raise ValueError(f"{name} must have shape ({len(meta)}, {width}); got {arr[name].shape}")
    gts = [json.loads(s) if isinstance(s, str) else s for s in meta["gt"]]
    finding = torch.tensor([FINDINGS.index(f) for f in meta.finding])
    return meta, arr, gts, finding


def target_tensor(gts, size: int) -> torch.Tensor:
    """Pad each record's reference boxes to (N, max_targets, 4); zero = invalid."""
    n = len(gts)
    m = max((len(g) for g in gts), default=1) or 1
    out = torch.zeros(n, m, 4)
    for i, g in enumerate(gts):
        if g:
            out[i, : len(g)] = torch.tensor(np.asarray(g, dtype=np.float32) / size)
    return out


def cell_weights(meta: pd.DataFrame) -> torch.Tensor:
    """omega_i = (K * P_k * n_kp)^-1 over source-by-finding cells."""
    df = meta.assign(cell=meta.ds.astype(str) + ":" + meta.finding)
    k = df.cell.nunique()
    w = np.zeros(len(df))
    for cell, part in df.groupby("cell"):
        p = part.groupby("patient").size()
        for idx, g in zip(part.index, part.patient):
            w[idx] = 1.0 / (k * len(p) * p[g])
    return torch.tensor(w, dtype=torch.float32)


def fit(model, x, finding, b_geo, gt, meta, tr, va, epochs, alpha_loss=0.25):
    w = cell_weights(meta.iloc[tr].reset_index(drop=True))
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=0.001)
    best, best_ep, bad, saved = -1.0, 0, 0, None

    def score(index):
        with torch.no_grad():
            pred = model(x[index], finding[index], b_geo[index])
        scores = []
        for box, refs in zip(pred.numpy(), gt[index].numpy()):
            valid = refs[(refs[:, 2:] > refs[:, :2]).all(axis=1)]
            scores.append(best_iou(box, valid) if len(valid) else 0.0)
        weights = cell_weights(meta.iloc[index].reset_index(drop=True))
        return float(np.dot(scores, weights.numpy()))

    for ep in range(1, epochs + 1):
        model.train()
        pred = model(x[tr], finding[tr], b_geo[tr])
        loss = (w * target_loss(pred, gt[tr], alpha_loss)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if va is not None and ep % 5 == 0:
            v = score(va)
            if v > best + 1e-5:
                best, best_ep, bad = v, ep, 0
                saved = {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
                if bad >= 8:
                    break
    if saved is not None:
        model.load_state_dict(saved)
    return best_ep


def target_loss(pred: torch.Tensor, targets: torch.Tensor, alpha: float = 0.25) -> torch.Tensor:
    """min over reference boxes of 1 - GIoU + alpha * L1; zero-area targets ignored."""
    p = pred[:, None, :]
    inter = (torch.minimum(p[:, :, 2:], targets[:, :, 2:])
             - torch.maximum(p[:, :, :2], targets[:, :, :2])).clamp(min=0).prod(-1)
    ap = (p[:, :, 2:] - p[:, :, :2]).clamp(min=0).prod(-1)
    at = (targets[:, :, 2:] - targets[:, :, :2]).clamp(min=0).prod(-1)
    union = (ap + at - inter).clamp(min=1e-8)
    hull = (torch.maximum(p[:, :, 2:], targets[:, :, 2:])
            - torch.minimum(p[:, :, :2], targets[:, :, :2])).clamp(min=1e-8).prod(-1)
    g = inter / union - (hull - union) / hull
    loss = 1 - g + alpha * (p - targets).abs().mean(-1)
    return loss.masked_fill(at <= 0, 1e4).min(1).values


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", required=True, type=Path)
    ap.add_argument("--features", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seeds", default="42,7,13")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--max-epochs", type=int, default=300)
    args = ap.parse_args()

    meta, arr, gts, finding = load(args.samples, args.features)
    gt = target_tensor(gts, 224)
    dev = np.flatnonzero(meta.train.to_numpy())
    groups = meta.groupby(["ds", "patient"])["train"].nunique()
    if (groups > 1).any():
        raise ValueError("a source and grouping key cannot span training and holdout")
    z = torch.tensor(arr["z"], dtype=torch.float32)
    b_geo = torch.tensor(arr["b_geo"], dtype=torch.float32)

    def standardize(index):
        mu = z[index].mean(0)
        sd = z[index].std(0, unbiased=False).clamp(min=1e-3)
        return ((z - mu) / sd).clamp(-10, 10), mu, sd

    fold = np.full(len(meta), -1)
    for _, part in meta.iloc[dev].groupby("ds"):
        groups = np.sort(part.patient.unique())
        np.random.default_rng(45).shuffle(groups)
        fold_map = {key: i % args.folds for i, key in enumerate(groups)}
        fold[part.index] = part.patient.map(fold_map).to_numpy()
    if len(np.unique(fold[dev])) != args.folds or args.folds < 2:
        raise ValueError("each validation fold must contain at least one training group")

    args.out.mkdir(parents=True, exist_ok=True)
    for seed in [int(s) for s in args.seeds.split(",")]:
        epochs = []
        for f in range(args.folds):
            tr = dev[fold[dev] != f]
            va = dev[fold[dev] == f]
            torch.manual_seed(seed)
            x, _, _ = standardize(tr)
            model = EviRefine()
            epochs.append(fit(model, x, finding, b_geo, gt, meta, tr, va, args.max_epochs))
        locked = int(np.median(epochs))
        if locked < 1:
            raise ValueError("epoch selection needs at least one validation check")
        torch.manual_seed(seed)
        x, mu, sd = standardize(dev)
        model = EviRefine()
        fit(model, x, finding, b_geo, gt, meta, dev, None, locked)
        torch.save({"state": model.state_dict(), "mu": mu, "sd": sd}, args.out / f"refiner_{seed}.pt")
        print(f"seed {seed}: folds {epochs}, locked {locked}")


if __name__ == "__main__":
    main()
