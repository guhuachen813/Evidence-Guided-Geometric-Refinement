"""Fit EviRefine on a prepared evidence table.

Expected inputs
---------------
``--samples``  CSV with columns: ds, finding, patient, key, gt, train
               ``gt`` is a JSON list of reference boxes, ``train`` is a boolean.
``--features`` NPZ with arrays ``z`` (N x 87 evidence values), ``b_geo``
               (N x 4 GeoDistill boxes) and ``b_resp`` (N x 4 RespAlign boxes).

The training protocol follows Section 4.2: full-batch Adam with learning rate
0.01 and weight decay 0.001, up to 300 epochs, an early-stopping check every
five epochs with patience 8, a three-fold median epoch count, and five seeds.
Statistics are fitted on the training partition only.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mechloc.cache_io import DESCRIPTOR_VERSION, read_keyed_arrays, read_samples, require_grid_boxes  # noqa: E402
from mechloc.geodistill import giou  # noqa: E402
from mechloc.descriptor import ARMS, DESCRIPTOR_VERSIONS, N_FEATURES, apply_arm  # noqa: E402
from mechloc.metrics import SIZE, best_iou, valid_references  # noqa: E402
from mechloc.refiner import FINDINGS, EviRefine  # noqa: E402


def load(samples: Path, features: Path, *, version=DESCRIPTOR_VERSION):
    meta = read_samples(samples, required=("patient", "gt", "train"))
    arr = read_keyed_arrays(features, meta, ("z", "b_geo", "b_resp"), evidence=True, version=version)
    for name, width in (("z", N_FEATURES), ("b_geo", 4), ("b_resp", 4)):
        if arr[name].shape != (len(meta), width):
            raise ValueError(f"{name} must have shape ({len(meta)}, {width}); got {arr[name].shape}")
        if not (np.issubdtype(arr[name].dtype, np.floating) or np.issubdtype(arr[name].dtype, np.integer)):
            raise ValueError(f"{name} must contain real numbers")
        if name != "z" and not (((0 <= arr[name]) & (arr[name] <= 1)).all()
                                and (arr[name][:, 2:] > arr[name][:, :2]).all()):
            if not np.isfinite(arr[name]).all():
                raise ValueError(f"non-finite values in {name}")
            raise ValueError(f"{name} must contain positive-area corner boxes in [0, 1]")
        if name != "z":
            require_grid_boxes(arr[name], name)
        with np.errstate(over="ignore", invalid="ignore"):
            arr[name] = arr[name].astype(np.float32, copy=False)
        if not np.isfinite(arr[name]).all():
            raise ValueError(f"non-finite values in {name} at training precision")
        if name != "z" and not (arr[name][:, 2:] > arr[name][:, :2]).all():
            raise ValueError(f"{name} collapses to zero area at training precision")
    train = meta["train"].astype(str).str.strip().str.lower().map({"true": True, "false": False, "1": True, "0": False})
    if train.isna().any() or meta[["ds", "patient", "key", "finding"]].isna().any().any():
        raise ValueError("invalid split flag or missing grouping fields")
    meta["train"] = train.astype(bool)
    if (meta.groupby(["ds", "patient"])["train"].nunique() > 1).any():
        raise ValueError("a grouping key cannot span training and holdout")
    gts = []
    for raw in meta["gt"]:
        boxes = json.loads(raw) if isinstance(raw, str) and raw.strip() else None
        gts.append(valid_references(np.asarray([] if boxes is None else boxes, dtype=float) / SIZE) * SIZE)
    keep = np.array([len(boxes) > 0 for boxes in gts], dtype=bool)
    if not keep.all():
        warnings.warn(f"excluding {(~keep).sum()} records without valid positive references", stacklevel=2)
        arr = {name: values[keep] for name, values in arr.items()}
        meta = meta.loc[keep].reset_index(drop=True)
        gts = [boxes for boxes in gts if len(boxes)]
    if not len(meta):
        raise ValueError("no records with valid positive references")
    finding = torch.tensor([FINDINGS.index(f) for f in meta.finding])
    return meta, arr, gts, finding


def target_tensor(gts, size: int) -> torch.Tensor:
    """Pad each record's reference boxes to (N, max_targets, 4); zero = invalid."""
    n = len(gts)
    if not n or any(not len(boxes) for boxes in gts):
        raise ValueError("each record must have at least one valid positive reference")
    m = max(map(len, gts))
    out = torch.zeros(n, m, 4)
    for i, g in enumerate(gts):
        if len(g):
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
            scores.append(best_iou(box, valid))
        weights = cell_weights(meta.iloc[index].reset_index(drop=True))
        return float(np.dot(scores, weights.numpy()))

    for ep in range(1, epochs + 1):
        model.train()
        pred = model(x[tr], finding[tr], b_geo[tr])
        loss = (w * target_loss(pred, gt[tr], alpha_loss)).sum()
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite training loss at epoch {ep}")
        opt.zero_grad()
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError(f"non-finite training gradient at epoch {ep}")
        opt.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise RuntimeError(f"non-finite model parameters at epoch {ep}")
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
    valid = (torch.isfinite(targets).all(-1) & ((0 <= targets) & (targets <= 1)).all(-1)
             & (targets[:, :, 2:] > targets[:, :, :2]).all(-1))
    if not valid.any(1).all():
        raise ValueError("each training record must have at least one valid positive reference")
    targets = torch.where(valid[..., None], targets, 0.0)
    p = pred[:, None, :]
    g = giou(p, targets)
    loss = 1 - g + alpha * (p - targets).abs().mean(-1)
    return loss.masked_fill(~valid, float("inf")).min(1).values


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", required=True, type=Path)
    ap.add_argument("--features", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seeds", default="42,7,13,17,29")
    ap.add_argument("--arm", choices=(*ARMS, "constant_residual"), default="complete")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--max-epochs", type=int, default=300)
    ap.add_argument("--descriptor-version", choices=DESCRIPTOR_VERSIONS, default=DESCRIPTOR_VERSION)
    args = ap.parse_args()

    if args.folds < 2 or args.max_epochs < 5:
        ap.error("need at least two folds and five epochs for validation")
    meta, arr, gts, finding = load(args.samples, args.features, version=args.descriptor_version)
    gt = target_tensor(gts, SIZE)
    dev = np.flatnonzero(meta.train.to_numpy())
    z = torch.tensor(arr["z"], dtype=torch.float32)
    b_geo = torch.tensor(arr["b_geo"], dtype=torch.float32)

    if args.arm in ARMS:
        z = apply_arm(z, args.arm, b_geo)
    else:
        z = torch.zeros_like(z)

    def standardize(index):
        mu = z[index].mean(0)
        sd = z[index].std(0, unbiased=False).clamp(min=1e-3)
        x = (z - mu) / sd
        if not all(torch.isfinite(t).all() for t in (x, mu, sd)):
            raise RuntimeError("non-finite standardized descriptors or training statistics")
        return x.clamp(-10, 10), mu, sd

    fold = np.full(len(meta), -1)
    for _, part in meta.iloc[dev].groupby("ds"):
        groups = np.sort(part.patient.unique())
        np.random.default_rng(45).shuffle(groups)
        fold_map = {key: i % args.folds for i, key in enumerate(groups)}
        fold[part.index] = part.patient.map(fold_map).to_numpy()
    if len(np.unique(fold[dev])) != args.folds:
        raise ValueError("each validation fold must contain at least one training group")

    args.out.mkdir(parents=True, exist_ok=True)
    for seed in [int(s) for s in args.seeds.split(",")]:
        epochs = []
        for f in range(args.folds):
            tr = dev[fold[dev] != f]
            va = dev[fold[dev] == f]
            torch.manual_seed(seed)
            x, _, _ = standardize(tr)
            model = EviRefine(arms=args.arm)
            epochs.append(fit(model, x, finding, b_geo, gt, meta, tr, va, args.max_epochs))
        locked = int(np.median(epochs))
        if locked < 1:
            raise ValueError("epoch selection needs at least one validation check")
        torch.manual_seed(seed)
        x, mu, sd = standardize(dev)
        model = EviRefine(arms=args.arm)
        fit(model, x, finding, b_geo, gt, meta, dev, None, locked)
        stem = "refiner" if args.arm == "complete" else f"refiner_{args.arm}"
        torch.save({"state": model.state_dict(), "mu": mu, "sd": sd, "arm": args.arm,
                    "descriptor_version": args.descriptor_version, "grid_size": SIZE},
                   args.out / f"{stem}_{seed}.pt")
        print(f"seed {seed}: folds {epochs}, locked {locked}")


if __name__ == "__main__":
    main()
