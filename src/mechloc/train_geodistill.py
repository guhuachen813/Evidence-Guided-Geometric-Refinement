"""Fit GeoDistill heads from one finding's cached, frozen DenseNet features."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mechloc.geodistill import GeoHead, box_loss, distillation_loss, to_corners, transport_box  # noqa: E402
from mechloc.metrics import SIZE  # noqa: E402


def _features(values, name):
    values = torch.as_tensor(values, dtype=torch.float32)
    if values.ndim != 4 or not all(values.shape) or not torch.isfinite(values).all():
        raise ValueError(f'{name} must contain nonempty finite (N,C,H,W) features')
    return values


def _boxes(boxes, n):
    if (boxes.shape != (n, 4) or not torch.isfinite(boxes).all()
            or not ((0 <= boxes) & (boxes <= 1)).all()
            or not (boxes[:, 2:] > boxes[:, :2]).all()):
        raise ValueError('expected N finite, positive-area corner boxes in [0, 1]')
    return boxes


def _split(groups, dev, n, seed):
    if groups.shape != (n,) or groups.dtype.kind != 'U' or not np.char.strip(groups).astype(bool).all():
        raise ValueError('group must contain N nonempty Unicode grouping IDs')
    ids = np.unique(groups)
    if len(ids) < 2:
        raise ValueError('at least two distinct groups are needed')
    if dev is None:
        np.random.default_rng(seed).shuffle(ids)
        dev = np.isin(groups, ids[:max(1, len(ids) // 5)])
    elif dev.shape != (n,) or dev.dtype.kind != 'b':
        raise ValueError('dev must contain N boolean split flags')
    if not dev.any() or dev.all() or np.intersect1d(groups[dev], groups[~dev]).size:
        raise ValueError('need nonempty train/dev sets with disjoint groups')
    return torch.from_numpy(~dev), torch.from_numpy(dev)


@torch.no_grad()
def student_targets(teacher, clean, homographies):
    """Transport clean teacher predictions through accepted 224-grid registrations."""
    H = np.asarray(homographies, dtype=np.float64)
    if H.shape != (len(clean), 3, 3) or not np.isfinite(H).all() or (np.linalg.matrix_rank(H) != 3).any():
        raise ValueError('H must contain N finite, nonsingular 3×3 homographies')
    pred = _boxes(to_corners(teacher(clean)).cpu(), len(clean))
    targets = []
    for i, (box, h) in enumerate(zip(pred, H)):
        x0, y0, x1, y1 = box.tolist()
        corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) * SIZE
        den = corners @ h[2, :2] + h[2, 2]
        if not ((den > 0).all() or (den < 0).all()):
            raise ValueError(f'H[{i}] projects the box across the projective horizon')
        targets.append(transport_box(box, h))
    return _boxes(torch.stack(targets), len(clean))


def fit_head(head, feat, target, train, dev, lr, max_epochs):
    """Full-batch Adam; select the best upright-box dev loss."""
    optimizer = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=1e-5)
    train_x, train_y = feat[train], target[train]
    dev_x, dev_y = feat[dev], target[dev]
    best, best_state, best_epoch, bad = float('inf'), None, 0, 0
    for epoch in range(1, max_epochs + 1):
        head.train()
        loss = distillation_loss(head, train_x, train_y)
        if not torch.isfinite(loss):
            raise RuntimeError(f'non-finite training loss at epoch {epoch}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if any(not torch.isfinite(p.grad).all() for p in head.parameters()):
            raise RuntimeError(f'non-finite training gradient at epoch {epoch}')
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in head.parameters()):
            raise RuntimeError(f'non-finite model parameters at epoch {epoch}')
        if epoch % 5:
            continue
        head.eval()
        with torch.no_grad():
            dev_loss = float(box_loss(to_corners(head(dev_x)), dev_y))
        if not np.isfinite(dev_loss):
            raise RuntimeError(f'non-finite validation loss at epoch {epoch}')
        if dev_loss < best - 1e-5:
            best, best_epoch, bad = dev_loss, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad == 8:
                break
    if best_state is None:
        raise ValueError('training requires at least one validation check (five epochs)')
    return best_state, best_epoch, best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    for stage in ('teacher', 'student'):
        cmd = stages.add_parser(stage)
        cmd.add_argument('--data', type=Path, required=True)
        cmd.add_argument('--out', type=Path, required=True)
        cmd.add_argument('--device', default='cpu')
        cmd.add_argument('--seed', type=int, default=42)
        cmd.add_argument('--max-epochs', type=int, default=400)
        if stage == 'student':
            cmd.add_argument('--teacher', type=Path, required=True)
    args = parser.parse_args()
    if args.max_epochs < 5:
        parser.error('--max-epochs must be at least 5')
    torch.manual_seed(args.seed)
    with np.load(args.data, allow_pickle=False) as data:
        clean = _features(data['f_clean'], 'f_clean')
        groups = data['group']
        train, dev = _split(groups, data['dev'] if 'dev' in data else None, len(clean), args.seed)
        head = GeoHead(in_channels=clean.shape[1]).to(args.device)
        if args.stage == 'teacher':
            feat = clean
            target = _boxes(torch.as_tensor(data['boxes'], dtype=torch.float32), len(clean))
            lr = 3e-3
        else:
            feat = _features(data['f_photo'], 'f_photo')
            if feat.shape != clean.shape:
                raise ValueError('f_photo and f_clean must have matching shapes')
            head.load_state_dict(torch.load(args.teacher, map_location='cpu', weights_only=True))
            if any(not torch.isfinite(p).all() for p in head.parameters()):
                raise ValueError('teacher checkpoint contains non-finite parameters')
            head.eval()
            target = student_targets(head, clean.to(args.device), data['H'])
            lr = 1e-3
    state, epoch, loss = fit_head(head, feat.to(args.device), target.to(args.device),
                                  train.to(args.device), dev.to(args.device), lr, args.max_epochs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.out)
    print(f'{args.stage}: {int(train.sum())} train / {int(dev.sum())} dev; best epoch {epoch}, loss={loss:.6f}')


if __name__ == '__main__':
    main()
