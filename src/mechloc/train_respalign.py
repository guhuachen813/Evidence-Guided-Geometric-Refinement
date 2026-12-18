"""Train RespAlign from a registered, training-only cache of frozen feature pairs."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mechloc.respalign import Adapter, alignment_loss, training_response  # noqa: E402

PRIOR = {
    'cardi': [(0.16, 0.28, 0.84, 0.90)],
    'eff': [(0.03, 0.50, 0.50, 0.98), (0.50, 0.50, 0.97, 0.98)],
}


def anatomical_prior(finding: str, size: int = 224) -> np.ndarray:
    """Digital rectangle-union prior used to fit the P70/R80 adapters."""
    mask = np.zeros((size, size), np.float32)
    for x0, y0, x1, y1 in PRIOR[finding]:
        mask[int(y0 * size):int(y1 * size), int(x0 * size):int(x1 * size)] = 1
    return mask


def _warp(image: np.ndarray, H: np.ndarray, nearest: bool = False) -> np.ndarray:
    h, w = image.shape
    if H.shape != (3, 3) or not np.isfinite(H).all() or np.linalg.matrix_rank(H) != 3:
        raise ValueError('expected a finite nonsingular digital-to-photograph homography')
    return cv2.warpPerspective(image, H.astype(np.float64), (w, h),
                               flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR)


@torch.no_grad()
def prepare_targets(f_clean, classifier, homographies, finding, cls=1, size=224,
                    support_photo=None, teacher_prob=None):
    """CAM and prior warped from digital to photo space, or supplied photo masks.

    For historical CXP, supply the original photo MedSAM support masks. If
    the digital features were cached in float16, supply the teacher probability
    computed before cache quantization for exact probability supervision.
    """
    if len(f_clean) != len(homographies) or not len(f_clean):
        raise ValueError('one registered homography is required for each clean feature map')
    cam = training_response(f_clean, classifier.weight[cls], size).cpu().numpy()
    cam = np.stack([_warp(m, H) for m, H in zip(cam, homographies)])
    if support_photo is None:
        prior = anatomical_prior(finding, size)
        support_photo = np.stack([_warp(prior, H, nearest=True) for H in homographies])
    if teacher_prob is None:
        teacher_prob = classifier(f_clean.mean((2, 3))).softmax(1)[:, cls].cpu().numpy()
    return cam, np.asarray(teacher_prob), np.asarray(support_photo)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pairs', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--finding', choices=PRIOR, required=True)
    ap.add_argument('--cohort', choices=['CXP', 'P70', 'R80'], required=True)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        ap.error('epochs and batch size must be positive')
    with np.load(args.pairs, allow_pickle=False) as f:
        fp, fc, H = (f[k] for k in ('f_photo', 'f_clean', 'H'))
        weight, bias = (f[k] for k in ('classifier_weight', 'classifier_bias'))
        n = len(fp)
        if fp.ndim != 4 or fc.shape != fp.shape or n == 0 or H.shape != (n, 3, 3):
            ap.error('expected nonempty matching (N,C,H,W) features and (N,3,3) homographies')
        if weight.shape != (2, fp.shape[1]) or bias.shape != (2,):
            ap.error('expected a two-class classifier matching the feature channels')
        cam = f['teacher_cam'] if 'teacher_cam' in f else None
        support = f['support_photo'] if 'support_photo' in f else None
        prob = f['teacher_prob'] if 'teacher_prob' in f else None
        if cam is not None and (cam.shape != (n, 224, 224) or not np.isfinite(cam).all() or
                                not ((0 <= cam) & (cam <= 1)).all()):
            ap.error('teacher_cam must contain N finite 224×224 maps in [0,1]')
        if args.cohort == 'CXP' and support is None:
            ap.error('historical CXP uses cached photograph-space MedSAM support masks')
        if args.cohort != 'CXP' and support is not None:
            ap.error('P70/R80 use the registered digital rectangle priors')
        if support is not None and (support.ndim != 3 or len(support) != n or
                                    not np.isfinite(support).all() or not ((0 <= support) & (support <= 1)).all()):
            ap.error('support_photo must contain N finite masks in [0,1]')
        if prob is not None and (prob.shape != (n,) or not np.isfinite(prob).all() or not ((0 <= prob) & (prob <= 1)).all()):
            ap.error('teacher_prob must contain N probabilities in [0,1]')
        if any(not np.isfinite(a).all() for a in (fp, fc, weight, bias)) or (cam is None and not np.isfinite(H).all()):
            ap.error('nonfinite training inputs')
    classifier = nn.Linear(fp.shape[1], 2).to(args.device).requires_grad_(False)
    classifier.load_state_dict(dict(weight=torch.as_tensor(weight), bias=torch.as_tensor(bias)))
    torch.manual_seed(args.seed + 99)
    adapter = Adapter(channels=fp.shape[1]).to(args.device)
    nn.init.normal_(adapter.w1.weight, std=1e-3)
    opt = torch.optim.Adam(adapter.parameters(), lr=1e-3, weight_decay=1e-5)

    def tensor(x):
        return torch.as_tensor(x, device=args.device, dtype=torch.float32)

    # Prepare frozen targets in batches; retain the original pair index order.
    target_batches = []
    for i in range(0, n, args.batch_size):
        sl = slice(i, i + args.batch_size)
        if cam is not None:
            with torch.no_grad():
                p = classifier(tensor(fc[sl]).mean((2, 3))).softmax(1)[:, 1].cpu().numpy() if prob is None else prob[sl]
            prior = anatomical_prior(args.finding)
            m = np.stack([_warp(prior, h, nearest=True) for h in H[sl]]) if support is None else support[sl]
            target_batches.append((cam[sl], p, m))
        else:
            target_batches.append(prepare_targets(tensor(fc[sl]), classifier, H[sl], args.finding,
                                                  support_photo=None if support is None else support[sl],
                                                  teacher_prob=None if prob is None else prob[sl]))
    targets, probs, masks = (np.concatenate(v) for v in zip(*target_batches))
    for epoch in range(args.epochs):
        perm = np.random.default_rng(args.seed * 1000 + epoch).permutation(n)
        avg = 0.0
        for i in range(0, n, args.batch_size):
            j = perm[i:i + args.batch_size]
            loss = alignment_loss(adapter, classifier, *(tensor(x[j]) for x in (fp, fc, targets, probs, masks)),
                                  identity=0.0 if args.finding == 'cardi' else 0.5)
            if not torch.isfinite(loss):
                raise ValueError('nonfinite RespAlign loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            avg += float(loss.detach()) * len(j)
        print(f'epoch {epoch + 1}: loss={avg / n:.6f}')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(adapter.state_dict(), args.out)


if __name__ == '__main__':
    main()
