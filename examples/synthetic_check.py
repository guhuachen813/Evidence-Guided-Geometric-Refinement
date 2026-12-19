"""Self-check of the released components on synthetic tensors.

Runs without any data: builds random descriptors, boxes and a response map,
then verifies the descriptor size, the parameter counts, the bounded update,
the ablation masks, the folding identity and the GeoDistill objective.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mechloc.descriptor import N_FEATURES, apply_arm, build_descriptor
from mechloc.refiner import EviRefine, count_parameters
from mechloc.respalign import Adapter, adapter_parameters, fold_readout
from mechloc.geodistill import GeoHead, box_loss, distillation_loss, flip_boxes_horizontal, to_corners


def check_geodistill(feat: torch.Tensor) -> int:
    geo = GeoHead()
    n_params = sum(p.numel() for p in geo.parameters())
    assert n_params == 16468
    target = feat.new_tensor([[0.1, 0.2, 0.4, 0.6]]).expand(len(feat), -1)
    reflected = feat.new_tensor([[0.6, 0.2, 0.9, 0.6]]).expand_as(target)
    torch.testing.assert_close(flip_boxes_horizontal(target), reflected)
    torch.testing.assert_close(flip_boxes_horizontal(reflected), target)
    torch.testing.assert_close(box_loss(target, target), feat.new_zeros(()), atol=1e-6, rtol=0)

    # GAP makes the head invariant to feature flips, so check both actual inputs.
    inputs, outputs = [], []

    def record(_module, args, output):
        inputs.append(args[0])
        outputs.append(output.detach())

    handle = geo.register_forward_hook(record)
    try:
        loss = distillation_loss(geo, feat, target)
    finally:
        handle.remove()
    assert len(inputs) == 2
    torch.testing.assert_close(inputs[0], feat)
    torch.testing.assert_close(inputs[1], feat.flip(-1))
    pred, pred_flipped = map(to_corners, outputs)
    for boxes in (pred, pred_flipped, reflected):
        assert ((0 <= boxes) & (boxes <= 1)).all()
        assert (boxes[:, 2:] > boxes[:, :2]).all()
    expected = 0.5 * (box_loss(pred, target) + box_loss(pred_flipped, reflected))
    torch.testing.assert_close(loss, expected)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in geo.parameters())
    return n_params


def main():
    torch.manual_seed(0)
    n = 5
    photo = torch.rand(224, 224)
    response = torch.rand(224, 224)
    b_geo = torch.tensor([[45, 56, 157, 179]] * n, dtype=photo.dtype) / 224
    b_resp = torch.tensor([[49, 54, 148, 175]] * n, dtype=photo.dtype) / 224

    d = torch.stack([build_descriptor(photo, response, b_resp[i], b_geo[i]) for i in range(n)])
    assert d.shape == (n, N_FEATURES), d.shape
    finding = torch.arange(n) % 4
    head = EviRefine()
    assert count_parameters(head) == 1556, count_parameters(head)
    out = head(d, finding, b_geo)
    assert out.shape == (n, 4) and bool(((out[:, 2:] > out[:, :2]).all()))

    # The bounded update cannot move a coordinate beyond exp(+-0.5).
    with torch.no_grad():
        head.bias.fill_(20.0)
        out_max = head(d, finding, b_geo)
    v0 = torch.cat([(b_geo[:, :2] + b_geo[:, 2:]) / 2, b_geo[:, 2:] - b_geo[:, :2]], 1)
    v1 = torch.cat([(out_max[:, :2] + out_max[:, 2:]) / 2, out_max[:, 2:] - out_max[:, :2]], 1)
    ratio = (v1 / v0.clamp(min=1e-6)).max()
    assert ratio <= torch.exp(torch.tensor(0.5)) + 1e-5, ratio

    # Ablation masks remove exactly the intended groups.
    zr = apply_arm(d, "without_response", b_geo)
    assert torch.count_nonzero(zr[:, 16:20]) == 0 and torch.count_nonzero(zr[:, 24:55]) == 0
    assert torch.allclose(zr[:, 20:24], b_geo)

    assert torch.count_nonzero(zr[:, 55:]) == 0
    za = apply_arm(d, "without_appearance")
    assert torch.count_nonzero(za[:, :16]) == torch.count_nonzero(za[:, 55:71]) == 0
    assert torch.equal(za[:, 16:55], d[:, 16:55]) and torch.equal(za[:, 71:], d[:, 71:])
    zs = apply_arm(d, "without_region")
    assert torch.count_nonzero(zs[:, 31:55]) == torch.count_nonzero(zs[:, 71:]) == 0
    assert torch.equal(zs[:, 55:71], d[:, 55:71])

    # Adapter folding reproduces the adapted readout.
    adapter = Adapter()
    with torch.no_grad():
        adapter.w1.weight.normal_(0, 0.01)
        adapter.w2.weight.normal_(0, 0.01)
        adapter.w1.bias.normal_(0, 0.01)
    feat = torch.randn(n, 1024, 7, 7)
    w = torch.randn(1024)
    w_eff, kappa = fold_readout(w, adapter)
    direct = (adapter(feat) * w[None, :, None, None]).mean((2, 3)).sum(1) + 0.0
    folded = (feat * w_eff[None, :, None, None]).mean((2, 3)).sum(1) + kappa
    assert torch.allclose(direct, folded, atol=1e-4), (direct - folded).abs().max()

    geo_parameters = check_geodistill(feat)

    print("descriptor", tuple(d.shape))
    print("EviRefine parameters", count_parameters(head))
    print("adapter parameters", adapter_parameters(), "GeoDistill", geo_parameters)
    print("all checks passed")


if __name__ == "__main__":
    main()
