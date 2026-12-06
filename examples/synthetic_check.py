"""Self-check of the released components on synthetic tensors.

Runs without any data: builds random descriptors, boxes and a response map,
then verifies the descriptor size, the parameter counts, the bounded update,
the ablation masks and the folding identity.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mechloc.descriptor import N_FEATURES, apply_arm, build_descriptor
from mechloc.refiner import EviRefine, count_parameters
from mechloc.respalign import Adapter, adapter_parameters, fold_readout
from mechloc.geodistill import GeoHead, distillation_loss


def main():
    torch.manual_seed(0)
    n = 5
    photo = torch.rand(224, 224)
    response = torch.rand(224, 224)
    b_geo = torch.tensor([[0.20, 0.25, 0.70, 0.80]] * n)
    b_resp = torch.tensor([[0.22, 0.24, 0.66, 0.78]] * n)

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

    # GeoDistill losses are finite and the head has the reported size.
    geo = GeoHead()
    assert sum(p.numel() for p in geo.parameters()) == 16468
    target = torch.tensor([[0.25, 0.3, 0.6, 0.7]] * n)
    assert torch.isfinite(distillation_loss(geo(torch.randn(n, 1024, 7, 7)), target))

    print("descriptor", tuple(d.shape))
    print("EviRefine parameters", count_parameters(head))
    print("adapter parameters", adapter_parameters(), "GeoDistill", sum(p.numel() for p in geo.parameters()))
    print("all checks passed")


if __name__ == "__main__":
    main()
