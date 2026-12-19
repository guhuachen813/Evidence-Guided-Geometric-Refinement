import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchvision.models import densenet121

from mechloc.evaluate_thresholds import evaluate_photo
from mechloc.metrics import best_iou, ior, ncd, quant, threshold_ious
from mechloc.refiner import EviRefine
from mechloc.respalign import Adapter, alignment_loss, spatial_attribution, training_response
from mechloc.stats import aggregate, paired_bootstrap
from mechloc.train_refiner import load, target_loss
from mechloc.train_respalign import anatomical_prior, prepare_targets


class ReproductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_integer_descriptor_uses_same_pixel_for_mask_and_pool(self):
        from mechloc.descriptor import LEGACY_DESCRIPTOR, SL, build_descriptor, regions
        b = torch.tensor([3, 3, 4, 4], dtype=torch.float32) / 224
        m = torch.zeros(224, 224)
        m[3, 3] = 1
        self.assertEqual(regions(b, b, 224, version=LEGACY_DESCRIPTOR)[0].nonzero().tolist(), [[4, 4]])
        self.assertEqual(regions(b, b, 224)[0].nonzero().tolist(), [[3, 3]])
        z = build_descriptor(m, m, b, b)
        for group in ('J_G', 'J_U', 'M_U'):
            lo, hi = SL[group]
            torch.testing.assert_close(z[lo:hi], torch.ones(16))
        torch.testing.assert_close(z[32:35], torch.ones(3))
        legacy = build_descriptor(m, m, b, b, version=LEGACY_DESCRIPTOR)
        torch.testing.assert_close(legacy[32:35], torch.zeros(3))
        with self.assertRaisesRegex(ValueError, 'quantized'):
            build_descriptor(m, m, b, b + .0001)

    def test_half_open_masks_and_crops_cover_every_grid_boundary(self):
        from mechloc.descriptor import _crop_pool, regions
        size = 224
        m = torch.arange(size * size, dtype=torch.float32).reshape(size, size)
        # All 225 possible endpoints, including 0 and 224, occur on both axes.
        for x in range(size):
            y = size - 1 - x
            b = torch.tensor([x, y, x + 1, y + 1], dtype=torch.float32) / size
            with self.subTest(x=x, y=y):
                r, g, both, only_r, only_g, union = regions(b, b, size)
                for mask in (r, g, both, union):
                    self.assertEqual(mask.nonzero().tolist(), [[y, x]])
                self.assertFalse((only_r | only_g).any())
                torch.testing.assert_close(_crop_pool(m, b), m[y, x].expand(16), rtol=0, atol=0)

    def test_descriptor_pooling_uses_integer_base_and_union_bounds(self):
        from mechloc.descriptor import SL, build_descriptor, regions
        size = 224
        # These left/top and right/bottom endpoints exposed legacy floor/ceil drift.
        b_geo = torch.tensor([31, 62, 57, 114], dtype=torch.float32) / size
        b_resp = torch.tensor([33, 64, 57, 121], dtype=torch.float32) / size
        photo = torch.rand(size, size)
        response = torch.rand_like(photo)
        g = torch.zeros_like(photo, dtype=torch.bool)
        r = torch.zeros_like(g)
        g[62:114, 31:57] = True
        r[64:121, 33:57] = True
        for got, want in zip(regions(b_resp, b_geo, size), (r, g, r & g, r & ~g, g & ~r, r | g)):
            self.assertTrue(torch.equal(got, want))
        z = build_descriptor(photo, response, b_resp, b_geo)
        for group, crop in [('J_G', photo[62:114, 31:57]),
                            ('J_U', photo[62:121, 31:57]),
                            ('M_U', response[62:121, 31:57])]:
            lo, hi = SL[group]
            want = torch.nn.functional.adaptive_avg_pool2d(crop[None, None], 4).flatten()
            torch.testing.assert_close(z[lo:hi], want, rtol=0, atol=0)

    def test_split_audit_uses_original_identity_and_keeps_unavailable_roles(self):
        from mechloc.audit_partitions import FIELDS, audit
        setting = 'P70-to-R80'
        rows = [(setting, 'evaluation', 'CheXpert', '001', '010'),
                (setting, 'geo_student', 'CheXpert', '002', '010'),
                (setting, 'refiner', 'VinDr', '001', '010'),
                (setting, 'unlabeled_target', 'CheXpert', '001', '010')]
        d = pd.DataFrame(rows, columns=FIELDS)
        out = audit(d)[setting]
        self.assertEqual(out['geo_student']['group_overlap'], 1)
        self.assertEqual(out['geo_student']['image_overlap'], 0)
        self.assertEqual(out['refiner']['group_overlap'], 0)
        self.assertEqual(out['unlabeled_target']['image_overlap'], 1)
        self.assertEqual(out['digital_teacher']['status'], 'not_audited')

    def test_nullable_metrics_fail_before_seed_average(self):
        from mechloc.stats import paired_intervals
        d = pd.DataFrame({'ds': ['S']*4, 'finding': ['eff']*4, 'key': ['001']*4,
                          'arm': ['EGRLoc']*2+['LayerCAM']*2, 'seed': [42,7,42,7],
                          'iou': pd.array([.8,pd.NA,.2,.3], dtype='Float64')})
        with self.assertRaisesRegex(ValueError, 'missing per-seed'):
            paired_intervals(d, ['iou'], strict_pairs=True, expected_seeds=[42,7])
        d.loc[1, 'iou'] = np.inf
        with self.assertRaisesRegex(ValueError, 'non-finite per-seed'):
            paired_intervals(d, ['iou'], strict_pairs=True, expected_seeds=[42,7])
        d.loc[1, 'iou'] = .6
        self.assertAlmostEqual(paired_intervals(d, ['iou'], strict_pairs=True).loc['iou','delta'], .45)

    def test_small_box_giou_and_multi_target_loss(self):
        from mechloc.geodistill import giou, box_loss
        from mechloc.train_refiner import target_loss
        b = torch.tensor([[0.,0.,1e-5,1e-5],[0.,0.,.2,.2]], requires_grad=True)
        other = torch.tensor([[0.,0.,1e-5,1e-5],[.3,.3,.5,.5]])
        torch.testing.assert_close(giou(b, b.detach()), torch.ones(2))
        self.assertEqual(float(box_loss(b, b.detach()).detach()), 0.)
        torch.testing.assert_close(giou(b, other), torch.tensor([1.,-.68]))
        targets = torch.stack((torch.zeros_like(other), b.detach(), other), dim=1)
        loss = target_loss(b, targets)
        torch.testing.assert_close(loss, torch.zeros(2))
        loss.sum().backward()
        self.assertTrue(torch.isfinite(b.grad).all())

    def test_frozen_densenet(self):
        m = densenet121(weights=None, num_classes=2).eval().requires_grad_(False)
        a = Adapter().eval().requires_grad_(False)
        a.w2.weight.normal_(0, .01)
        x = torch.rand(2, 3, 224, 224)
        tap = []
        hook = m.features[9].register_forward_hook(lambda _m, _i, y: tap.append(y))
        try:
            f = m.features(x.clone().requires_grad_(True))
        finally:
            hook.remove()
        score = m.classifier(a(f).mean((2, 3)))[:, 1]
        g, = torch.autograd.grad(score.sum(), tap[0])
        cam = (g.relu() * tap[0]).sum(1, keepdim=True).relu()
        cam = cam - cam.amin((2, 3), keepdim=True)
        cam = cam / cam.amax((2, 3), keepdim=True).clamp_min(1e-8)
        ref = torch.nn.functional.interpolate(cam, (224, 224), mode='bilinear', align_corners=False)[:, 0]
        m.classifier.weight.grad = torch.ones_like(m.classifier.weight)
        for context in (torch.enable_grad, torch.no_grad, torch.inference_mode):
            with context():
                out = spatial_attribution(m, a, x.clone())
            self.assertFalse(out.requires_grad)
            torch.testing.assert_close(out, ref, atol=2e-6, rtol=2e-5)
        self.assertTrue((m.classifier.weight.grad == 1).all())

    def test_resp_training(self):
        fc, fp = torch.rand(2, 8, 5, 7), torch.rand(2, 8, 5, 7)
        c = torch.nn.Linear(8, 2)
        with torch.no_grad():
            c.weight[1].fill_(.1)
        H = np.repeat(np.eye(3)[None], 2, axis=0)
        H[1, 0, 2] = 2
        cam, prob, mask = prepare_targets(fc, c, H, 'cardi', size=32)
        np.testing.assert_array_equal(mask[0], anatomical_prior('cardi', 32))
        np.testing.assert_array_equal(mask[1, :, :2], 0)
        np.testing.assert_array_equal(mask[1, :, 2:], mask[0, :, :-2])
        a = Adapter(channels=8)
        loss = alignment_loss(a, c, fp, fc, *(torch.from_numpy(y) for y in (cam, prob, mask)))
        loss.backward()
        self.assertTrue(torch.isfinite(a.w2.weight.grad).all() and a.w2.weight.grad.abs().sum() > 0)
        self.assertIsNone(c.weight.grad)

    def test_simplified_respalign_loss_and_gradients(self):
        rng = torch.Generator().manual_seed(17)
        fc, fp = [torch.randn(2, 8, 5, 7, dtype=torch.float64, generator=rng) for _ in range(2)]
        target, prob = (torch.rand(shape, dtype=torch.float64, generator=rng) for shape in [(2, 32, 32), (2,)])
        mask = torch.rand(2, 32, 32, dtype=torch.float64, generator=rng)
        adapter = Adapter(channels=8).double()
        classifier = torch.nn.Linear(8, 2).double().requires_grad_(False)
        with torch.no_grad():
            adapter.w2.weight.normal_(0, .1, generator=rng)
        w = classifier.weight[1]
        projected = adapter(fp)
        cam = training_response(projected, w, 32)
        flipped = training_response(adapter(fp.flip(-1)), w, 32)
        p = classifier(projected.mean((2, 3))).softmax(1)[:, 1]
        mse = torch.nn.functional.mse_loss
        base = (mse(cam, target) + .5 * mse(flipped, target.flip(-1))
                + .5 * mse(p, prob) + .1 * (cam * (1 - mask)).mean())
        clean = mse(training_response(adapter(fc), w, 32), training_response(fc, w, 32))
        for identity in (0., .5):
            expected = base + identity * clean
            actual = alignment_loss(adapter, classifier, fp, fc, target, prob, mask, identity=identity)
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
            g1 = torch.autograd.grad(actual, tuple(adapter.parameters()))
            g2 = torch.autograd.grad(expected, tuple(adapter.parameters()), retain_graph=True)
            torch.testing.assert_close(g1, g2, atol=1e-12, rtol=1e-12)

    def test_nonfinite_prediction_fails_at_first_threshold(self):
        for bad in (np.nan, np.inf, -np.inf):
            with self.subTest(bad=bad):
                box = [bad, .2, .6, .6]
                with self.assertRaisesRegex(ValueError, 'non-finite predicted box'):
                    quant([box])
                calls = []
                def predict(tau):
                    calls.append(tau)
                    return box
                with self.assertRaisesRegex(ValueError, 'non-finite predicted box'):
                    threshold_ious(predict, [[.1, .2, .7, .8]])
                self.assertEqual(calls, [.05])

    def test_equal_findings(self):
        samples = [('A', f, 'p', float(f == 'ede')) for f in ('cardi', 'eff', 'atel', 'ede')]
        samples += [('B', f, 'p', 0.) for f in ('cardi', 'eff', 'atel')]
        d = pd.DataFrame(samples, columns=['ds', 'finding', 'key', 'iou'])
        self.assertAlmostEqual(aggregate(d), .25)
        self.assertAlmostEqual(aggregate(d, weighting='cell'), 1/7)
        pairs = pd.concat([d.assign(arm='EGRLoc'), d.assign(arm='LayerCAM', iou=0.)])
        self.assertAlmostEqual(paired_bootstrap(pairs)['ci_low'], .25)

    def test_rare_and_unmatched_pairs(self):
        rows = [('A', 'cardi', str(i), arm, value) for i in range(20)
                for arm, value in [('EGRLoc', .4), ('LayerCAM', .2)]]
        rows += [('A', 'ede', '0', 'EGRLoc', .4)]
        cols = ['ds', 'finding', 'key', 'arm', 'iou']
        for paired in (True, False):
            df = pd.DataFrame(rows + ([('A', 'ede', '0', 'LayerCAM', .2)] if paired else []), columns=cols)
            if paired:
                result = paired_bootstrap(df)
            else:
                with self.assertWarns(RuntimeWarning):
                    result = paired_bootstrap(df)
                with self.assertRaises(ValueError):
                    paired_bootstrap(df, strict_pairs=True)
            for k in ('delta', 'ci_low', 'ci_high'):
                self.assertAlmostEqual(result[k], .2)

    def test_seeds_checked_before_averaging(self):
        seeds = [42, 7, 13, 17, 29]
        rows = [('A', 'cardi', 'p', 'k', arm, seed, v) for seed in seeds
                for arm, v in [('EGRLoc', .9), ('LayerCAM', .7)]]
        d = pd.DataFrame(rows, columns=['ds', 'finding', 'patient', 'key', 'arm', 'seed', 'iou'])
        opts = dict(group='patient', photo='key', strict_pairs=True, n=20)
        self.assertAlmostEqual(paired_bootstrap(d, expected_seeds=seeds, **opts)['delta'], .2)
        with self.assertRaisesRegex(ValueError, 'incomplete seed'):
            paired_bootstrap(d.drop(3), **opts)
        with self.assertRaisesRegex(ValueError, 'incomplete seed'):
            paired_bootstrap(d[d.seed != 29], expected_seeds=seeds, **opts)
        with self.assertRaisesRegex(ValueError, 'duplicate seed'):
            paired_bootstrap(pd.concat([d, d.iloc[[0]]]), expected_seeds=seeds, **opts)
        with self.assertRaisesRegex(ValueError, 'missing per-seed'):
            paired_bootstrap(d.assign(iou=d.iou.mask(d.index == 0)), expected_seeds=seeds, **opts)

    def test_multi_reference_rules(self):
        p = np.array([10, 10, 30, 30]) / 224
        refs = np.array([[16, 10, 30, 30], [0, 0, 40, 40]]) / 224
        self.assertAlmostEqual(best_iou(p, refs), .7)
        self.assertAlmostEqual(ior(p, refs), 1.0)
        self.assertAlmostEqual(ncd(p, refs), 3 / np.sqrt(280))
        # Both targets have zero IoU. A closer normalized center wins the tie.
        refs = np.array([[60, 10, 80, 30], [30, 10, 50, 30]]) / 224
        self.assertAlmostEqual(ncd(p, refs), 1.0)

    def test_model_masks(self):
        box = torch.tensor([[.2, .2, .6, .6]])
        z = torch.rand(1, 87)
        for arm, indices in [('without_appearance', [0, 55]), ('without_response', [16, 31, 55, 71]),
                             ('without_region', [31, 71])]:
            m = EviRefine(arms=arm)
            with torch.no_grad():
                m.net[0].weight.fill_(.01)
                m.net[-1].weight.fill_(.02)
            perturb = z.clone()
            perturb[:, indices] = 9
            fi = torch.tensor([0])
            torch.testing.assert_close(m(z, fi, box), m(perturb, fi, box), rtol=0, atol=0)

    def test_positive_policy(self):
        box = torch.tensor([[.2, .2, .6, .6]], requires_grad=True)
        target = torch.cat([box.detach(), torch.full_like(box, float('nan'))])[None]
        target_loss(box, target).sum().backward()
        self.assertTrue(torch.isfinite(box.grad).all())
        with self.assertRaisesRegex(ValueError, 'positive'):
            target_loss(box, torch.zeros(1, 1, 4))
        for metric in (best_iou, ncd, ior):
            with self.assertRaisesRegex(ValueError, 'positive'):
                metric(box.detach()[0], [])
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            pd.DataFrame(dict(ds=['A'] * 2, patient=['p0', 'p1'], key=['k0', 'k1'],
                              finding=['cardi'] * 2, gt=['[]', '[[20,20,100,100]]'],
                              train=[False, True])).to_csv(d/'meta.csv', index=False)
            np.savez(d/'evidence.npz', z=np.stack([np.zeros(87), np.ones(87)]),
                     sample_ids=np.array([['A','k0','cardi'], ['A','k1','cardi']]),
                     descriptor_version='integer-half-open-v2', grid_size=224,
                     b_geo=np.tile(np.array([45,45,134,134])/224, (2,1)),
                     b_resp=np.tile(np.array([45,45,134,134])/224, (2,1)))
            with self.assertWarns(UserWarning):
                meta, arr, _, _ = load(d/'meta.csv', d/'evidence.npz')
            self.assertEqual(meta.key.tolist(), ['k1'])
            self.assertTrue((arr['z'] == 1).all())

    def test_thresholds_rerun_head(self):
        response = torch.zeros(224, 224)
        response[60:156, 60:156] = .2
        response[80:144, 80:144] = 1
        model = EviRefine()
        descriptors = []
        def record(_model, args):
            descriptors.append(args[0].clone())
        with torch.no_grad():
            model.net[0].weight.fill_(.01)
            model.net[-1].weight.fill_(.01)
        h = model.register_forward_pre_hook(record)
        try:
            out = evaluate_photo(torch.rand_like(response), response, [.2,.2,.7,.7], 'cardi',
                                 [[.23,.23,.73,.73]], model, torch.zeros(87), torch.ones(87))
        finally:
            h.remove()
        self.assertEqual(len(descriptors), 19)
        self.assertFalse(torch.equal(descriptors[0], descriptors[-1]))
        self.assertEqual(out['o_iou'], max(out['curve'].values()))
        self.assertAlmostEqual(out['t_iou'], np.mean(list(out['curve'].values())))
        self.assertEqual(out['iou45'], out['curve'][.45])


if __name__ == '__main__':
    unittest.main()
