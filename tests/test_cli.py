"""Exercise the public commands without real images or checkpoints."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]


class CLITests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.rng = np.random.default_rng(42)

    def cli(self, script, *args, ok=True):
        result = subprocess.run([sys.executable, '-B', str(ROOT/'src'/'mechloc'/script), *map(str, args)],
                                cwd=ROOT, capture_output=True, text=True, timeout=60,
                                env=dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2'))
        if ok:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def test_respalign_cli(self):
        clean = self.rng.random((3, 8, 5, 7), dtype=np.float32)
        photo = self.rng.random(clean.shape, dtype=np.float32)
        pairs, ck = self.d/'pairs.npz', self.d/'adapter.pt'
        np.savez(pairs, f_clean=clean, f_photo=photo, H=np.tile(np.eye(3), (3, 1, 1)),
                 classifier_weight=np.tile(np.linspace(.1, .2, 8), (2, 1)), classifier_bias=np.zeros(2))
        self.cli('train_respalign.py', '--cohort', 'P70', '--finding', 'cardi', '--pairs', pairs,
                 '--out', ck, '--epochs', 1, '--batch-size', 2)
        state = torch.load(ck, weights_only=True, map_location='cpu')
        self.assertTrue(all(torch.isfinite(t).all() for t in state.values()))
        self.assertGreater(torch.count_nonzero(state['w2.weight']).item(), 0)

    def test_geodistill_teacher_and_student_cli(self):
        from mechloc.geodistill import GeoHead, to_corners
        from mechloc.train_geodistill import student_targets

        feat = self.rng.normal(size=(4, 8, 3, 5)).astype(np.float32)
        group = np.array(['g1', 'g1', 'g2', 'g3'])
        dev = np.array([False, False, False, True])
        boxes = np.tile([.15, .30, .52, .64], (len(feat), 1))
        H = np.tile(np.eye(3), (len(feat), 1, 1))
        digital, pairs = self.d/'digital.npz', self.d/'pairs.npz'
        t, s = self.d/'teacher.pt', self.d/'student.pt'
        np.savez(digital, f_clean=feat, group=group, dev=dev, boxes=boxes)
        params = ('--max-epochs', 5)
        self.cli('train_geodistill.py', 'teacher', '--data', digital, '--out', t, *params)
        head = GeoHead(in_channels=8).eval()
        teacher = torch.load(t, weights_only=True, map_location='cpu')
        head.load_state_dict(teacher)
        with torch.no_grad():
            clean_boxes = to_corners(head(torch.from_numpy(feat)))
        torch.testing.assert_close(student_targets(head, torch.from_numpy(feat), H), clean_boxes)
        H[1, 0, 2] = 10
        expected = clean_boxes[1].clone()
        expected[::2] += 10/224
        torch.testing.assert_close(student_targets(head, torch.from_numpy(feat), H)[1], expected.clamp(0, 1))
        photo = feat + self.rng.normal(scale=.1, size=feat.shape).astype(np.float32)
        np.savez(pairs, f_clean=feat, f_photo=photo, H=H, group=group)
        self.cli('train_geodistill.py', 'student', '--data', pairs, '--teacher', t, '--out', s, *params)
        final = torch.load(s, weights_only=True, map_location='cpu')
        self.assertTrue(all(torch.isfinite(v).all() for v in final.values()))
        self.assertTrue(any(not torch.equal(v, teacher[k]) for k, v in final.items()))
        np.savez(digital, f_clean=feat, boxes=boxes, group=group, dev=[True, False, False, False])
        bad = self.d/'invalid.pt'
        problem = self.cli('train_geodistill.py', 'teacher', '--data', digital, '--out', bad, *params, ok=False)
        self.assertIn('disjoint groups', problem.stderr)
        self.assertFalse(bad.exists())

    def refiner_inputs(self):
        frame = pd.DataFrame(dict(ds=['A'] * 5, finding=['cardi'] * 5,
                                  patient=[f'p{i}' for i in range(5)], key=[f'k{i}' for i in range(5)],
                                  gt=['[[40,40,150,150]]'] * 4 + ['[]'], train=[True] * 3 + [False] * 2))
        arrays = dict(z=self.rng.normal(size=(5, 87)).astype(np.float32),
                      b_geo=np.tile([.2, .2, .7, .7], (5, 1)), b_resp=np.tile([.2, .2, .7, .7], (5, 1)))
        return frame, arrays

    def train_refiner(self, frame, arrays, ok=True):
        samples, features, out = self.d/'samples.csv', self.d/'features.npz', self.d/'ck'
        frame.to_csv(samples, index=False)
        np.savez(features, **arrays)
        result = self.cli('train_refiner.py', '--samples', samples, '--features', features,
                          '--out', out, '--max-epochs', 5, '--seeds', 42, ok=ok)
        return out/'refiner_42.pt', result

    def test_refiner_and_threshold_cli(self):
        frame, arrays = self.refiner_inputs()
        ck, _ = self.train_refiner(frame, arrays)
        state = torch.load(ck, weights_only=True, map_location='cpu')
        self.assertTrue(all(torch.isfinite(t).all() for t in state['state'].values()))
        self.assertTrue(torch.isfinite(state['mu']).all() and torch.isfinite(state['sd']).all())
        heldout, maps, output = self.d/'heldout.csv', self.d/'maps.npz', self.d/'metrics.csv'
        part = frame.iloc[3:].copy()
        part.to_csv(heldout, index=False)
        photo = self.rng.random((2, 224, 224), dtype=np.float32)
        response = np.zeros_like(photo)
        response[:, 42:160, 44:160] = .2
        response[:, 68:140, 66:144] = 1
        np.savez(maps, photo=photo, response=response, b_geo=arrays['b_geo'][3:])
        args = ('--samples', heldout, '--maps', maps, '--checkpoint', ck, '--out', output)
        self.cli('evaluate_thresholds.py', *args)
        results = pd.read_csv(output)
        self.assertEqual(results['key'].tolist(), ['k3'])
        cols = ['iou45', 'o_iou', 't_iou', 'ncd', 'ior']
        self.assertTrue(np.isfinite(results[cols]).all().all())
        row = results.iloc[0]
        curve = json.loads(row['curve'])
        self.assertEqual(set(map(float, curve)), {i/100 for i in range(5, 100, 5)})
        self.assertAlmostEqual(row['iou45'], curve['0.45'])
        self.assertAlmostEqual(row['o_iou'], max(curve.values()))
        self.assertAlmostEqual(row['t_iou'], np.mean(list(curve.values())))
        part.loc[part.index[0], 'train'] = True
        part.to_csv(heldout, index=False)
        self.assertIn('contains training records', self.cli('evaluate_thresholds.py', *args, ok=False).stderr)

    def test_refiner_rejects_invalid_features(self):
        for name, value, message in [('z', np.nan, 'non-finite values in z'),
                                     ('z', np.inf, 'non-finite values in z'),
                                     ('b_geo', .9, 'positive-area corner boxes'),
                                     ('b_resp', -.1, 'positive-area corner boxes')]:
            with self.subTest(name=name, value=value):
                frame, arrays = self.refiner_inputs()
                arrays[name][0, 0] = value
                ck, result = self.train_refiner(frame, arrays, ok=False)
                self.assertIn(message, result.stderr)
                self.assertFalse(ck.exists())
