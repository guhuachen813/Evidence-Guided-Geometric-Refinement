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
                                  patient=[f'p{i}' for i in range(5)], key=['001', '1', '002', '003', '004'],
                                  gt=['[[40,40,150,150]]'] * 4 + ['[]'], train=[True] * 3 + [False] * 2))
        arrays = dict(z=self.rng.normal(size=(5, 87)).astype(np.float32),
                      b_geo=np.tile(np.array([45, 45, 157, 157])/224, (5, 1)),
                      b_resp=np.tile(np.array([45, 45, 157, 157])/224, (5, 1)),
                      sample_ids=frame[['ds','key','finding']].to_numpy(dtype=str),
                      descriptor_version='integer-half-open-v2', grid_size=224)
        return frame, arrays

    def train_refiner(self, frame, arrays, ok=True, *, version=None):
        samples, features, out = self.d/'samples.csv', self.d/'features.npz', self.d/'ck'
        frame.to_csv(samples, index=False)
        np.savez(features, **arrays)
        args = ('--descriptor-version', version) if version is not None else ()
        result = self.cli('train_refiner.py', '--samples', samples, '--features', features,
                          '--out', out, '--max-epochs', 5, '--seeds', 42, *args, ok=ok)
        return out/'refiner_42.pt', result

    def test_direct_geodistill_control_cli(self):
        from mechloc.geodistill import GeoHead
        frame, arrays = self.refiner_inputs()
        csv, npz = self.d/'control.csv', self.d/'control.npz'
        frame.to_csv(csv, index=False)
        # Reverse the keyed cache and leave the final holdout reference empty.
        np.savez(npz, sample_ids=arrays['sample_ids'][::-1],
                 f_photo=self.rng.random((5,8,3,3),dtype=np.float32)[::-1])
        initial, out = self.d/'initial.pt', self.d/'direct.pt'
        state = GeoHead(in_channels=8).state_dict()
        torch.save({k.replace('conv.', 'd1.').replace('fc.', 'd2.'):v for k,v in state.items()}, initial)
        self.cli('fit_geodistill_control.py', '--samples', csv, '--features', npz,
                 '--initial', initial, '--out', out, '--finding', 'cardi', '--max-epochs', 5)
        fitted = torch.load(out, weights_only=True)
        self.assertTrue(any(not torch.equal(v, state[k]) for k,v in fitted.items()))
        log = json.loads(out.with_suffix('.json').read_text())
        self.assertEqual(log['training_records'], 3)
        self.assertEqual(log['fold_epochs'], [5,5,5])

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
        keys = part[['ds','key','finding']].to_numpy(dtype=str)
        np.savez(maps, photo=photo, response=response, b_geo=arrays['b_geo'][3:], sample_ids=keys)
        args = ('--samples', heldout, '--maps', maps, '--checkpoint', ck, '--out', output)
        self.cli('evaluate_thresholds.py', *args)
        original = output.read_bytes()
        # Reorder a heterogeneous cache; CSV row semantics and metrics must not change.
        response[1] = 0
        np.savez(maps, photo=photo[::-1], response=response[::-1],
                 b_geo=arrays['b_geo'][3:][::-1], sample_ids=keys[::-1])
        self.cli('evaluate_thresholds.py', *args)
        self.assertEqual(output.read_bytes(), original)
        features = self.d/'evidence.npz'
        self.cli('prepare_evidence.py', '--samples', heldout, '--maps', maps, '--out', features)
        with np.load(features, allow_pickle=False) as z:
            np.testing.assert_array_equal(z['sample_ids'], keys)
            np.testing.assert_allclose(z['b_resp'][0]*224, [66,68,144,140], atol=1e-5)
            self.assertEqual(z['descriptor_version'].item(), state['descriptor_version'])
        results = pd.read_csv(output, dtype={'key': str})
        self.assertEqual(results['key'].tolist(), ['003'])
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

    def test_legacy_descriptor_cache_and_untagged_checkpoint(self):
        from mechloc.descriptor import INTEGER_DESCRIPTOR, LEGACY_DESCRIPTOR

        frame, arrays = self.refiner_inputs()
        samples, maps = self.d/'samples.csv', self.d/'maps.npz'
        frame.to_csv(samples, index=False)
        image = np.zeros((len(frame), 224, 224), dtype=np.float32)
        image[:, 3, 3] = 1
        box = np.broadcast_to(np.array([3, 3, 4, 4], dtype=np.float32) / 224, (len(frame), 4))
        fields = dict(photo=image, response=image, b_geo=box, sample_ids=arrays['sample_ids'])
        np.savez(maps, **fields)
        for version, cli_args, expected in [(INTEGER_DESCRIPTOR, (), 1),
                                            (LEGACY_DESCRIPTOR, ('--descriptor-version', LEGACY_DESCRIPTOR), 0)]:
            features = self.d/f'{version}.npz'
            self.cli('prepare_evidence.py', '--samples', samples, '--maps', maps,
                     '--out', features, *cli_args)
            with np.load(features, allow_pickle=False) as z:
                self.assertEqual(z['descriptor_version'].item(), version)
                np.testing.assert_allclose(z['z'][:, 32:35], expected)
                if version == LEGACY_DESCRIPTOR:
                    legacy = dict(z)
        ck, wrong = self.train_refiner(frame, legacy, ok=False)
        self.assertIn('descriptor_version', wrong.stderr)
        self.assertFalse(ck.exists())
        ck, _ = self.train_refiner(frame, legacy, version=LEGACY_DESCRIPTOR)
        state = torch.load(ck, weights_only=True)
        self.assertEqual(state['descriptor_version'], LEGACY_DESCRIPTOR)
        part = frame.iloc[3:]
        part.to_csv(samples, index=False)
        np.savez(maps, **{key: val[3:] for key, val in fields.items()})
        out = self.d/'metrics.csv'
        args = ('--samples', samples, '--maps', maps, '--checkpoint', ck, '--out', out)
        self.cli('evaluate_thresholds.py', *args)
        tagged = out.read_bytes()
        state.pop('descriptor_version')
        torch.save(state, ck)
        self.cli('evaluate_thresholds.py', *args)
        self.assertEqual(out.read_bytes(), tagged)

    def test_cache_identity_and_metadata(self):
        from mechloc.cache_io import read_samples
        from mechloc.train_refiner import load

        frame, arrays = self.refiner_inputs()
        csv, npz = self.d/'ids.csv', self.d/'cache.npz'
        frame['patient'] = ['001','1','002','003','004']
        frame.to_csv(csv, index=False)
        self.assertEqual(read_samples(csv).patient.tolist(), frame.patient.tolist())
        order = np.array([3, 0, 4, 2, 1])
        permuted = {k: v[order] if isinstance(v, np.ndarray) else v for k, v in arrays.items()}
        np.savez(npz, **permuted)
        meta, aligned, _, _ = load(csv, npz)
        self.assertEqual(meta.key.tolist(), ['001','1','002','003'])
        np.testing.assert_array_equal(aligned['z'], arrays['z'][:4])
        variants = [({k:v for k,v in arrays.items() if k!='sample_ids'}, 'missing.*sample_ids'),
                    (arrays | {'sample_ids': arrays['sample_ids'][[0,0,2,3,4]]}, 'duplicate NPZ'),
                    (arrays | {'sample_ids': arrays['sample_ids'][1:]}, 'sample key mismatch'),
                    (arrays | {'grid_size': 225}, 'grid_size'),
                    (arrays | {'descriptor_version': 'other'}, 'descriptor_version')]
        for variant, message in variants:
            with self.subTest(message=message):
                np.savez(npz, **variant)
                with self.assertRaisesRegex(ValueError, message):
                    load(csv, npz)
        pd.concat([frame, frame.iloc[:1]]).to_csv(csv, index=False)
        with self.assertRaisesRegex(ValueError, 'duplicate samples CSV'):
            read_samples(csv)

    def test_refiner_rejects_invalid_features(self):
        for name, value, message in [('z', np.nan, 'non-finite values in z'),
                                     ('z', np.inf, 'non-finite values in z'),
                                     ('b_geo', .9, 'positive-area corner boxes'),
                                     ('b_resp', -.1, 'positive-area corner boxes'),
                                     ('b_geo', .2001, 'must already be quantized')]:
            with self.subTest(name=name, value=value):
                frame, arrays = self.refiner_inputs()
                arrays[name][0, 0] = value
                ck, result = self.train_refiner(frame, arrays, ok=False)
                self.assertIn(message, result.stderr)
                self.assertFalse(ck.exists())
