import argparse
import contextlib
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import active_learning as al
from download_training import select_rows
from signar import setup
from signer_tracking import SignerTracker
from test_active_learning import clip


def body(x=.5):
    points = [SimpleNamespace(x=x, y=.5, z=0., visibility=1.) for _ in range(33)]
    points[11].x, points[12].x = x - .1, x + .1
    points[11].y = points[12].y = .35
    return points


class V3Tests(unittest.TestCase):
    def test_lock_does_not_jump_to_bystander_after_loss(self):
        tracker = SignerTracker()
        first = tracker.select([body(.85), body(.5)])
        self.assertAlmostEqual(first[11, 0], .4)
        self.assertIsNone(tracker.select([body(.85)]))
        self.assertIsNone(tracker.select([]))
        self.assertIsNotNone(tracker.select([body(.52), body(.85)]))
        tracker.reset()
        self.assertIsNotNone(tracker.select([body(.85)]))

    def test_explicit_target_selects_off_center_signer(self):
        tracker = SignerTracker()
        tracker.reset((.85, .35))
        selected = tracker.select([body(.5), body(.85)])
        self.assertAlmostEqual(float(selected[11, 0]), .75)

    def test_ambiguous_people_and_invisible_shoulders_fail_closed(self):
        tracker = SignerTracker()
        self.assertIsNone(tracker.select([body(.48), body(.52)]))
        person = body()
        person[11].visibility = .1
        self.assertIsNone(tracker.select([person]))

    def test_hand_crop_remaps_coordinates_and_rejects_unassociated_hand(self):
        tracker = SignerTracker()
        person = body()
        pose = Mock()
        pose.detect_for_video.return_value = SimpleNamespace(pose_landmarks=[person])
        hand = Mock()
        # Selected body's crop: x=.24..76, y=.19..66 (pixel rounding allowed).
        accepted = [SimpleNamespace(x=.5, y=.65, z=0.) for _ in range(21)]
        foreign = [SimpleNamespace(x=.95, y=.65, z=0.) for _ in range(21)]
        hand.detect_for_video.return_value = SimpleNamespace(
            hand_landmarks=[accepted, foreign],
            handedness=[[SimpleNamespace(category_name='Left', score=.9)],
                        [SimpleNamespace(category_name='Right', score=.99)]])
        mp = SimpleNamespace(Image=lambda **kwargs: kwargs, ImageFormat=SimpleNamespace(SRGB=1))
        with patch.dict('sys.modules', {'mediapipe': mp}):
            hp, hm, pp, pm = tracker.extract(np.zeros((100, 100, 3), np.uint8), 1, hand, pose)
        self.assertTrue(pm)
        self.assertEqual(hm.tolist(), [True, False])
        self.assertAlmostEqual(float(hp[0, 0, 0]), .5, delta=.015)
        self.assertAlmostEqual(float(hp[0, 0, 1]), .5, delta=.015)

    def test_idle_trim_keeps_aligned_arrays_and_scalar_metadata(self):
        arrays = clip()
        arrays = {k: np.concatenate([v[:1].repeat(30, axis=0), v, v[:1].repeat(30, axis=0)])
                  for k, v in arrays.items()}
        arrays['hand_present'][:30] = False
        arrays['hand_present'][-30:] = False
        arrays['fps'] = np.asarray(30.)
        trimmed = al.trim_recording(arrays)
        self.assertEqual(len(trimmed['hands']), len(clip()['hands']) + 10)
        self.assertEqual(len(trimmed['pose']), len(trimmed['hands']))
        self.assertEqual(float(trimmed['fps']), 30.)

    def test_dataset_selection_preserves_signers_and_labels(self):
        def row(signer, video, label='HELLO'):
            return {'Participant ID': signer, 'Video file': video, 'Gloss': label}
        tables = {'train': [row('a', 'a.mp4'), row('a', 'b.mp4'), row('b', 'c.mp4')],
                  'val': [row('c', 'd.mp4')], 'test': [row('d', 'e.mp4')]}
        selected = select_rows(tables, ['HELLO'], 2)
        self.assertEqual([r['Video file'] for r in selected[:2]], ['a.mp4', 'c.mp4'])
        tables['val'][0]['Participant ID'] = 'a'
        with self.assertRaisesRegex(ValueError, 'overlap'):
            select_rows(tables, ['HELLO'], 2)

    def test_downloaded_features_keep_provenance_and_load_for_replay(self):
        from download_training import save_features
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / 'hello.mp4'
            video.write_bytes(b'fixture')
            output = root / 'train' / 'hello.npz'
            _, cp = al.load_model(al.BASE)
            extractor = SimpleNamespace(extract_video=Mock(return_value=clip()))
            with patch.dict('sys.modules', {'extract_landmarks': extractor}):
                self.assertEqual(save_features(video, output, 'HELLO', 'train', 'a', cp), 'saved')
                self.assertEqual(save_features(video, output, 'HELLO', 'train', 'a', cp), 'cached')
            self.assertEqual(extractor.extract_video.call_count, 1)
            with np.load(output, allow_pickle=False) as data:
                self.assertEqual(str(data['source_sha256']), al.digest(video))
                self.assertEqual(str(data['participant']), 'a')
            x, y, domains, manifest = al.load_data([(output, 'original')], cp['labels'], {}, cp['preprocessing'])
            self.assertEqual(x.shape, (1, 48, cp['input_size']))
            self.assertEqual(domains.tolist(), ['original'])

    def test_migration_training_persistence_and_reload(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(StringIO()):
            store = Path(tmp)
            old, cp = al.load_model(al.BASE)
            path = setup(store, al.BASE)
            migrated, new = al.load_model(path)
            x = torch.randn(2, 48, cp['input_size'])
            torch.testing.assert_close(migrated(x), old(x), rtol=0, atol=0)
            self.assertEqual(setup(store, al.BASE), path)
            folder = al.new_session(store, 'train', 'tester')
            al.save_review(folder, clip(), 'HELLO', cp['labels'])
            args = argparse.Namespace(store=store, base=al.BASE, features=store / 'missing',
                                      epochs=2, patience=2, lr=.001, seed=42)
            run = al.train(args)
            trained, trained_cp = al.load_model(run / 'model.pt')
            self.assertEqual(trained_cp['architecture'], 'temporal_residual_v3')
            self.assertFalse(torch.equal(trained.head[-1].weight, migrated.head[-1].weight))
            self.assertTrue(torch.equal(trained.baseline.layers[0].weight, migrated.baseline.layers[0].weight))
            self.assertEqual(al.active_path(store, al.BASE), path)  # no validation => no activation
            report = json.loads((run / 'report.json').read_text())
            self.assertFalse(report['promotion_allowed'])
            from recognition import Recognizer
            reader = Recognizer(store, al.BASE)
            self.assertEqual(reader.cp['architecture'], 'temporal_residual_v3')
            self.assertEqual(reader.predict(clip())[0], 'HELLO')


if __name__ == '__main__':
    unittest.main()
