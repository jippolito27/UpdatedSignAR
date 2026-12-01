import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch

import active_learning as al
from recognition import Recognizer, sequence_distance
from test_active_learning import clip


class RecognitionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.labels = ['HELLO', 'HELP']
        self.base = self.root / 'base.pt'
        model = al.SignModel(119, 2)
        # Force the network to confidently make the wrong prediction for HELLO.
        for parameter in model.parameters():
            parameter.data.zero_()
        model.layers[8].bias.data[1] = 10
        torch.save(dict(state_dict=model.state_dict(), input_size=119, steps=48,
                        labels=self.labels, preprocessing='shoulder_xy_masks_v1'), self.base)
        self.store = self.root / 'store'
        torch.set_num_threads(1)

    def save(self, arrays, label='HELLO', split='train'):
        folder = al.new_session(self.store, split, 'tester')
        return al.save_review(folder, arrays, label, self.labels)

    def test_saved_correction_overrides_wrong_network_and_refreshes(self):
        r = Recognizer(self.store, self.base)
        self.assertEqual(r.predict(clip())[0], 'HELP')
        self.save(clip())
        self.assertEqual(r.predict(clip())[0], 'HELLO')
        self.assertEqual(len(r.templates), 1)

    def test_test_and_validation_examples_never_teach_recognizer(self):
        self.save(clip(), split='test')
        self.save(clip(1), split='val')
        r = Recognizer(self.store, self.base)
        self.assertFalse(r.templates)
        self.assertEqual(r.predict(clip())[0], 'HELP')

    def test_conflicting_training_labels_abstain(self):
        self.save(clip(), 'HELLO')
        self.save(clip(), 'HELP')
        r = Recognizer(self.store, self.base)
        self.assertEqual(r.predict(clip())[0], 'UNCERTAIN')

    def test_one_label_does_not_claim_unrelated_signs(self):
        self.save(clip())
        r = Recognizer(self.store, self.base)
        distant = clip()
        distant['hands'][..., 0] += 2
        self.assertEqual(r.predict(distant)[0], 'HELP')

    def test_small_camera_transform_still_matches(self):
        self.save(clip())
        transformed = clip()
        for key in ('hands', 'pose'):
            transformed[key][..., :2] = transformed[key][..., :2] * .95 + .02
        r = Recognizer(self.store, self.base)
        self.assertEqual(r.predict(transformed)[0], 'HELLO')

    def test_pinned_checkpoint_is_model_only(self):
        self.save(clip())
        r = Recognizer(self.store, self.base, checkpoint=self.base)
        self.assertFalse(r.templates)
        self.assertEqual(r.predict(clip())[0], 'HELP')

    def test_active_checkpoint_reloads_without_restart(self):
        r = Recognizer(self.store, self.base)
        cp = torch.load(self.base, weights_only=True)
        cp['state_dict']['layers.8.bias'] = torch.tensor([10., 0.])
        run = self.store / 'runs' / 'updated'
        run.mkdir(parents=True)
        torch.save(cp, run / 'model.pt')
        al.atomic_json(self.store / 'active.json', dict(run='updated', sha256=al.digest(run / 'model.pt')))
        self.assertEqual(r.predict(clip())[0], 'HELLO')

    def test_dtw_aligns_repeated_frames(self):
        a = np.zeros((48, 417), np.float32)
        a[24:, :84] = 1
        b = a.copy()
        b[20:, :84] = 1
        self.assertEqual(sequence_distance(a, b), 0.)


if __name__ == '__main__':
    unittest.main()
