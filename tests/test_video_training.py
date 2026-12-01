import argparse
import contextlib
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
import torch

import active_learning as al
from import_videos import import_rows
from test_active_learning import clip


class VideoTrainingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        torch.set_num_threads(1)

    def test_v2_file_and_memory_features_match(self):
        path = self.root / "clip.npz"
        np.savez(path, **clip(), gloss="HELLO")
        expected, _ = al.prepare_v2(path)
        actual = al.clip_features(clip(), "HELLO", "wrist_shape_motion_v2")
        np.testing.assert_array_equal(expected, actual)
        self.assertEqual(actual.shape, (48, 417))

    def test_import_training_without_original_or_validation_updates_classifier(self):
        store = self.root / "store"
        video = self.root / "hello.mp4"
        video.write_bytes(b"video fixture; decoding mocked")
        extractor = Mock(return_value=clip())
        row = dict(video=str(video), label="HELLO", split="train", signer="tester")
        with contextlib.redirect_stdout(StringIO()):
            results = import_rows([row], store, extractor=extractor)
        self.assertEqual(results[0]["status"], "saved")
        args = argparse.Namespace(store=store, base=al.BASE, features=self.root / "missing",
                                  epochs=2, patience=2, lr=.001, seed=42)
        with contextlib.redirect_stdout(StringIO()):
            result = al.automatic_training(args)
        self.assertEqual(result["status"], "not_improved")
        run = next((store / "runs").iterdir())
        report = json.loads((run / "report.json").read_text())
        self.assertEqual(report["training_mode"], "classifier_only")
        self.assertEqual(len(report["history"]), 2)
        self.assertFalse(report["promotion_allowed"])
        self.assertFalse((store / "active.json").exists())
        _, original = al.load_model(al.BASE)
        _, trained = al.load_model(run / "model.pt")
        self.assertTrue(torch.equal(original["state_dict"]["layers.0.weight"],
                                    trained["state_dict"]["layers.0.weight"]))
        self.assertFalse(torch.equal(original["state_dict"]["layers.8.weight"],
                                     trained["state_dict"]["layers.8.weight"]))
        # Reimport, including a split change, must not decode or save the same video.
        with contextlib.redirect_stdout(StringIO()):
            duplicate = import_rows([dict(row, split="val")], store, extractor=extractor)
        self.assertEqual(duplicate[0]["status"], "rejected")
        self.assertIn("already imported", duplicate[0]["error"])
        self.assertEqual(extractor.call_count, 1)

    def test_bad_label_or_tracking_never_enters_training(self):
        video = self.root / "clip.mp4"
        video.write_bytes(b"fixture")
        arrays = clip()
        arrays["hand_present"][:] = False
        extractor = Mock(return_value=arrays)
        row = dict(video=str(video), label="NOT_A_SIGN", split="train", signer="tester")
        with contextlib.redirect_stdout(StringIO()):
            result = import_rows([row, dict(row, label="HELLO")], self.root, extractor=extractor)
        self.assertTrue(all(item["status"] == "rejected" for item in result))
        self.assertEqual(len(list((self.root / "sessions").glob("*/*.npz"))), 0)


if __name__ == "__main__":
    unittest.main()
