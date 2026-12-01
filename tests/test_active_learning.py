import argparse
import contextlib
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import active_learning as al


def clip(seed=0):
    rng = np.random.default_rng(seed)
    hands = rng.uniform(.2, .8, (16, 2, 21, 3)).astype(np.float32)
    pose = np.zeros((16, 33, 4), np.float32)
    pose[:, :, :2] = .5
    pose[:, :, 3] = 1
    pose[:, 11, 0], pose[:, 12, 0] = .3, .7
    return dict(hands=hands, hand_present=np.ones((16, 2), bool),
                pose=pose, pose_present=np.ones(16, bool))


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.labels = ["HELLO", "HELP"]
        torch.set_num_threads(1)

    def checkpoint(self):
        path = self.root / "base.pt"
        torch.save(dict(state_dict=al.SignModel(119, 2).state_dict(),
                        input_size=119, steps=48, labels=self.labels,
                        preprocessing="shoulder_xy_masks_v1"), path)
        return path

    def test_preprocessing_matches_original(self):
        path = self.root / "original.npz"
        np.savez(path, **clip(), gloss="HELLO")
        np.testing.assert_array_equal(al.prepare_video(path)[0], al.clip_features(clip(), "HELLO"))

    def test_invalid_tracking_rejected(self):
        arrays = clip()
        arrays["hand_present"][:] = False
        with self.assertRaisesRegex(ValueError, "No detected hands"):
            al.clip_features(arrays, "HELLO")
        arrays = clip()
        arrays["hands"][0, 0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Invalid hands"):
            al.clip_features(arrays, "HELLO")

    def test_review_saves_correction_and_prevents_repeat(self):
        folder = al.new_session(self.root, "train", "tester")
        path = al.save_review(folder, clip(), "HELP", self.labels, "HELLO", .9, "model")
        with np.load(path, allow_pickle=False) as d:
            self.assertEqual(str(d["gloss"]), "HELP")
            self.assertFalse(bool(d["correct"]))
            self.assertTrue(bool(d["reviewed"]))
        with self.assertRaisesRegex(ValueError, "already"):
            al.save_review(folder, clip(), "HELP", self.labels)

    def test_duplicate_across_splits_rejected(self):
        rows = []
        for split in ("train", "val"):
            folder = al.new_session(self.root, split, "tester")
            rows.append((al.save_review(folder, clip(), "HELLO", self.labels), "personal"))
        with self.assertRaisesRegex(ValueError, "split leakage"):
            al.load_data(rows, self.labels, {})

    def test_changed_session_split_rejected(self):
        folder = al.new_session(self.root, "train", "tester")
        path = al.save_review(folder, clip(), "HELLO", self.labels)
        meta = json.loads((folder / "session.json").read_text())
        meta["split"] = "val"
        al.atomic_json(folder / "session.json", meta)
        with self.assertRaisesRegex(ValueError, "changed session split"):
            al.load_data([(path, "personal")], self.labels, {})

    def test_metrics_include_errors_and_abstention(self):
        logits = torch.tensor([[4., 0.], [4., 0.], [0., 0.]])
        result = al.metrics(logits, torch.tensor([0, 1, 1]), self.labels)
        self.assertEqual(result["confusion_matrix"], [[1, 0], [2, 0]])
        self.assertAlmostEqual(result["accepted_accuracy"], .5)
        self.assertAlmostEqual(result["coverage"], 2 / 3, places=6)

    def test_gate_blocks_regression_and_missing_classes(self):
        good = al.metrics(torch.tensor([[5., 0.], [0., 5.]]),
                          torch.tensor([0, 1]), self.labels)
        bad = al.metrics(torch.tensor([[5., 0.], [5., 0.]]),
                         torch.tensor([0, 1]), self.labels)
        reasons = al.promotion_reasons({"original": good, "personal": good},
                                       {"original": good, "personal": bad})
        self.assertTrue(any("recall regressed" in r for r in reasons))
        self.assertTrue(any("at least 3" in r for r in reasons))

    def test_real_checkpoint_loads(self):
        model, cp = al.load_model(al.BASE)
        with torch.inference_mode():
            output = model(torch.from_numpy(al.clip_features(clip(), "HELLO", cp["preprocessing"]))[None])
        self.assertEqual(output.shape, (1, len(cp["labels"])))
        self.assertTrue(torch.isfinite(output).all())

    def test_training_smoke_keeps_test_unread_and_base_intact(self):
        base = self.checkpoint()
        original_hash = al.digest(base)
        feature_root, store = self.root / "features", self.root / "personal"
        for s, split in enumerate(("train", "val")):
            (feature_root / split).mkdir(parents=True)
            session = al.new_session(store, split, "tester")
            for i, label in enumerate(self.labels):
                np.savez(feature_root / split / f"{i}.npz", **clip(s * 10 + i), gloss=label)
                al.save_review(session, clip(s * 10 + i + 100), label, self.labels)
        (feature_root / "test").mkdir()
        (feature_root / "test" / "must_not_read.npz").write_bytes(b"deliberately invalid")
        args = argparse.Namespace(base=base, store=store, features=feature_root,
                                  epochs=2, patience=2, lr=.0001, seed=42)
        with contextlib.redirect_stdout(StringIO()):
            run = al.train(args)
        report = json.loads((run / "report.json").read_text())
        self.assertEqual(len(report["history"]), 2)
        self.assertFalse(report["promotion_allowed"])
        self.assertEqual(al.digest(base), original_hash)
        self.assertFalse((store / "active.json").exists())
        al.load_model(run / "model.pt")
        with self.assertRaisesRegex(ValueError, "validation gate"):
            al.activate(store, run.name, base)

    def test_activation_checks_integrity_and_preserves_base(self):
        base = self.checkpoint()
        run = self.root / "runs" / "candidate"
        run.mkdir(parents=True)
        (run / "model.pt").write_bytes(base.read_bytes())
        y = torch.tensor([0, 0, 0, 1, 1, 1])
        old = al.metrics(torch.tensor([[1., 0.]] * 3 + [[0., 1.]] * 3), y, self.labels)
        new = al.metrics(torch.tensor([[4., 0.]] * 3 + [[0., 4.]] * 3), y, self.labels)
        al.atomic_json(run / "report.json", dict(
            before={"original": old, "personal": old}, after={"original": new, "personal": new},
            parent_sha256=al.digest(base), model_sha256=al.digest(run / "model.pt"),
            train_manifest=[], val_manifest=[]))
        with contextlib.redirect_stdout(StringIO()):
            al.activate(self.root, "candidate", base)
        self.assertEqual(al.active_path(self.root, base), run / "model.pt")
        with (run / "model.pt").open("ab") as f:
            f.write(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            al.active_path(self.root, base)

class AdaptiveTrainingTests(unittest.TestCase):
    def test_hard_examples_receive_more_weight_without_changing_group_mass(self):
        class Fixed(torch.nn.Module):
            def forward(self, x):
                return x
        # First two belong to the same source/class: second is a confident error.
        x = torch.tensor([[5., 0.], [0., 5.], [0., 5.], [5., 0.]])
        y = torch.tensor([0, 0, 1, 0])
        domains = np.array(['original', 'original', 'original', 'personal'])
        w = al.hard_example_weights(Fixed(), x, y, domains).numpy()
        self.assertGreater(w[1], w[0] * 2)
        self.assertAlmostEqual(w[:2].sum(), .5)
        self.assertAlmostEqual(w[2], .5)
        self.assertAlmostEqual(w[3], 1.)

    def test_augmentation_keeps_masks_geometry_and_motion_aligned(self):
        arrays = clip()
        # Same physical point must transform identically in hand and pose arrays.
        arrays['pose'][:, 0, :2] = arrays['hands'][:, 0, 0, :2]
        arrays['hand_present'][4:8, 1] = False
        arrays['hands'][4:8, 1] = 0
        original = {k: v.copy() for k, v in arrays.items()}
        augmented = al.augment_clip(arrays, np.random.default_rng(12))
        np.testing.assert_allclose(augmented['hands'][:, 0, 0, :2],
                                   augmented['pose'][:, 0, :2])
        self.assertTrue((augmented['hands'][~augmented['hand_present']] == 0).all())
        for key in arrays:
            np.testing.assert_array_equal(arrays[key], original[key])
        features = al.clip_features(augmented, 'HELLO', 'wrist_shape_motion_v2')
        valid = features[:, 311:] > .5
        expected = np.zeros((48, 106), dtype=np.float32)
        expected[1:] = np.diff(features[:, :106], axis=0)
        expected[~valid] = 0
        np.testing.assert_array_equal(features[:, 205:311], expected)


if __name__ == "__main__":
    unittest.main()
