import argparse
import contextlib
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import active_learning as al
from save_training import SaveTrainer
from test_active_learning import clip


class SaveTrainingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.base = self.root / "base.pt"
        torch.save(dict(state_dict=al.SignModel(119, 2).state_dict(),
                        input_size=119, steps=48, labels=["HELLO", "HELP"],
                        preprocessing="shoulder_xy_masks_v1"), self.base)
        self.args = argparse.Namespace(
            base=self.base, store=self.root / "personal", features=self.root / "features",
            epochs=1, patience=1, lr=.0001, seed=42,
        )

    def populate(self):
        for s, split in enumerate(("train", "val")):
            folder = self.args.features / split
            folder.mkdir(parents=True)
            session = al.new_session(self.args.store, split, "tester")
            for i, label in enumerate(("HELLO", "HELP")):
                for j in range(3):
                    seed = s * 100 + i * 10 + j
                    np.savez(folder / f"{i}_{j}.npz", **clip(seed), gloss=label)
                    al.save_review(session, clip(seed + 1000), label, ["HELLO", "HELP"])

    def test_missing_data_is_explained_without_training(self):
        with patch("active_learning.train") as train:
            result = al.automatic_training(self.args)
        train.assert_not_called()
        self.assertEqual(result["status"], "waiting")
        self.assertIn("No training clips", result["message"])

    def test_passed_candidate_is_automatically_activated(self):
        self.populate()
        run = self.root / "candidate"
        run.mkdir()
        al.atomic_json(run / "report.json", {"promotion_allowed": True})
        with patch("active_learning.train", return_value=run), patch("active_learning.activate") as activate:
            result = al.automatic_training(self.args)
        activate.assert_called_once_with(self.args.store, run.name, self.base)
        self.assertEqual(result["status"], "activated")

    def test_failed_candidate_is_not_activated(self):
        self.populate()
        run = self.root / "candidate"
        run.mkdir()
        al.atomic_json(run / "report.json", {
            "promotion_allowed": False, "promotion_blockers": ["HELP recall regressed."]})
        with patch("active_learning.train", return_value=run), patch("active_learning.activate") as activate:
            result = al.automatic_training(self.args)
        activate.assert_not_called()
        self.assertEqual(result["status"], "not_improved")
        self.assertIn("HELP recall regressed.", result["details"])

    def test_repeated_saves_queue_one_followup_not_parallel_training(self):
        trainer = SaveTrainer(self.args.store, self.args.features, self.base)
        first, second = Mock(), Mock()
        first.poll.return_value = None
        second.poll.return_value = None
        with patch("save_training.subprocess.Popen", side_effect=[first, second]) as spawn:
            trainer.request()
            trainer.poll()
            trainer.request()
            trainer.request()
            trainer.poll()
            self.assertEqual(spawn.call_count, 1)
            al.atomic_json(trainer.result, {"message": "First run finished."})
            first.poll.return_value = 0
            with contextlib.redirect_stdout(StringIO()):
                trainer.poll()
            self.assertEqual(spawn.call_count, 2)
            self.assertFalse(trainer.pending)
            self.assertIs(trainer.process, second)
            al.atomic_json(trainer.result, {"message": "Second run finished."})
            second.poll.return_value = 0
            with contextlib.redirect_stdout(StringIO()):
                trainer.finish()
            self.assertIsNone(trainer.process)

    def test_actual_subprocess_finishes_after_camera_close(self):
        trainer = SaveTrainer(self.args.store, self.args.features, self.base)
        trainer.request()
        with contextlib.redirect_stdout(StringIO()):
            message = trainer.finish()
        self.assertIn("No training clips", message)
        self.assertEqual(json.loads(trainer.result.read_text())["status"], "waiting")
        self.assertIsNone(trainer.process)
        self.assertFalse((self.args.store / "active.json").exists())

    def test_child_crash_keeps_error_visible(self):
        trainer = SaveTrainer(self.args.store, self.args.features, self.base)
        child = Mock()
        child.poll.return_value = 1
        with patch("save_training.subprocess.Popen", return_value=child):
            trainer.request()
            trainer.poll()
            with contextlib.redirect_stdout(StringIO()):
                message = trainer.poll()
        self.assertIn("Training failed", message)
        self.assertIsNone(trainer.process)


if __name__ == "__main__":
    unittest.main()
