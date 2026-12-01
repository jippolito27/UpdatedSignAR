"""Keep camera capture responsive while saved corrections trigger training."""
import json
from pathlib import Path
import subprocess
import sys
import uuid

from active_learning import BASE, ROOT, STORE


class SaveTrainer:
    """One child at a time; saves during training queue one further pass."""

    def __init__(self, store=STORE, features=ROOT / "features", base=BASE):
        self.store, self.features, self.base = Path(store), Path(features), Path(base)
        self.process = None
        self.pending = False
        self.result = None
        self.message = "Auto-learning on: save a reviewed example to start."

    def request(self):
        self.pending = True
        self.message = ("Learning in background; new examples queued."
                        if self.process else "Saved. Preparing to learn...")

    def poll(self):
        if self.process is not None and self.process.poll() is not None:
            try:
                result = json.loads(self.result.read_text())
                self.message = result["message"]
                print(self.message, flush=True)
                for detail in result.get("details", []):
                    print("  " + detail, flush=True)
            except (OSError, ValueError, KeyError):
                self.message = f"Training failed. Examples saved; see {self.result.with_suffix('.log').name}"
                print(self.message, flush=True)
            self.process = None
        if self.process is None and self.pending:
            folder = self.store / "auto_jobs"
            folder.mkdir(parents=True, exist_ok=True)
            self.result = folder / f"{uuid.uuid4().hex}.json"
            command = [
                sys.executable, str(ROOT / "active_learning.py"),
                "--store", str(self.store.resolve()),
                "--features", str(self.features.resolve()),
                "--base", str(self.base.resolve()),
                "auto-train", "--result", str(self.result.resolve()),
            ]
            try:
                with self.result.with_suffix(".log").open("w") as log:
                    self.process = subprocess.Popen(
                        command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            except OSError as error:
                self.message = f"Could not start training; examples saved: {error}"
                print(self.message, flush=True)
            else:
                self.message = "Learning in background... You can keep recording."
            self.pending = False
        return self.message

    def finish(self):
        """Close the camera first, then finish every queued saved example."""
        if self.process is not None or self.pending:
            print("Camera closed. Finishing automatic learning; leave this terminal open.", flush=True)
        while self.process is not None or self.pending:
            self.poll()
            if self.process is not None:
                self.process.wait()
        return self.message
