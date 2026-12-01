"""Replay reviewed training recordings through the same reader used by the camera."""
import argparse
import numpy as np
import torch

from active_learning import KINDS, records
from live_recognition import LiveRecognition
from recognition import Recognizer


def replay(recognizer, arrays, seconds=3., window=3.):
    reader = LiveRecognition(recognizer, window=window)
    n = len(arrays['hands'])
    outputs = set()
    # Include a short final pose hold to exercise the prediction interval.
    step = seconds / (n - 1)
    for i in range(n + max(1, round(.5 / step))):
        j = min(i, n - 1)
        reader.update(i * step, *(arrays[key][j] for key in KINDS))
        if reader.word != 'UNCERTAIN':
            outputs.add(reader.word)
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=3., help='Duration assumed for older clips without timing metadata.')
    parser.add_argument('--window', type=float, default=3.)
    args = parser.parse_args()
    if not .5 <= args.seconds <= 10 or not .5 <= args.window <= 10:
        parser.error('seconds and window must be between 0.5 and 10')
    torch.set_num_threads(1)
    recognizer = Recognizer()
    rows = records(recognizer.store / '_no_original_features', recognizer.store, 'train')
    passed = 0
    for path, _ in rows:
        with np.load(path, allow_pickle=False) as data:
            arrays = {key: data[key] for key in KINDS}
            label = str(data['gloss'])
            seconds = float(data['recording_seconds']) if 'recording_seconds' in data else args.seconds
        outputs = replay(recognizer, arrays, seconds, args.window)
        ok = outputs == {label}
        passed += int(ok)
        print(f'{"PASS" if ok else "FAIL"} {label}: {", ".join(sorted(outputs)) or "UNCERTAIN"} ({path.name[:12]})')
    print(f'{passed}/{len(rows)} saved recordings passed live replay. This is a replay check, not unseen-camera accuracy.')
    raise SystemExit(0 if rows and passed == len(rows) else 1)


if __name__ == '__main__':
    main()
