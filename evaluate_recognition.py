"""Compare the actual personal recognizer with the base model on held-out clips."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json

import numpy as np

from active_learning import BASE, STORE, KINDS, atomic_json, raw_digest, records
from recognition import Recognizer


def compare(split='test'):
    baseline = Recognizer(checkpoint=BASE)
    personal = Recognizer()
    # Exact copies of teaching data must not count as independent evidence.
    seen = set()
    for path, _ in records(STORE / '_no_original_features', STORE, 'train'):
        with np.load(path, allow_pickle=False) as data:
            seen.add(raw_digest({key: data[key] for key in KINDS}))
    counts, before, after = Counter(), Counter(), Counter()
    details = []
    for path, _ in records(STORE / '_no_original_features', STORE, split):
        with np.load(path, allow_pickle=False) as data:
            arrays = {key: data[key] for key in KINDS}
            actual = str(data['gloss'].item())
        fingerprint = raw_digest(arrays)
        if fingerprint in seen:
            raise ValueError(f'Duplicate teaching/evaluation clip: {path}')
        seen.add(fingerprint)
        old = baseline.predict(arrays, refresh=False)[0]
        new = personal.predict(arrays, refresh=False)[0]
        counts[actual] += 1
        before[actual] += old == actual
        after[actual] += new == actual
        details.append(dict(path=str(path), actual=actual, baseline=old, personal=new))
    if not counts:
        raise ValueError(f'No personal {split} clips. Collect a separate session with teach_signar.py --split {split} --signer me.')
    total = sum(counts.values())
    return dict(split=split, count=total, baseline_accuracy=sum(before.values()) / total,
                personal_accuracy=sum(after.values()) / total,
                baseline_sha256=baseline.model_hash, personal_sha256=personal.model_hash,
                training_examples=len(personal.templates),
                note='Held-out clip accuracy, not continuous-camera accuracy. UNCERTAIN counts as incorrect. No training or activation performed.',
                per_label={label: dict(count=counts[label], baseline_correct=before[label],
                                       personal_correct=after[label]) for label in counts},
                predictions=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('val', 'test'), default='test')
    args = parser.parse_args()
    report = compare(args.split)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    path = STORE / 'evaluations' / f'live_recognizer_{args.split}_{stamp}.json'
    atomic_json(path, report)
    print(json.dumps({k: v for k, v in report.items() if k != 'predictions'}, indent=2))
    print('Report:', path)


if __name__ == '__main__':
    main()
