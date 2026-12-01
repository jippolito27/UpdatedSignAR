"""Shared personal recognition for camera tools; test/validation clips never teach it."""
import json
from pathlib import Path
import numpy as np
import torch

from active_learning import (BASE, STORE, KINDS, active_path, clip_features,
                             digest, load_model, records)


def personal_features(arrays, label='LIVE'):
    """Use the visible gesture in both teaching and rolling camera windows."""
    visible = np.flatnonzero(np.asarray(arrays['hand_present']).any(axis=1))
    if len(visible):
        start, end = int(visible[0]), int(visible[-1]) + 1
        if end - start >= 10:
            arrays = {key: arrays[key][start:end] for key in KINDS}
    return clip_features(arrays, label, 'wrist_shape_motion_v2')


def sequence_distance(a, b):
    """Banded DTW on body-relative position, finger shape and visibility.

    Align different signing speeds without reversing motion or hand identity.
    Depth is excluded consistently with the saved checkpoint preprocessing.
    """
    position = np.mean((a[:, None, :84] - b[None, :, :84]) ** 2, axis=2)
    shape = np.mean((a[:, None, 119:203] - b[None, :, 119:203]) ** 2, axis=2)
    masks = np.mean((a[:, None, 106:108] - b[None, :, 106:108]) ** 2, axis=2)
    cost = .55 * position + .35 * shape + .10 * masks
    n, m = cost.shape
    dp = np.full((n + 1, m + 1), np.inf)
    dp[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(max(1, i - 12), min(m, i + 12) + 1):
            dp[i, j] = cost[i - 1, j - 1] + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(np.sqrt(dp[n, m] / max(n, m)))


class Recognizer:
    def __init__(self, store=STORE, base=BASE, checkpoint=None):
        self.store, self.base = Path(store), Path(base)
        self.pinned = Path(checkpoint) if checkpoint is not None else None
        self.revision = None
        self.sample_revision = None
        self.templates = []
        self.refresh()

    def refresh(self):
        path = self.pinned or active_path(self.store, self.base)
        revision = (str(path), path.stat().st_mtime_ns, path.stat().st_size)
        changed = revision != self.revision
        if changed:
            model, cp = load_model(path)
            if self.revision is not None and cp['labels'] != self.labels:
                raise ValueError('Updated model vocabulary differs from current reader.')
            self.model, self.cp, self.labels = model, cp, cp['labels']
            self.model_hash = digest(path)
            self.revision = revision
        # A pinned checkpoint is a reproducible model-only comparison.
        rows = [] if self.pinned else records(self.store / '_no_original_features', self.store, 'train')
        signature = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p, _ in rows)
        if signature != self.sample_revision:
            templates = []
            for path, _ in rows:
                with np.load(path, allow_pickle=False) as data:
                    meta = json.loads((path.parent / 'session.json').read_text())
                    if (not bool(data['reviewed'].item()) or str(data['split'].item()) != 'train'
                            or str(data['session'].item()) != meta['id']):
                        raise ValueError(f'Invalid reviewed training example: {path}')
                    label = str(data['gloss'].item())
                    if label not in self.labels:
                        raise ValueError(f'Unknown training label: {label}')
                    arrays = {key: data[key] for key in KINDS}
                templates.append((label, personal_features(arrays, label)))
            self.templates, self.sample_revision = templates, signature
            changed = True
        return changed

    def predict(self, arrays, refresh=True):
        self.personal_match = False
        self.strong_personal_match = False
        if refresh:
            self.refresh()
        features = clip_features(arrays, 'LIVE', self.cp['preprocessing'])
        if np.asarray(arrays['hand_present']).any(axis=1).mean() < .5:
            raise ValueError('Hands visible in fewer than half the frames; record again.')
        with torch.inference_mode():
            scores = self.model(torch.from_numpy(features)[None]).softmax(1)[0].numpy()
        order = np.argsort(-scores)
        top = int(order[0])
        score = float(scores[top])
        margin = score - float(scores[order[1]]) if len(order) > 1 else score
        word = self.labels[top] if score >= .8 and margin >= .15 else 'UNCERTAIN'
        detail = 'Model: ' + ' | '.join(f'{self.labels[i]} {scores[i]:.0%}' for i in order[:3])
        if self.templates:
            personal = personal_features(arrays)
            distances = {}
            for label, template in self.templates:
                distances[label] = min(distances.get(label, float('inf')), sequence_distance(personal, template))
            ranked = sorted(distances, key=distances.get)
            best = distances[ranked[0]]
            runner_up = distances[ranked[1]] if len(ranked) > 1 else float('inf')
            # Absolute radius prevents a one-label library matching everything;
            # a competing-label margin rejects ambiguous/conflicting examples.
            separation = (runner_up - best) / max(runner_up, 1e-8) if np.isfinite(runner_up) else 1.
            if best <= .18 and separation >= .20:
                word = ranked[0]
                score = float(max(.8, 1 - best))
                detail = f'Personal example match: {word} | distance {best:.3f} (not a probability)'
                self.personal_match = True
                self.strong_personal_match = best <= .06 and separation >= .35
            elif best <= .18:
                word, score = 'UNCERTAIN', 0.
                detail = 'Conflicting personal examples; record a clearer sign.'
        return word, score, detail
