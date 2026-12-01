"""Camera-independent rolling recognition shared by the webcam and Unity server."""
from collections import deque

import numpy as np


class LiveRecognition:
    def __init__(self, recognizer, window=3.0, interval=.25, threshold=.75):
        self.recognizer = recognizer
        self.duration, self.interval, self.threshold = window, interval, threshold
        self.frames = deque(maxlen=1000)
        self.history = deque(maxlen=3)
        self.last_prediction = float('-inf')
        self.last_refresh = float('-inf')
        self.reset()

    def reset(self, status='Warming up...'):
        self.frames.clear()
        self.history.clear()
        self.word, self.score, self.detail = 'UNCERTAIN', 0., ''
        self.status = status

    def update(self, now, hands, hand_present, pose, pose_present):
        if now - self.last_refresh >= 1:
            self.last_refresh = now
            if self.recognizer.refresh():
                self.reset('Training update loaded; warming up...')
        if not hand_present.any():
            self.reset('No hands visible')
            return
        self.frames.append((now, hands, hand_present, pose, pose_present))
        while self.frames and self.frames[0][0] < now - self.duration:
            self.frames.popleft()
        if len(self.frames) < 10:
            return
        if now - self.last_prediction < self.interval:
            return
        self.last_prediction = now
        arrays = dict(hands=np.stack([x[1] for x in self.frames]),
                      hand_present=np.stack([x[2] for x in self.frames]),
                      pose=np.stack([x[3] for x in self.frames]),
                      pose_present=np.asarray([x[4] for x in self.frames], bool))
        try:
            word, score, self.detail = self.recognizer.predict(arrays, refresh=False)
        except ValueError as error:
            self.reset(str(error))
            return
        # A complete taught gesture may match only briefly as it passes through
        # the window. Do not require three shifted copies of that same gesture.
        if (getattr(self.recognizer, 'personal_match', False)
                and word != 'UNCERTAIN' and score >= self.threshold):
            self.word, self.score = word, score
            self.status = 'Recognized saved training example'
            self.history.clear()
            return
        if now - self.frames[0][0] < self.duration * .8:
            self.word, self.score = 'UNCERTAIN', 0.
            self.status = 'Collecting complete gesture'
            return
        if word != 'UNCERTAIN' and score >= self.threshold:
            self.history.append(word)
        else:
            self.history.clear()
        if len(self.history) == 3 and len(set(self.history)) == 1:
            self.word, self.score = word, score
            self.status = 'Consistent live prediction'
        else:
            self.word, self.score = 'UNCERTAIN', 0.
            self.status = 'Waiting for consistent predictions'

    @property
    def training_status(self):
        return (f'Model: {self.recognizer.model_hash[:8]} | '
                f'Training examples: {len(self.recognizer.templates)}')

    def message(self):
        return (f'LIVE CAMERA\nPredicted: {self.word}\n'
                f'Recognition score: {self.score:.1%}\n{self.status}\n'
                f'{self.detail}\n{self.training_status}')
