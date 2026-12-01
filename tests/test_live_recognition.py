import unittest
from unittest.mock import patch
import numpy as np

from live_recognition import LiveRecognition
from prediction_server import LiveMessage
import test_recognition
from test_active_learning import clip


class LiveTrainingTests(unittest.TestCase):
    setUp = test_recognition.RecognitionTests.setUp
    save = test_recognition.RecognitionTests.save

    def test_accepted_personal_match_is_the_displayed_prediction(self):
        from recognition import Recognizer
        self.save(clip(), 'HELLO')
        recognizer = Recognizer(self.store, self.base)
        reader = LiveRecognition(recognizer)
        arrays = clip()
        # Accepted by the personal matcher, but outside the old second gate
        # (.06). The baseline confidently predicts the competing word HELP.
        with patch('recognition.sequence_distance', return_value=.10):
            for i in range(10):
                reader.update(i * .1, *(arrays[k][i] for k in
                              ('hands', 'hand_present', 'pose', 'pose_present')))
        self.assertTrue(recognizer.personal_match)
        self.assertFalse(recognizer.strong_personal_match)
        self.assertEqual(reader.word, 'HELLO')
        self.assertIn('Personal example match: HELLO', reader.detail)
        self.assertIn('Predicted: HELLO', reader.message())
        self.assertFalse(reader.history)
        # Once a personal match is no longer accepted, the flag cannot remain
        # set and allow an unrelated baseline result to skip stabilization.
        with patch('recognition.sequence_distance', return_value=1.):
            recognizer.predict(arrays)
        self.assertFalse(recognizer.personal_match)

    def test_moving_saved_gesture_with_idle_lead_in_reaches_live(self):
        from recognition import Recognizer
        from check_live_training import replay
        arrays = clip()
        # Smooth moving gesture with a hands-down countdown lead-in. Teaching
        # retains those frames, whereas the camera clears them from its window.
        for key in ('hands', 'pose'):
            arrays[key][:] = arrays[key][0]
        arrays['hands'][..., 0] += np.linspace(0, .3, 16)[:, None, None]
        arrays = {k: np.concatenate([v[:1].repeat(8, axis=0), v]) for k, v in arrays.items()}
        arrays['hand_present'][:8] = False
        running = Recognizer(self.store, self.base)
        self.save(arrays)
        self.assertEqual(replay(running, arrays), {'HELLO'})
        # Persistence: a newly opened live session sees the same correction.
        self.assertEqual(replay(Recognizer(self.store, self.base), arrays), {'HELLO'})

    def test_conflicting_moving_gestures_do_not_bypass_live_stability(self):
        from recognition import Recognizer
        from check_live_training import replay
        arrays = clip()
        self.save(arrays, 'HELLO')
        self.save(arrays, 'HELP')
        self.assertEqual(replay(Recognizer(self.store, self.base), arrays), set())

    def feed(self, reader, start):
        arrays = clip()
        for i in range(45):
            j = 0  # Hold a stable sign; random synthetic frames are not a repeated gesture.
            reader.update(start + i * .1, *(arrays[k][j] for k in
                          ('hands', 'hand_present', 'pose', 'pose_present')))

    def test_running_reader_uses_new_teaching_without_restart(self):
        from recognition import Recognizer
        reader = LiveRecognition(Recognizer(self.store, self.base))
        self.feed(reader, 0)
        self.assertEqual(reader.word, 'HELP')
        # Save with the same reviewed-data function used by the teaching UI.
        taught = clip()
        for key in taught:
            taught[key][:] = taught[key][0]
        self.save(taught)
        self.feed(reader, 5)
        self.assertEqual(reader.word, 'HELLO')
        self.assertIn('Training examples: 1', reader.training_status)
        arrays = clip()
        reader.update(10, arrays['hands'][0], arrays['hand_present'][0] & False,
                      arrays['pose'][0], True)
        self.assertEqual(reader.word, 'UNCERTAIN')
        self.assertFalse(reader.frames)

    def test_uncertainty_clears_previous_word(self):
        from recognition import Recognizer
        reader = LiveRecognition(Recognizer(self.store, self.base))
        self.feed(reader, 0)
        with patch.object(reader.recognizer, 'predict', return_value=('UNCERTAIN', 0., 'ambiguous')):
            self.feed(reader, 5)
        self.assertEqual(reader.word, 'UNCERTAIN')

    def test_server_expires_stale_predictions(self):
        state = LiveMessage()
        self.assertIn('UNCERTAIN', state.read())
        with patch('prediction_server.time.monotonic', return_value=10):
            state.publish('Predicted: HELLO')
            self.assertEqual(state.read(), 'Predicted: HELLO')
        with patch('prediction_server.time.monotonic', return_value=13):
            self.assertIn('UNCERTAIN', state.read())


if __name__ == '__main__':
    unittest.main()
