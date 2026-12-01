"""Live rolling-window SignAR prototype. Run beside the existing training scripts.
No video/feature files are written. Predictions clear when hands disappear or recognition becomes uncertain. R clears history and word; Q exits.
Scores and example-match distances are heuristics, not calibrated accuracy.
"""
import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "trained_models"))

def load_models(checkpoint=None):
    from recognition import Recognizer
    return Recognizer(checkpoint=checkpoint)


def extract_frame(frame, timestamp, hands, pose, tracker=None):
    from signer_tracking import SignerTracker
    return (tracker or SignerTracker()).extract(frame, timestamp, hands, pose)


def main(argv=None, on_update=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--window', '--seconds', type=float, default=3.0)
    parser.add_argument('--interval', type=float, default=0.25)
    parser.add_argument('--threshold', type=float, default=0.75)
    parser.add_argument('--checkpoint', type=Path, help='Use one specific checkpoint; otherwise use the activated personal model, or the default model plus reviewed examples.')
    args = parser.parse_args(argv)
    if not 0.5 <= args.window <= 10 or args.interval < 0.05 or not 0 <= args.threshold <= 1:
        parser.error('window: 0.5–10; interval: >=0.05; threshold: 0–1')
    from signer_tracking import SignerTracker, configure_camera, draw_signer
    tracker = SignerTracker()
    loaded = load_models(args.checkpoint)
    from live_recognition import LiveRecognition
    reader = LiveRecognition(loaded, args.window, args.interval, args.threshold)
    started = time.monotonic()
    previous_timestamp = -1
    print(reader.training_status)
    print('Live camera recognition; no recording step. Training updates reload every second.')
    print('Click the camera window. Q: quit; R: clear rolling window.')
    print('Scores are not accuracy. This model has no idle/unknown training class.')
    with ExitStack() as stack:
        hands = stack.enter_context(vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(ROOT / 'models/hand_landmarker.task'),
                                                delegate=python.BaseOptions.Delegate.CPU),
                running_mode=vision.RunningMode.VIDEO, num_hands=4)))
        pose = stack.enter_context(vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(ROOT / 'models/pose_landmarker.task'),
                                                delegate=python.BaseOptions.Delegate.CPU),
                running_mode=vision.RunningMode.VIDEO, num_poses=4)))
        capture = cv2.VideoCapture(args.camera)
        stack.callback(cv2.destroyAllWindows)
        stack.callback(capture.release)
        if not capture.isOpened():
            raise RuntimeError('Camera unavailable. Allow camera access or try --camera 1.')
        configure_camera(capture)
        cv2.namedWindow('SignAR live', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('SignAR live', 960, 675)
        frame_size = [1, 1]
        def select_signer(event, x, y, flags, param):
            w, h = frame_size
            if event == cv2.EVENT_LBUTTONDOWN and 0 <= y < h and 0 <= x < w:
                tracker.reset((1 - x / w, y / h))
                reader.reset('Signer selection changed')
        cv2.setMouseCallback('SignAR live', select_signer)
        while True:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError('Camera stopped returning frames.')
            frame_size[:] = [frame.shape[1], frame.shape[0]]
            now = time.monotonic()
            timestamp = max(previous_timestamp + 1, round((now - started) * 1000))
            previous_timestamp = timestamp
            hp, hm, pp, pm = extract_frame(frame, timestamp, hands, pose, tracker)
            try:
                reader.update(now, hp, hm, pp, pm)
            except (OSError, ValueError, RuntimeError, KeyError) as error:
                reader.reset(f'Training update unavailable: {error}')
            if on_update:
                on_update(reader.message())
            preview = cv2.flip(draw_signer(frame, hp, hm, pp, pm), 1)  # Unmirrored inference.
            lines = [f'Live prediction: {reader.word} | score {reader.score:.0%}',
                     tracker.status, reader.status + ' | ' + reader.detail,
                     'Click signer to select. Q: quit | R: center reset',
                     reader.training_status,
                     f'Window: {args.window:.1f}s | frames: {len(reader.frames)}']
            panel = np.full((180, preview.shape[1], 3), 20, np.uint8)
            for i, line in enumerate(lines):
                cv2.putText(panel, line, (10, 25 + i * 27), cv2.FONT_HERSHEY_SIMPLEX,
                            0.48, (240, 240, 240), 1, cv2.LINE_AA)
            cv2.imshow('SignAR live', np.concatenate([preview, panel], axis=0))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27) or cv2.getWindowProperty('SignAR live', cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord('r'):
                tracker.reset()
                reader.reset()



if __name__ == '__main__':
    main()
