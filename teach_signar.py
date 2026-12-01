"""Record complete signs, review the prediction, and explicitly save corrections."""
import argparse
from contextlib import ExitStack
import time

import numpy as np

from active_learning import (
    ROOT, STORE, BASE, active_path, clip_features,
    new_session, save_review,
)
from save_training import SaveTrainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True,
                        help="train teaches saved signs immediately; val/test only measure recognition.")
    parser.add_argument("--signer", required=True, help="A stable nickname, not a full name.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument("--no-auto-train", action="store_true",
                        help="Only collect examples; do not retrain automatically after saving.")
    parser.add_argument("--landmarks-only", action="store_true", help="Do not retain reviewed full-frame camera video.")
    args = parser.parse_args()
    if not 0.5 <= args.seconds <= 10:
        parser.error("--seconds must be between 0.5 and 10.")
    assets = [ROOT / "models" / name for name in ("hand_landmarker.task", "pose_landmarker.task")]
    for path in assets:
        if not path.exists():
            parser.exit(1, f"Missing {path}. Restore your MediaPipe model assets before recording.\n")
    # Keep --help usable without camera packages.
    import cv2
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    from live_signar import extract_frame
    from signer_tracking import SignerTracker, configure_camera, draw_signer
    tracker = SignerTracker()

    from recognition import Recognizer
    recognizer = Recognizer()
    checkpoint = active_path(STORE, BASE)
    labels = recognizer.labels
    folder = new_session(STORE, args.split, args.signer)
    trainer = SaveTrainer() if args.split != "test" and not args.no_auto_train else None
    selected, saved = 0, 0
    state, status = "idle", "Keep hands, face and shoulders visible."
    deadline, started, previous = 0.0, time.monotonic(), -1
    frames, pending, predicted, score = [], None, None, None
    video_frames, video_times = [], []
    print(f"Session: {folder.name} | split: {args.split} | checkpoint: {checkpoint}")
    print("A/D: actual sign. SPACE: record. Review: C confirms prediction, S saves selected actual sign, X discards.")
    print("Reviewed full-frame video and landmarks are saved locally." if not args.landmarks_only else "Only landmarks are saved.")
    if args.split != "train":
        print("This is an evaluation session: these recordings DO NOT teach signs. Use --split train to teach.")
    else:
        print("Reviewed saves immediately become personal matching examples in camera readers.")
    if trainer:
        print("Saving triggers automatic learning. Validated updates are picked up automatically by live readers.")
    with ExitStack() as stack:
        # Registered first so camera resources close before waiting for training.
        if trainer:
            stack.callback(trainer.finish)
        hands = stack.enter_context(vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(assets[0])),
                running_mode=vision.RunningMode.VIDEO, num_hands=4)))
        pose = stack.enter_context(vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(assets[1])),
                running_mode=vision.RunningMode.VIDEO, num_poses=4)))
        capture = cv2.VideoCapture(args.camera)
        stack.callback(cv2.destroyAllWindows)
        stack.callback(capture.release)
        if not capture.isOpened():
            raise RuntimeError("Camera unavailable. Allow camera access or try --camera 1.")
        configure_camera(capture)
        cv2.namedWindow("Teach SignAR", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Teach SignAR", 960, 720)
        frame_size = [1, 1]
        def select_signer(event, x, y, flags, param):
            w, h = frame_size
            if state == "idle" and event == cv2.EVENT_LBUTTONDOWN and 0 <= y < h and 0 <= x < w:
                tracker.reset((1 - x / w, y / h))
        cv2.setMouseCallback("Teach SignAR", select_signer)
        while True:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("Camera stopped returning frames.")
            frame_size[:] = [frame.shape[1], frame.shape[0]]
            now = time.monotonic()
            training_status = trainer.poll() if trainer else "Auto-learning off for this session."
            if state == "countdown" and now >= deadline:
                state, frames, deadline = "recording", [], now + args.seconds
                recording_started = now
                video_frames, video_times = [], []
            if state == "recording":
                if not args.landmarks_only:
                    video_frames.append(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])[1])
                    video_times.append(now)
                timestamp = max(previous + 1, round((now - started) * 1000))
                previous = timestamp
                tracked = extract_frame(frame, timestamp, hands, pose, tracker)
                frames.append(tracked)
                if now >= deadline:
                    recording_seconds = now - recording_started
                    pending = dict(zip(("hands", "hand_present", "pose", "pose_present"),
                                       (np.asarray(v) for v in zip(*frames))))
                    frames = []
                    try:
                        clip_features(pending, labels[selected], recognizer.cp["preprocessing"])
                        rate = pending["hand_present"].any(axis=1).mean()
                        if rate < 0.5:
                            raise ValueError("Hands visible in fewer than half the frames; record again.")
                        # Blind validation/test collection avoids showing guesses before labeling.
                        predicted, score = None, None
                        if args.split == "train":
                            word, score, detail = recognizer.predict(pending)
                            predicted = word if word != 'UNCERTAIN' else None
                            status = detail
                        else:
                            status = "Blind review: select the sign you actually performed, then S."
                        state = "review"
                    except ValueError as error:
                        state, pending, status = "idle", None, str(error)
            preview = cv2.flip(draw_signer(frame, *tracked) if state == "recording" else frame, 1)
            lines = [f"Label to save (A/D): {labels[selected]} | {args.split} | saved: {saved}",
                     "A/D: select sign | Click signer when idle | R: reset | Q: quit"]
            if state == "countdown":
                lines.append(f"Get ready: {max(0, deadline - now):.1f}s")
            elif state == "recording":
                lines.append(f"SIGN NOW: {max(0, deadline - now):.1f}s")
            elif state == "review":
                if args.split == 'train':
                    lines.append(f"Prediction: {predicted or 'UNCERTAIN'}")
                lines += [status, f"S: save as {labels[selected]} | X: discard"]
                if predicted is not None:
                    lines += [f"C: confirm and save as {predicted} | A/D: change save label"]
            else:
                lines += [status, "SPACE: record one complete sign"]
            lines.extend([tracker.status, training_status])
            panel = np.full((30 + 28 * len(lines), preview.shape[1], 3), 20, np.uint8)
            for i, line in enumerate(lines):
                cv2.putText(panel, line, (10, 27 + i * 28), cv2.FONT_HERSHEY_SIMPLEX,
                            0.52, (245, 245, 245), 1, cv2.LINE_AA)
            cv2.imshow("Teach SignAR", np.concatenate([preview, panel], axis=0))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty("Teach SignAR", cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r") and state == "idle":
                tracker.reset()
            if state in ("idle", "review") and key in (ord("a"), ord("d")):
                selected = (selected + (1 if key == ord("d") else -1)) % len(labels)
            elif state == "idle" and key == 32:
                state, deadline = "countdown", time.monotonic() + 2
            elif state == "review":
                if key == ord("x"):
                    video_frames, video_times = [], []
                    state, pending, status = "idle", None, "Discarded. SPACE to try again."
                elif key == ord("s") or (key == ord("c") and predicted is not None):
                    actual = predicted if key == ord("c") else labels[selected]
                    path = save_review(folder, pending, actual, labels, predicted, score,
                                       recognizer.model_hash, recording_seconds=recording_seconds)
                    recognizer.refresh()
                    if video_frames:
                        fps = (len(video_times) - 1) / max(video_times[-1] - video_times[0], .01)
                        video_path = path.with_suffix(".mp4")
                        h, w = cv2.imdecode(video_frames[0], cv2.IMREAD_COLOR).shape[:2]
                        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                        if not writer.isOpened():
                            print("Video encoder unavailable; reviewed landmarks were saved.")
                        else:
                            try:
                                for video_frame in video_frames:
                                    writer.write(cv2.imdecode(video_frame, cv2.IMREAD_COLOR))
                            finally:
                                writer.release()
                        video_frames, video_times = [], []
                    saved += 1
                    if trainer:
                        trainer.request()
                    print(f"Saved {actual}; predicted={predicted}; {path.name}")
                    availability = (f'Live matching ready: {len(recognizer.templates)} examples.'
                                    if args.split == 'train' else 'Evaluation only; does not teach live mode.')
                    state, pending, status = "idle", None, f"Saved as {actual}. {availability}"
    print(f"Saved {saved} reviewed clips to {folder}")


if __name__ == "__main__":
    main()
