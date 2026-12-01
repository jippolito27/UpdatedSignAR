"""One signer lock and body-associated hands, shared by capture and imports.

This is geometric tracking, not biometric identity. Loss/ambiguity fails closed;
R explicitly releases the lock. Crossing/occlusion can still require a reset.
"""
import numpy as np


class SignerTracker:
    def __init__(self):
        self.reset()

    def reset(self, target=None):
        self.target = np.asarray(target if target is not None else [.5, .35])
        self.center = None
        self.scale = None
        self.status = 'Stand in the center; keep shoulders and wrists visible'

    def select(self, poses):
        candidates = []
        for points in poses:
            p = np.asarray([[x.x, x.y, x.z, x.visibility] for x in points], np.float32)
            if not np.isfinite(p).all() or min(p[11, 3], p[12, 3]) < .6:
                continue
            center = p[[11, 12], :2].mean(0)
            scale = float(np.linalg.norm(p[11, :2] - p[12, :2]))
            if scale < .04:
                continue
            reference = self.center if self.center is not None else self.target
            distance = float(np.linalg.norm(center - reference))
            if self.center is not None and (distance > max(.06, self.scale * .65)
                                            or not .55 < scale / self.scale < 1.8):
                continue
            candidates.append((distance, p, center, scale))
        candidates.sort(key=lambda item: item[0])
        if not candidates or (len(candidates) > 1 and candidates[1][0] - candidates[0][0] < .08):
            self.status = 'Signer lost or ambiguous; return to position or press R'
            return None
        _, p, self.center, self.scale = candidates[0]
        self.status = 'Signer locked; only associated hands used'
        return p

    def extract(self, frame, timestamp, hands, pose):
        import cv2
        import mediapipe as mp
        def image(bgr):
            return mp.Image(image_format=mp.ImageFormat.SRGB,
                            data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        result = pose.detect_for_video(image(frame), timestamp)
        pp = self.select(result.pose_landmarks)
        hp, hm = np.zeros((2, 21, 3), np.float32), np.zeros(2, bool)
        if pp is None:
            return hp, hm, np.zeros((33, 4), np.float32), False
        # Hands sign around the head, arms and torso; exclude legs from the
        # detector ROI so a full-body camera view still gives hands more pixels.
        upper_body = pp[:25]
        visible = upper_body[upper_body[:, 3] >= .5, :2]
        # Uncropped full frame is displayed; this ROI only directs the hand detector.
        padding = max(.12, self.scale * .8)
        low, high = np.clip(visible.min(0) - padding, 0, 1), np.clip(visible.max(0) + padding, 0, 1)
        height, width = frame.shape[:2]
        x0, y0 = (low * [width, height]).astype(int)
        x1, y1 = np.ceil(high * [width, height]).astype(int)
        if x1 <= x0 or y1 <= y0:
            return hp, hm, pp, True
        detected = hands.detect_for_video(image(frame[y0:y1, x0:x1]), timestamp)
        wrists = pp[[15, 16]]
        wrists = wrists[wrists[:, 3] >= .5, :2]
        best = [-1., -1.]
        for landmarks, categories in zip(detected.hand_landmarks, detected.handedness):
            if not categories or categories[0].category_name not in ('Left', 'Right') or not len(wrists):
                continue
            points = np.asarray([[p.x, p.y, p.z] for p in landmarks], np.float32)
            points[:, 0] = (points[:, 0] * (x1 - x0) + x0) / width
            points[:, 1] = (points[:, 1] * (y1 - y0) + y0) / height
            points[:, 2] *= (x1 - x0) / width
            own_distance = np.linalg.norm(wrists - points[0, :2], axis=1).min()
            if own_distance > max(.035, self.scale * .45):
                continue
            # Reject a hand closer to a different detected person's wrist.
            others = [np.array([p.x, p.y]) for body in result.pose_landmarks
                      for p in (body[15], body[16]) if p.visibility >= .5
                      and np.linalg.norm(np.array([(body[11].x + body[12].x) / 2,
                                                   (body[11].y + body[12].y) / 2]) - self.center) > .03]
            if others and min(np.linalg.norm(p - points[0, :2]) for p in others) <= own_distance + .015:
                continue
            category = categories[0]
            slot = 0 if category.category_name == 'Left' else 1
            if category.score > best[slot]:
                best[slot], hp[slot], hm[slot] = category.score, points, True
        return hp, hm, pp, True


def configure_camera(capture, width=1280, height=720):
    import cv2
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    # Backend may ignore this; no digital crop is applied by SignAR.
    capture.set(cv2.CAP_PROP_ZOOM, 0)
    print(f'Camera delivered {int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))}x'
          f'{int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))}. Step back for full-body framing.')


def draw_signer(frame, hands, hand_present, pose, pose_present):
    """Overlay only the accepted signer; pixels remain in their original framing."""
    import cv2
    preview = frame.copy()
    h, w = frame.shape[:2]
    def point(p):
        return int(p[0] * w), int(p[1] * h)
    if pose_present:
        for a, b in ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
                     (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28)):
            if min(pose[a, 3], pose[b, 3]) >= .5:
                cv2.line(preview, point(pose[a]), point(pose[b]), (40, 210, 240), 2)
    for hand, present in zip(hands, hand_present):
        if present:
            for start in (1, 5, 9, 13, 17):
                cv2.line(preview, point(hand[0]), point(hand[start]), (70, 240, 70), 2)
                for i in range(start, start + 3):
                    cv2.line(preview, point(hand[i]), point(hand[i + 1]), (70, 240, 70), 2)
            for p in hand:
                cv2.circle(preview, point(p), 3, (70, 240, 70), -1)
    return preview
