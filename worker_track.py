"""Detect the person in the ladder zone and measure motion relative to the scene."""

from collections import deque
import hashlib
from pathlib import Path

import cv2
import numpy as np


class WorkerDetector:
    def __init__(self):
        path = (
            Path(__file__).with_name("models") / "object_detection_yolox_2022nov.onnx"
        )
        expected = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise OSError(
                "Person detector failed its checksum. Restore the bundled ONNX file."
            )
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.size = 448
        grids = []
        strides = []
        for stride in (8, 16, 32):
            n = self.size // stride
            y, x = np.mgrid[:n, :n]
            grids.append(np.stack((x, y), axis=-1).reshape(-1, 2))
            strides.extend([stride] * (n * n))
        self.grid = np.concatenate(grids)
        self.stride = np.float32(strides)[:, None]

    def boxes(self, frame):
        h, w = frame.shape[:2]
        ratio = self.size / max(h, w)
        resized = cv2.resize(
            frame, (max(1, round(w * ratio)), max(1, round(h * ratio)))
        )
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        canvas[: resized.shape[0], : resized.shape[1]] = resized
        self.net.setInput(cv2.dnn.blobFromImage(canvas, swapRB=True))
        pred = self.net.forward()[0]
        scores = pred[:, 4] * pred[:, 5]
        keep = scores > 0.30
        centers = (pred[keep, :2] + self.grid[keep]) * self.stride[keep]
        size = np.exp(pred[keep, 2:4]) * self.stride[keep]
        xywh = np.column_stack((centers - size / 2, size))
        selected = cv2.dnn.NMSBoxes(xywh.tolist(), scores[keep].tolist(), 0.30, 0.5)
        result = []
        for i in np.asarray(selected, dtype=int).ravel():
            x, y, bw, bh = xywh[i] / ratio
            if bw < 5 or bh < 12:
                continue
            result.append(np.clip([x / w, y / h, (x + bw) / w, (y + bh) / h], 0, 1))
        return result


def background_transform(previous, current, box):
    mask = np.full_like(previous, 255)
    x, y, r, b = box
    cv2.rectangle(
        mask,
        (int(x * 320) - 6, int(y * 180) - 6),
        (int(r * 320) + 6, int(b * 180) + 6),
        0,
        -1,
    )
    old = cv2.goodFeaturesToTrack(previous, 100, 0.015, 6, mask=mask)
    if old is not None and len(old) >= 10:
        new, status, _ = cv2.calcOpticalFlowPyrLK(
            previous, current, old, None, maxLevel=3
        )
        good = status.ravel().astype(bool)
        if good.sum() >= 10:
            m, inliers = cv2.estimateAffinePartial2D(
                old[good], new[good], method=cv2.RANSAC, ransacReprojThreshold=2
            )
            if m is not None and inliers.mean() > 0.5:
                return m
    return np.eye(2, 3)


class WorkerTrack:
    def __init__(self, detector):
        self.detector = detector
        self.reset()

    def reset(self):
        self.box = None
        self.gray = None
        self.distance = 0.0
        self.samples = deque()
        self.last_seen = -1.0
        self.next_detection = 0.0
        self.moving_until = -1.0

    def observe(self, frame, seconds, cfg):
        if seconds + 1e-6 < self.next_detection:
            return
        self.next_detection = seconds + 0.16
        boxes = self.detector.boxes(frame)
        x1, y1, x2, y2 = cfg.zone
        choices = [
            b
            for b in boxes
            if x1 - cfg.near_margin <= (b[0] + b[2]) * 0.5 <= x2 + cfg.near_margin
            and y1 - 0.05 <= (b[1] + b[3]) * 0.5 <= y2 + 0.05
        ]
        # Search at a finer scale when the full image loses a small worker.
        # The upper ladder can occupy only a few detector pixels in a wide shot.
        previous_small = self.box is not None and self.box[3] - self.box[1] < 0.23

        def nearby(candidate):
            if self.box is None:
                return True
            old = self.box
            dx = (candidate[0] + candidate[2] - old[0] - old[2]) / 2
            dy = (candidate[1] + candidate[3] - old[1] - old[3]) / 2
            return np.hypot(dx, dy) < 0.43 * max(0.10, old[3] - old[1])

        lost = self.box is not None and not any(nearby(b) for b in choices)
        if (
            lost
            or not choices
            or previous_small
            or all(b[3] - b[1] < 0.18 for b in choices)
        ):
            h, w = frame.shape[:2]
            left = max(0, int((x1 - 0.03) * w))
            right = min(w, int((x2 + 0.03) * w) + 1)
            top = max(0, int(y1 * h))
            bottom = min(h, int((y1 + 0.68 * (y2 - y1)) * h) + 1)
            for local in self.detector.boxes(frame[top:bottom, left:right]):
                lx, ly, rx, by = local
                if by > 0.98 or lx < 0.01 or rx > 0.99:
                    continue
                remapped = np.array(
                    [
                        (left + lx * (right - left)) / w,
                        (top + ly * (bottom - top)) / h,
                        (left + rx * (right - left)) / w,
                        (top + by * (bottom - top)) / h,
                    ]
                )
                if x1 <= (remapped[0] + remapped[2]) / 2 <= x2:
                    choices.append(remapped)
        if self.box is not None and seconds - self.last_seen < 0.70:
            choices = [b for b in choices if nearby(b)]
            if not choices:
                # Keep searching the last measured location briefly; pose is
                # independently evaluated there between detector observations.
                return
        if not choices:
            self.reset()
            self.next_detection = seconds + 0.16
            return
        gray = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2GRAY)

        def rank(b):
            x = (b[0] + b[2]) * 0.5
            if self.box is None:
                return b[3] - b[1] - 0.5 * abs(x - (x1 + x2) * 0.5)
            return -float(np.abs(b - self.box).sum())

        box = max(choices, key=rank)
        if self.box is not None:
            old = self.box
            center = lambda b: np.array([(b[0] + b[2]) * 160, (b[1] + b[3]) * 90])
            m = background_transform(self.gray, gray, old)
            projected = m @ np.append(center(old), 1)
            delta = (center(box) - projected) / [320, 180]
            height = max(0.06, (box[3] - box[1] + old[3] - old[1]) * 0.5)
            if np.linalg.norm(delta) > 0.5 * height:
                self.samples.clear()
                self.moving_until = -1.0
                self.distance = 0.0
            else:
                self.distance += delta[1] / height
        self.last_seen = seconds
        self.gray = gray
        self.box = box
        self.samples.append((seconds, self.distance))
        while len(self.samples) > 1 and self.samples[0][0] < seconds - 0.95:
            self.samples.popleft()
        if (
            seconds - self.samples[0][0] >= 0.30
            and abs(self.distance - self.samples[0][1]) > 0.072
        ):
            self.moving_until = seconds + 0.50

    def classify(self, seconds, raw, points, cfg):
        if self.box is None or (seconds - self.last_seen > 0.25 and not points):
            return raw
        x, t, r, b = self.box
        height = max(0.06, b - t)
        hx = (x + r) / 2
        hy = (b + t) / 2
        x1, y1, x2, y2 = cfg.zone
        if not (x1 <= hx <= x2 and y1 <= hy <= y2):
            return raw
        if points and all(points[i][2] > 0.4 for i in (15, 16, 23, 24)):
            wrists = [points[i][1] for i in (15, 16)]
            hips = (points[23][1] + points[24][1]) / 2
            if min(wrists) > hips and max(wrists) > b - 0.20 * height:
                return "STANDING_NEAR"
        clearance = (cfg.ground_y - b) / height
        if clearance < 0.12:
            return "STANDING_NEAR"
        if clearance > 0.27:
            return "CLIMBING" if seconds < self.moving_until else "ON_LADDER"
        return raw
