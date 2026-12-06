"""Check a fixed camera mount using background features outside the ladder zone."""

import cv2
import numpy as np


def features(frame, zone):
    gray = cv2.cvtColor(cv2.resize(frame, (400, 300)), cv2.COLOR_BGR2GRAY)
    mask = np.full_like(gray, 255)
    x1, y1, x2, y2 = zone
    mask[int(y1 * 300) : int(y2 * 300) + 1, int(x1 * 400) : int(x2 * 400) + 1] = 0
    points, descriptors = cv2.ORB_create(nfeatures=600).detectAndCompute(gray, mask)
    coords = np.float32([p.pt for p in points]).reshape(-1, 2)
    return coords, descriptors


def calibrate(frame, zone):
    coords, desc = features(frame, zone)
    if desc is None or len(coords) < 24:
        raise ValueError(
            "Too little textured background outside the box. Include more stationary background in view."
        )
    return {"points": coords.tolist(), "descriptors": desc.tolist()}


class CameraView:
    def __init__(self, reference, zone):
        self.points = np.asarray(reference["points"], dtype=np.float32)
        self.descriptors = np.asarray(reference["descriptors"], dtype=np.uint8)
        if self.points.shape != (
            len(self.descriptors),
            2,
        ) or self.descriptors.shape != (len(self.points), 32):
            raise ValueError("Invalid camera reference. Recalibrate the view.")
        self.zone = zone
        self.next_check = 0
        self.valid = False

    def matches(self, frame, seconds):
        if seconds < self.next_check:
            return self.valid
        self.next_check = seconds + 0.5
        self.valid = False
        points, desc = features(frame, self.zone)
        if desc is None or len(points) < 2:
            return False
        pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(self.descriptors, desc, k=2)
        good = [a for a, b in pairs if a.distance < 0.75 * b.distance]
        if len(good) < 12:
            return False
        src = np.float32([self.points[m.queryIdx] for m in good])
        dst = np.float32([points[m.trainIdx] for m in good])
        matrix, inliers = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=3
        )
        if matrix is None or inliers.sum() < 10 or inliers.mean() < 0.45:
            return False
        corners = np.float32([[0, 0], [399, 0], [0, 299], [399, 299]])
        displacement = cv2.transform(corners[None], matrix)[0] - corners
        self.valid = bool(np.linalg.norm(displacement, axis=1).max() < 12)
        return self.valid
