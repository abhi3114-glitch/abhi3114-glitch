"""Exercise real capture, inference, overlay, encoding and event logging without a camera."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from monitor import run


def main():
    import cv2
    import numpy as np
    from worker_track import WorkerDetector

    if WorkerDetector().boxes(np.zeros((240, 320, 3), dtype=np.uint8)):
        raise RuntimeError(
            "Unexpected person detection on the blank installation test image."
        )
    from camera_view import CameraView, calibrate

    texture = np.random.default_rng(97).integers(0, 256, (300, 400, 3), dtype=np.uint8)
    zone = (0.35, 0, 0.65, 1)
    view = CameraView(calibrate(texture, zone), zone)
    for image, t, expected in [
        (texture, 0, True),
        (np.roll(texture, 36, axis=1), 1, False),
        (np.zeros_like(texture), 2, False),
        (texture, 3, True),
    ]:
        if view.matches(image, t) != expected:
            raise RuntimeError("Camera view verification check failed.")

    with TemporaryDirectory() as directory:
        root = Path(directory)
        source, annotated, log = (
            root / name for name in ("input.avi", "output.mp4", "events.csv")
        )
        video = cv2.VideoWriter(
            str(source), cv2.VideoWriter_fourcc(*"MJPG"), 15, (320, 240)
        )
        if not video.isOpened():
            raise RuntimeError("The MJPG test encoder failed to open.")
        try:
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            for _ in range(30):
                video.write(frame)
        finally:
            video.release()
        args = SimpleNamespace(
            source=str(source),
            save=str(annotated),
            log=str(log),
            zone=None,
            config=None,
            no_display=True,
            select_zone=False,
        )
        count, fps = run(args)
        cap = cv2.VideoCapture(str(annotated))
        decoded = 0
        try:
            while cap.read()[0]:
                decoded += 1
        finally:
            cap.release()
        with log.open(newline="") as f:
            rows = list(csv.reader(f))
        if (
            count != 30
            or decoded != 30
            or rows != [["time", "label"], ["0.000", "NO_PERSON"]]
        ):
            raise RuntimeError(
                f"Smoke check failed: processed={count}, decoded={decoded}, events={rows}"
            )
        print(
            f"PASS: 30 real inference calls; 30 decoded output frames; {fps:.1f} processing FPS."
        )


if __name__ == "__main__":
    main()
