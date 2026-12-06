"""Monitor one worker from a webcam or video file."""

import argparse
import csv
import hashlib
import json
import os
from contextlib import ExitStack
from dataclasses import asdict, replace
from datetime import datetime
from math import isfinite
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter, sleep
from urllib.request import urlopen

from classifier import Config, LadderClassifier

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
MODEL_SHA256 = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"
PACKAGED_MODEL = Path(__file__).with_name("models") / "pose_landmarker_lite.task"


def valid_model(path):
    return (
        path.is_file()
        and path.stat().st_size == 5777746
        and hashlib.sha256(path.read_bytes()).hexdigest() == MODEL_SHA256
    )


EDGES = [
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (24, 26),
    (26, 28),
    (27, 29),
    (29, 31),
    (28, 30),
    (30, 32),
]
COLORS = {
    "CLIMBING": (30, 30, 245),
    "ON_LADDER": (0, 165, 255),
    "STANDING_NEAR": (70, 205, 85),
    "AWAY": (175, 175, 175),
    "NO_PERSON": (175, 175, 175),
    "VIEW_UNVERIFIED": (0, 190, 255),
}


def model_file():
    if PACKAGED_MODEL.is_file():
        if not valid_model(PACKAGED_MODEL):
            raise OSError("Bundled model checksum failed. Restore the installation.")
        return PACKAGED_MODEL
    folder = Path.home() / ".cache" / "ladder_monitor"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "pose_landmarker_lite.task"
    if valid_model(target):
        return target
    print("Downloading the pose model for offline use...", file=sys.stderr)
    with NamedTemporaryFile(dir=folder, delete=False) as temp:
        partial = Path(temp.name)
    try:
        with urlopen(MODEL_URL, timeout=60) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
            expected = response.headers.get("Content-Length")
            if expected and out.tell() != int(expected):
                raise OSError("Incomplete pose model download.")
        if not valid_model(partial):
            raise OSError(
                "Model integrity check failed. Check your connection or cached model."
            )
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target


class PoseBackend:
    def __init__(self):
        import mediapipe as mp

        self.mp = mp
        self.upper_tracker = None
        self.legacy = hasattr(getattr(mp, "solutions", None), "pose")
        if self.legacy:
            self.model = mp.solutions.pose.Pose(model_complexity=1)
        else:
            vision = mp.tasks.vision
            options = vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model_file())),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
            )
            self.model = vision.PoseLandmarker.create_from_options(options)

    def detect(self, rgb, timestamp_ms):
        if self.legacy:
            pose = self.model.process(rgb).pose_landmarks
            points = pose.landmark if pose else None
        else:
            image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
            poses = self.model.detect_for_video(image, timestamp_ms).pose_landmarks
            points = poses[0] if poses else None
        return [(p.x, p.y, p.visibility) for p in points] if points else None

    def close(self):
        if self.upper_tracker is not None:
            self.upper_tracker.close()
        self.model.close()


def scene_pose(model, cv, frame, timestamp, config, detail=None):
    def detect(backend, bgr):
        h, w = bgr.shape[:2]
        if max(h, w) > 720:
            ratio = 720 / max(h, w)
            bgr = cv.resize(bgr, (max(1, round(w * ratio)), max(1, round(h * ratio))))
        return backend.detect(cv.cvtColor(bgr, cv.COLOR_BGR2RGB), timestamp)

    if detail is not None:
        # Track the calibrated work area first. Fall back to the whole scene
        # when that area is empty, so a visible worker can still be labeled AWAY.
        x1, y1, x2, y2 = config.zone
        h, w = frame.shape[:2]
        left, top = max(0, int((x1 - 0.04) * w)), max(0, int((y1 - 0.04) * h))
        right, bottom = (
            min(w, int((x2 + 0.04) * w) + 1),
            min(h, int((y2 + 0.04) * h) + 1),
        )
        local = detect(detail, frame[top:bottom, left:right])
        # Look above a partially visible helper at the foot of the ladder.
        if (
            config.ground_y is not None
            and local
            and min(local[23][1], local[24][1]) > 0.64
            and not all(0 < local[j][1] < 0.98 and local[j][2] >= 0.4 for j in (27, 28))
        ):
            upper_bottom = top + int(0.65 * (bottom - top))
            upper_left = int((x1 + 0.13 * (x2 - x1)) * w)
            upper_right = int((x2 - 0.055 * (x2 - x1)) * w)
            if detail.upper_tracker is None:
                detail.upper_tracker = PoseBackend()
            upper = detail.upper_tracker.detect(
                cv.cvtColor(
                    frame[top:upper_bottom, upper_left:upper_right], cv.COLOR_BGR2RGB
                ),
                timestamp,
            )
            if (
                upper
                and all(upper[j][2] >= config.min_visibility for j in (11, 12, 23, 24))
                and any(
                    0.15 < upper[j][1] < 0.95 and upper[j][2] >= config.min_visibility
                    for j in (27, 28)
                )
                and max(upper[23][1], upper[24][1]) < 0.70
            ):
                local, bottom, left, right = (
                    upper,
                    upper_bottom,
                    upper_left,
                    upper_right,
                )
        if local and all(
            local[i][2] >= config.min_visibility for i in (11, 12, 23, 24)
        ):
            return [
                ((left + x * (right - left)) / w, (top + y * (bottom - top)) / h, v)
                for x, y, v in local
            ]
    return detect(model, frame)


def box_pose(model, cv, frame, timestamp, box):
    h, w = frame.shape[:2]
    x, y, r, b = box
    dx, dy = 0.18 * (r - x), 0.12 * (b - y)
    x0, y0 = max(0, int((x - dx) * w)), max(0, int((y - dy) * h))
    x1, y1 = min(w, int((r + dx) * w) + 1), min(h, int((b + dy) * h) + 1)
    crop = frame[y0:y1, x0:x1]
    if max(crop.shape[:2]) > 640:
        ratio = 640 / max(crop.shape[:2])
        crop = cv.resize(crop, None, fx=ratio, fy=ratio)
    pose = model.detect(cv.cvtColor(crop, cv.COLOR_BGR2RGB), timestamp)
    if not pose:
        return None
    return [
        ((x0 + px * (x1 - x0)) / w, (y0 + py * (y1 - y0)) / h, v) for px, py, v in pose
    ]


def select_zone(cv, frame, classifier):
    h, w = frame.shape[:2]
    title = "Box the ladder down to its base at floor level - Enter to accept"
    try:
        x, y, rw, rh = cv.selectROI(title, frame, False, False)
    finally:
        cv.destroyWindow(title)
    if rw and rh:
        zone = (x / w, y / h, (x + rw) / w, (y + rh) / h)
        print("Selected zone:", json.dumps(zone), flush=True)
        return LadderClassifier(replace(classifier.config, zone=zone, ground_y=zone[3]))
    return classifier


def draw(cv, frame, points, clf, label, fps):
    h, w = frame.shape[:2]

    def pixel(x, y):
        return (int(x * (w - 1)), int(y * (h - 1)))

    color = COLORS[label]
    x1, y1, x2, y2 = clf.config.zone
    cv.rectangle(frame, pixel(x1, y1), pixel(x2, y2), (235, 190, 40), 2)
    if points:
        for a, b in EDGES:
            if (
                all(isfinite(v) for i in (a, b) for v in points[i])
                and min(points[a][2], points[b][2]) >= clf.config.min_visibility
            ):
                cv.line(
                    frame,
                    pixel(*points[a][:2]),
                    pixel(*points[b][:2]),
                    (245, 220, 130),
                    2,
                    cv.LINE_AA,
                )
    cv.rectangle(frame, (0, 0), (w, 37), (24, 24, 24), -1)
    cv.putText(
        frame,
        f"{label}   {fps:.1f} FPS",
        (10, 26),
        cv.FONT_HERSHEY_SIMPLEX,
        0.72,
        color,
        2,
        cv.LINE_AA,
    )
    d = clf.debug
    stats = (
        "v={vel:.3f} net={net:.2f} alt={alt:.2f} flips={flips} "
        "hand={hands_up:d} knee={knee_up:d} zone={in_zone:d}"
    ).format(**d)
    cv.rectangle(frame, (0, h - 26), (w, h), (24, 24, 24), -1)
    scale = min(
        0.53,
        (w - 18) / max(cv.getTextSize(stats, cv.FONT_HERSHEY_SIMPLEX, 1, 1)[0][0], 1),
    )
    cv.putText(
        frame,
        stats,
        (8, h - 9),
        cv.FONT_HERSHEY_SIMPLEX,
        max(0.1, scale),
        (240, 240, 240),
        1,
        cv.LINE_AA,
    )
    if label == "CLIMBING":
        cv.rectangle(frame, (1, 1), (w - 2, h - 2), color, 8)


def load_config(path, zone):
    values = json.loads(Path(path).read_text(encoding="utf-8-sig")) if path else {}
    if not isinstance(values, dict):
        raise ValueError("Site config must be a JSON object.")
    if zone is not None:
        values["zone"] = zone
    try:
        return Config(**values)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid site config: {error}") from error


def run(args, observe=None):
    import cv2 as cv

    stream = args.source == "stream"
    source = int(args.source) if args.source.isdecimal() else args.source
    if stream:
        source = os.environ.get("LADDER_STREAM_URL", "")
        if not source.lower().startswith(("rtsp://", "rtsps://")):
            raise ValueError("Set LADDER_STREAM_URL to the camera's RTSP URL.")
    live = stream or isinstance(source, int)
    paths = [Path(p).resolve() for p in (args.save, args.log, args.config) if p]
    if not live:
        paths.append(Path(source).resolve())
    if len(set(paths)) != len(paths):
        raise ValueError("Source, output video and CSV must use distinct paths.")
    clf = LadderClassifier(load_config(args.config, args.zone))
    with ExitStack() as stack:
        if stream:
            cap = cv.VideoCapture(
                source,
                cv.CAP_FFMPEG,
                [
                    cv.CAP_PROP_OPEN_TIMEOUT_MSEC,
                    8000,
                    cv.CAP_PROP_READ_TIMEOUT_MSEC,
                    5000,
                ],
            )
        else:
            cap = cv.VideoCapture(source)
        stack.callback(cap.release)
        ok, frame = cap.read()
        if not ok:
            raise OSError(
                f"Cannot read source {args.source!r}. Check the path or camera access."
            )
        if not args.no_display:
            stack.callback(cv.destroyAllWindows)
        if args.select_zone:
            selected = select_zone(cv, frame, clf)
            if getattr(args, "calibrate", None):
                if selected is clf:
                    raise ValueError(
                        "Calibration cancelled. Existing settings were preserved."
                    )
                path = Path(args.calibrate)
                from camera_view import calibrate

                reference = calibrate(frame, selected.config.zone)
                with NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=path.parent, delete=False
                ) as temp:
                    json.dump(
                        asdict(
                            replace(
                                selected.config,
                                ground_y=selected.config.zone[3],
                                camera_reference=reference,
                            )
                        ),
                        temp,
                    )
                Path(temp.name).replace(path)
                print(f"Saved site calibration to {path}", flush=True)
                return 0, 0.0
            clf = selected
        view = None
        if clf.config.camera_reference:
            from camera_view import CameraView

            view = CameraView(clf.config.camera_reference, clf.config.zone)
        model = PoseBackend()
        stack.callback(model.close)
        detail = None
        if getattr(args, "detail", False):
            detail = PoseBackend()
            stack.callback(detail.close)
        rate = cap.get(cv.CAP_PROP_FPS)
        if not isfinite(rate) or rate <= 0:
            rate = 30.0
        writer = None
        if args.save:
            h, w = frame.shape[:2]
            # Reserve the destination atomically so an existing recording survives.
            Path(args.save).touch(exist_ok=False)
            writer = cv.VideoWriter(
                args.save, cv.VideoWriter_fourcc(*"mp4v"), rate, (w, h)
            )
            stack.callback(writer.release)
            if not writer.isOpened():
                raise OSError(f"Cannot create video {args.save!r}.")
        log = stack.enter_context(open(args.log, "a+", newline="", encoding="utf-8"))
        rows = csv.writer(log)
        log.seek(0)
        header = next(csv.reader(log), None)
        if header is None:
            rows.writerow(("time", "label"))
        elif header != ["time", "label"]:
            raise ValueError("The existing CSV has an incompatible header.")
        log.seek(0, 2)
        previous = None
        worker = None
        if detail is not None and clf.config.ground_y is not None:
            from worker_track import WorkerDetector, WorkerTrack

            worker = WorkerTrack(WorkerDetector())
        index, last_ms = 0, -1
        start = perf_counter()
        fps = 0.0
        last_health = start
        while ok:
            tick = perf_counter()
            seconds = tick - start if live else index / rate
            last_ms = max(last_ms + 1, round(seconds * 1000))
            if view is None or view.matches(frame, seconds):
                if worker:
                    worker.observe(frame, seconds, clf.config)
                if worker and worker.box is not None:
                    points = box_pose(model, cv, frame, last_ms, worker.box)
                else:
                    points = scene_pose(model, cv, frame, last_ms, clf.config, detail)
                label = clf.update(points)
                if worker:
                    label = worker.classify(seconds, label, points, clf.config)
            else:
                if worker:
                    worker.reset()
                clf.reset()
                points, label = None, "VIEW_UNVERIFIED"
            if observe is not None:
                observe(seconds, label)
            if label != previous:
                stamp = (
                    f"{seconds:.3f}"
                    if not live
                    else datetime.now().astimezone().isoformat(timespec="milliseconds")
                )
                rows.writerow((stamp, label))
                log.flush()
                print(stamp, label, "\a" if label == "CLIMBING" else "", flush=True)
                previous = label
            if writer is not None or not args.no_display:
                overlay = frame.copy()
                draw(cv, overlay, points, clf, label, fps)
                if worker and worker.box is not None:
                    h, w = frame.shape[:2]
                    x, y, r, b = worker.box
                    cv.rectangle(
                        overlay,
                        (int(x * w), int(y * h)),
                        (int(r * w), int(b * h)),
                        (180, 210, 95),
                        2,
                    )
            if writer is not None:
                writer.write(overlay)
            if not args.no_display:
                cv.imshow("Ladder monitor", overlay)
                key = cv.waitKey(1) & 255
                if key == 32:
                    while True:
                        key = cv.waitKey(50) & 255
                        if key in (32, ord("q"), ord("z")):
                            break
                    tick = perf_counter()  # exclude time spent paused
                if key == ord("q"):
                    break
                if key == ord("z"):
                    if view is not None:
                        print(
                            "Recalibrate the saved site profile to change the monitored view.",
                            flush=True,
                        )
                    else:
                        clf = select_zone(cv, frame, clf)
                    tick = perf_counter()
            ok, frame = cap.read()
            if not ok and live:
                if worker:
                    worker.reset()
                clf.reset()
                for _ in range(3):
                    sleep(0.15)
                    ok, frame = cap.read()
                    if ok:
                        break
                if not ok:
                    raise OSError(
                        "Camera stopped delivering frames. Check the camera and restart."
                    )
            elapsed = perf_counter() - tick
            mean_seconds = elapsed if index == 0 else 0.9 * mean_seconds + 0.1 * elapsed
            fps = 1 / max(mean_seconds, 0.001)
            index += 1
            if args.no_display and perf_counter() - last_health >= 5:
                print(f"health frames={index} fps={fps:.1f} label={label}", flush=True)
                last_health = perf_counter()
        return index, index / max(perf_counter() - start, 0.001)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0", help="Camera index or video path")
    parser.add_argument("--config", help="Path to site calibration JSON")
    parser.add_argument("--zone", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--select-zone", action="store_true")
    parser.add_argument(
        "--calibrate", metavar="SITE.json", help="Save selected zone and exit"
    )
    parser.add_argument("--save", metavar="OUTPUT.mp4")
    parser.add_argument("--log", default="events.csv")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument(
        "--detail",
        action="store_true",
        help="Try a second pose pass on the ladder crop when full-frame tracking misses",
    )
    args = parser.parse_args()
    if args.calibrate:
        args.select_zone = True
        destination = Path(args.calibrate).resolve()
        if destination.suffix.lower() != ".json" or destination in [
            Path(p).resolve() for p in (args.source, args.log, args.save) if p
        ]:
            parser.error("Choose a distinct .json file for calibration.")
    if args.no_display and args.select_zone:
        parser.error("--select-zone requires a display. Use --zone in headless mode.")
    try:
        run(args)
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        parser.exit(1, f"Monitor error: {error}\n")


if __name__ == "__main__":
    main()
