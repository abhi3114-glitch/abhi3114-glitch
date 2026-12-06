import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from classifier import Config, LadderClassifier
from monitor import load_config, model_file, run
from test_classifier import pose
from validate_site import score


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.log = self.root / "events.csv"
        self.args = SimpleNamespace(
            source="example.mp4",
            save=None,
            log=str(self.log),
            config=None,
            zone=None,
            no_display=True,
            select_zone=False,
        )
        self.cv = MagicMock()
        self.cap = self.cv.VideoCapture.return_value
        self.cap.get.return_value = 25
        self.frame = MagicMock()
        self.frame.shape = (480, 640, 3)
        self.cap.read.side_effect = [(True, self.frame)] * 3 + [(False, None)] * 4
        self.enter(patch.dict("sys.modules", cv2=self.cv))
        self.model = self.enter(patch("monitor.PoseBackend")).return_value
        self.model.detect.return_value = pose()
        self.enter(redirect_stdout(io.StringIO()))

    def enter(self, manager):
        value = manager.__enter__()
        self.addCleanup(manager.__exit__, None, None, None)
        return value

    def test_headless_and_transitions(self):
        self.model.detect.side_effect = [None, pose(), pose()]
        observed = []
        count, _ = run(self.args, lambda t, label: observed.append((t, label)))
        self.assertEqual(count, 3)
        self.assertEqual(observed[-1], (0.08, "STANDING_NEAR"))
        self.assertFalse(self.frame.copy.called)
        with self.log.open() as file:
            self.assertEqual(
                list(csv.reader(file)),
                [["time", "label"], ["0.000", "NO_PERSON"], ["0.040", "STANDING_NEAR"]],
            )

    def test_disconnect_exits_with_error(self):
        self.args.source = "0"
        with (
            patch("monitor.sleep"),
            self.assertRaisesRegex(OSError, "stopped delivering"),
        ):
            run(self.args)
        self.cap.release.assert_called_once()
        self.model.close.assert_called_once()

    def test_existing_recording_survives(self):
        dest = self.root / "old.mp4"
        dest.write_bytes(b"keep")
        self.args.save = str(dest)
        with self.assertRaises(FileExistsError):
            run(self.args)
        self.assertEqual(dest.read_bytes(), b"keep")

    def test_log_header_mismatch(self):
        self.log.write_text("wrong,header\n")
        with self.assertRaisesRegex(ValueError, "CSV"):
            run(self.args)
        self.assertEqual(self.log.read_text(), "wrong,header\n")

    def test_corrupt_download_never_installed(self):
        rsp = io.BytesIO(b"bad")
        rsp.headers = {}
        with (
            patch("monitor.Path.home", return_value=self.root),
            patch("monitor.PACKAGED_MODEL", self.root / "unbundled.task"),
            patch("monitor.urlopen", return_value=rsp),
        ):
            with self.assertRaisesRegex(OSError, "integrity"):
                model_file()
        self.assertEqual(list((self.root / ".cache" / "ladder_monitor").iterdir()), [])

    def test_config_and_override(self):
        cfg = self.root / "site.json"
        cfg.write_text(json.dumps({"smooth": 9, "zone": [0, 0, 1, 1]}))
        self.assertEqual(load_config(cfg, None).smooth, 9)
        self.assertEqual(load_config(cfg, (0.1, 0, 0.9, 1)).zone, (0.1, 0, 0.9, 1))
        with self.assertRaises(ValueError):
            Config(climb_vel=float("nan"))

    def test_bad_pose_clears_history(self):
        clf = LadderClassifier()
        clf.update(pose())
        self.assertEqual(clf.update([]), "NO_PERSON")
        self.assertFalse(clf.frames)
        p = pose()
        p[23] = (0.5, 0.4, float("inf"))
        self.assertEqual(clf.update(p), "NO_PERSON")

    def test_grounded_worker_reaching(self):
        clf = LadderClassifier(Config(ground_y=0.86))
        for i in range(35):
            p = pose(hip=0.55 + i * 0.002, hands=True)
            self.assertEqual(clf.update(p), "STANDING_NEAR")

    def test_floor_exercise(self):
        clf = LadderClassifier()
        for i in range(40):
            p = pose(hip=0.48 + (i % 10) * 0.013)
            for j in (15, 16):
                p[j] = (p[j][0], 0.80, 1)
            self.assertEqual(clf.update(p), "STANDING_NEAR")

    def test_paused_above_floor_with_lowered_hands(self):
        clf = LadderClassifier(Config(ground_y=.96))
        p = pose(hip=.25)
        p[28] = (0,0,0)
        for _ in range(25):
            label = clf.update(p)
        self.assertEqual(label, "ON_LADDER")

    def test_stream_requires_address(self):
        self.args.source = "stream"
        with patch.dict("os.environ", {"LADDER_STREAM_URL": ""}):
            with self.assertRaisesRegex(ValueError, "LADDER_STREAM_URL"):
                run(self.args)
        self.cv.VideoCapture.assert_not_called()

    def test_site_gate(self):
        times = [i / 15 for i in range(150)]
        labels = ["STANDING_NEAR"] * 150

        def result(end=10, fps=15):
            return score(times, labels, "standing", 0, end, fps)["passed"]

        self.assertTrue(result())
        self.assertFalse(result(11))
        self.assertFalse(result(fps=14))
        labels[50] = "CLIMBING"
        self.assertFalse(result())

    def test_late_climb_fails(self):
        times = [i / 15 for i in range(150)]
        labels = ["ON_LADDER"] * 16 + ["CLIMBING"] * 134
        self.assertFalse(score(times, labels, "ascent", 0, 10, 30)["passed"])
