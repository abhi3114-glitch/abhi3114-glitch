import unittest
from unittest.mock import Mock
import numpy as np

from classifier import Config
from worker_track import WorkerTrack


class TrackingTests(unittest.TestCase):
    def test_person_crosses_zone_margin_with_helper_present(self):
        detector = Mock()
        target = np.array([0.08, 0.12, 0.34, 1.0])
        helper = np.array([0.61, 0.15, 0.77, 0.85])
        detector.boxes.side_effect = [[target, helper], [helper, target - 0.01]]
        tracker = WorkerTrack(detector)
        image = np.zeros((180, 320, 3), dtype=np.uint8)
        cfg = Config(zone=(0.27, 0, 0.64, 1), ground_y=1.0)
        tracker.observe(image, 0, cfg)
        tracker.observe(image, 0.2, cfg)
        np.testing.assert_allclose(tracker.box, target - 0.01)

    def test_paused_worker_with_hidden_joints(self):
        tracker = WorkerTrack(None)
        tracker.last_seen = 2.0
        tracker.box = np.array([0.4, 0.1, 0.6, 0.5])
        cfg = Config(ground_y=1.0)
        self.assertEqual(tracker.classify(2, "NO_PERSON", None, cfg), "ON_LADDER")
        tracker.moving_until = 3.0
        self.assertEqual(tracker.classify(2, "NO_PERSON", None, cfg), "CLIMBING")

    def test_clear_standing_at_base(self):
        tracker = WorkerTrack(None)
        tracker.last_seen = 2.0
        tracker.box = np.array([0.4, 0.3, 0.6, 0.99])
        self.assertEqual(
            tracker.classify(2, "CLIMBING", None, Config(ground_y=1.0)), "STANDING_NEAR"
        )
