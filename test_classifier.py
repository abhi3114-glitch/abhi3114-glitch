import math
import unittest

from classifier import Config, LadderClassifier


def pose(x=0.5, hip=0.58, ankles=(0, 0), hands=False, knee=False):
    points = [(x, hip, 0.0)] * 33
    for side, dx in enumerate((-0.03, 0.03)):
        for index, dy in (
            (11, -0.20),
            (15, -0.36 if hands else 0.03),
            (23, 0),
            (25, 0.02 if knee and side == 0 else 0.16),
            (27, 0.31 + ankles[side]),
        ):
            points[index + side] = (x + dx, hip + dy, 1.0)
    return points


class ClassifierTests(unittest.TestCase):
    def setUp(self):
        self.clf = LadderClassifier(Config())

    def test_absent(self):
        for _ in range(10):
            self.assertEqual(self.clf.update(None), "NO_PERSON")

    def test_away(self):
        self.assertEqual(self.clf.update(pose(x=0.05)), "AWAY")

    def test_standing(self):
        for _ in range(40):
            self.assertEqual(self.clf.update(pose()), "STANDING_NEAR")

    def test_margin(self):
        for _ in range(30):
            self.assertEqual(self.clf.update(pose(x=0.70)), "STANDING_NEAR")

    def test_climbing(self):
        labels = []
        for frame in range(40):
            step = 0.045 * math.sin(frame * math.pi / 4)
            labels.append(
                self.clf.update(
                    pose(
                        hip=0.67 - frame * 0.0075,
                        ankles=(step, -step),
                        hands=True,
                        knee=frame % 2 == 0,
                    )
                )
            )
        self.assertIn("CLIMBING", labels[:15])
        self.assertEqual(labels[-1], "CLIMBING")

    def test_paused(self):
        for _ in range(30):
            label = self.clf.update(pose(hands=True, knee=True))
            self.assertNotEqual(label, "CLIMBING")
        self.assertEqual(label, "ON_LADDER")


if __name__ == "__main__":
    unittest.main(verbosity=2)
