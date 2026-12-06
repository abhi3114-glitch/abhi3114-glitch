"""Single-worker ladder activity classifier. Coordinates are normalized image points."""

from collections import Counter, deque
from dataclasses import dataclass
from math import ceil, isfinite
from statistics import mean


@dataclass
class Config:
    zone: tuple = (0.35, 0.0, 0.65, 1.0)
    near_margin: float = 0.12
    history: int = 20
    min_visibility: float = 0.4
    climb_vel: float = 0.012
    climb_net: float = 0.06
    alt_amp: float = 0.08
    hands_up_ratio: float = 0.25
    smooth: int = 7
    ground_y: float | None = None
    camera_reference: dict | None = None

    def __post_init__(self):
        for name in (
            "near_margin",
            "climb_vel",
            "climb_net",
            "alt_amp",
            "hands_up_ratio",
        ):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if not 0 <= self.min_visibility <= 1:
            raise ValueError("min_visibility must be between zero and one.")
        if self.ground_y is not None and not 0 < self.ground_y <= 1:
            raise ValueError("ground_y must be a normalized image row.")
        x1, y1, x2, y2 = self.zone
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError(
                "Zone must satisfy 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1."
            )
        if (
            type(self.history) is not int
            or type(self.smooth) is not int
            or self.history < 8
            or self.smooth < 1
        ):
            raise ValueError("history must be at least 8 and smooth at least 1.")


def metrics():
    return dict(
        vel=0.0, net=0.0, alt=0.0, flips=0, hands_up=False, knee_up=False, in_zone=False
    )


class LadderClassifier:
    def __init__(self, config=None):
        self.config = config or Config()
        self.frames = deque(maxlen=self.config.history)
        self.labels = deque(maxlen=self.config.smooth)
        self.reset()

    def reset(self):
        self.frames.clear()
        self.labels.clear()
        self.debug = metrics()

    def update(self, landmarks):
        cfg = self.config
        self.debug = d = metrics()

        def visible(i):
            x, y, v = landmarks[i]
            return all(isfinite(t) for t in (x, y, v)) and v >= cfg.min_visibility

        if (
            landmarks is None
            or len(landmarks) != 33
            or not all(visible(i) for i in (11, 12, 23, 24))
        ):
            self.reset()
            return "NO_PERSON"

        def mid(i, axis):
            return (landmarks[i][axis] + landmarks[i + 1][axis]) / 2

        hx, hy, sy = mid(23, 0), mid(23, 1), mid(11, 1)
        x1, y1, x2, y2 = cfg.zone
        m = cfg.near_margin
        if not (x1 - m <= hx <= x2 + m and y1 - m <= hy <= y2 + m):
            self.reset()
            return "AWAY"
        d["in_zone"] = x1 <= hx <= x2 and y1 <= hy <= y2
        ankles = [landmarks[i][1] for i in (27, 28) if visible(i)]
        # When ankles are hidden, use torso length for scale and suspend foot evidence.
        body = max(abs(mean(ankles) - sy) if ankles else 2.5 * abs(hy - sy), 0.001)
        diff = (ankles[0] - ankles[1]) / body if len(ankles) == 2 else None
        foot_offsets = tuple(
            (landmarks[i][1] - hy) / body if visible(i) else None for i in (27, 28)
        )
        self.frames.append((hy, body, diff, foot_offsets))
        d["hands_up"] = any(
            visible(i) and (sy - landmarks[i][1]) / body > cfg.hands_up_ratio
            for i in (15, 16)
        )
        d["knee_up"] = any(
            visible(i) and (hy - landmarks[i][1]) / body > -0.12 for i in (25, 26)
        )
        if len(self.frames) >= 6:
            hips, scales, diffs, _ = zip(*self.frames)
            scale = mean(scales)
            d["vel"] = mean(abs(b - a) for a, b in zip(hips, hips[1:])) / scale
            d["net"] = abs(hips[-1] - hips[0]) / scale
            if len(diffs) >= 8 and None not in diffs:
                d["alt"] = max(diffs) - min(diffs)
                # An exact zero between opposite signs still counts as a crossing.
                signed = [v for v in diffs if v != 0]
                d["flips"] = sum(
                    a * b < 0 and abs(b - a) > 0.02 for a, b in zip(signed, signed[1:])
                )
        moving = d["vel"] > cfg.climb_vel and d["net"] > cfg.climb_net
        stepping = d["alt"] > cfg.alt_amp and d["flips"] >= 2
        elevated = d["hands_up"] or d["knee_up"]
        wrists = [landmarks[i][1] for i in (15, 16) if visible(i)]
        hands_off_floor = not wrists or min(wrists) < hy
        # Detect a step relative to the torso when the viewpoint follows the hips.
        reaching = wrists and min(wrists) < sy + 0.10 * body
        tracked_step = False
        if reaching and len(self.frames) >= 8:
            for side in (0, 1):
                offsets = [f[3][side] for f in self.frames if f[3][side] is not None]
                if len(offsets) >= 8 and max(offsets) - min(offsets) > 0.18:
                    tracked_step = True
        grounded = (
            cfg.ground_y is not None
            and ankles
            and max(ankles) >= cfg.ground_y - 0.06 * body
        )
        # A calibrated ground row also gives evidence of a stationary worker
        # above the floor. With one visible ankle require more clearance.
        clearance = (cfg.ground_y - max(ankles)) / body if cfg.ground_y is not None and ankles else 0
        above_floor = (hy > sy and ankles and max(ankles) > hy + 0.20 * body
                       and clearance > (0.35 if len(ankles) == 2 else 0.75))
        raw = "STANDING_NEAR"
        if d["in_zone"] and (hands_off_floor or above_floor) and not grounded:
            if moving or (stepping and elevated) or tracked_step:
                raw = "CLIMBING"
            elif (above_floor or elevated) and len(self.frames) >= 6:
                raw = "ON_LADDER"
        self.labels.append(raw)
        votes = Counter(self.labels)
        if votes["CLIMBING"] >= max(2, ceil(0.4 * len(self.labels))):
            return "CLIMBING"
        return max(reversed(self.labels), key=votes.get)
