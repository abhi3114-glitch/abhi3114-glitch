"""Replay labeled, constant-frame-rate site footage through the actual monitor."""

import argparse
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from monitor import run

SCENARIOS = {
    "standing": "STANDING_NEAR",
    "walk_past": "AWAY",
    "ascent": "CLIMBING",
    "descent": "CLIMBING",
    "pause": "ON_LADDER",
}


def score(times, labels, scenario, start, end, fps):
    import bisect

    low = bisect.bisect_left(times, start)
    high = bisect.bisect_left(times, end)
    expected = SCENARIOS[scenario]
    segment = labels[low:high]
    matched = segment.count(expected)
    latency = (times[low + segment.index(expected)] - start) if matched else None
    # End is exclusive. Allow the last frame to cover one presentation interval.
    frame_period = times[-1] / (len(times) - 1) if len(times) > 1 else 0
    covered = bool(segment) and end <= times[-1] + frame_period + 1e-6
    fraction = matched / len(segment) if segment else 0
    false_climb_frames = segment.count("CLIMBING") if expected != "CLIMBING" else 0
    passed = covered and fps >= 15 and fraction >= 0.9
    if expected == "CLIMBING":
        passed = passed and latency is not None and latency <= 1
    if scenario in ("standing", "walk_past"):
        passed = passed and false_climb_frames == 0
    return dict(
        scenario=scenario,
        start=start,
        end=end,
        frames=len(segment),
        expected_fraction=round(fraction, 4),
        first_match_seconds=latency,
        unexpected_climbing_frames=false_climb_frames,
        covered=covered,
        passed=passed,
    )


def validate(manifest, config, detail=False):
    files = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(files, list) or not files:
        raise ValueError("Manifest must be a nonempty list of clips.")
    seen = set()
    clips = []
    for item in files:
        video = manifest.parent / item["video"]
        if not video.is_file():
            raise ValueError(f"Missing site video: {video}")
        intervals = item["intervals"]
        last_end = 0
        if not intervals:
            raise ValueError("Each clip needs labeled intervals.")
        for start, end, scenario in intervals:
            if (
                scenario not in SCENARIOS
                or not all(isfinite(v) for v in (start, end))
                or not last_end <= start < end
            ):
                raise ValueError(f"Invalid or overlapping interval in {video.name}.")
            if scenario == "standing" and end - start < 10:
                raise ValueError("A standing interval needs at least ten seconds.")
            seen.add(scenario)
            last_end = end
        times, labels = [], []

        def observe(timestamp, label, times=times, labels=labels):
            times.append(timestamp)
            labels.append(label)

        with TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                detail=detail,
                source=str(video.resolve()),
                save=None,
                log=str(Path(tmp) / "events.csv"),
                config=config,
                zone=item.get("zone"),
                select_zone=False,
                no_display=True,
            )
            count, fps = run(args, observe)
        scores = [
            score(times, labels, scenario, a, b, fps) for a, b, scenario in intervals
        ]
        clips.append(
            dict(
                video=str(item["video"]),
                frames=count,
                processing_fps=fps,
                intervals=scores,
            )
        )
    missing = sorted(SCENARIOS.keys() - seen)
    return dict(
        passed=not missing and all(s["passed"] for c in clips for s in c["intervals"]),
        missing_scenarios=missing,
        clips=clips,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--config")
    parser.add_argument("--detail", action="store_true")
    parser.add_argument(
        "--report", type=Path, required=True, help="New JSON report path"
    )
    args = parser.parse_args()
    try:
        result = validate(args.manifest, args.config, args.detail)
        with args.report.open("x", encoding="utf-8") as output:
            json.dump(result, output, indent=2, allow_nan=False)
            output.write("\n")
        print("PASS" if result["passed"] else "FAIL", args.report)
        return 0 if result["passed"] else 1
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        ImportError,
    ) as error:
        parser.exit(2, f"Validation error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
