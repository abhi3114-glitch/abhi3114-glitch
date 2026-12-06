"""Restart a headless camera monitor after failure or loss of heartbeat."""

import argparse
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path


def relay(stream, messages):
    try:
        for line in stream:
            messages.put(line)
    finally:
        messages.put(None)


def attempt(command):
    started = time.monotonic()
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as child:
        messages = queue.Queue()
        reader = threading.Thread(
            target=relay, args=(child.stdout, messages), daemon=True
        )
        reader.start()
        deadline = started + 120  # initial model load and camera startup
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    line = messages.get(timeout=remaining)
                except queue.Empty:
                    break
                if line is None:
                    break
                print(line.rstrip(), flush=True)
                if line.startswith("health frames="):
                    deadline = time.monotonic() + 20
            if child.poll() is None:
                print(
                    "Camera worker stopped reporting health; restarting.",
                    file=sys.stderr,
                    flush=True,
                )
        finally:
            if child.poll() is None:
                child.kill()
            child.wait()
            reader.join(timeout=2)
            child.stdout.close()
    return time.monotonic() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--camera", default="0", help="Camera index or 'stream' for RTSP"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--log", default="events.csv")
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    from monitor import load_config

    load_config(args.config, None)
    if not args.camera.isdecimal() and args.camera != "stream":
        parser.error("Choose a nonnegative camera index or 'stream'.")
    command = [
        sys.executable,
        "-u",
        str(Path(__file__).with_name("monitor.py")),
        "--source",
        str(args.camera),
        "--config",
        args.config,
        "--log",
        args.log,
        "--no-display",
    ]
    if args.detail:
        command.append("--detail")
    delay = 1
    try:
        while True:
            duration = attempt(command)
            if duration >= 120:
                delay = 1
            print(f"Restarting camera worker in {delay}s.", file=sys.stderr, flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 60)
    except KeyboardInterrupt:
        print("Supervisor stopped.")


if __name__ == "__main__":
    main()
