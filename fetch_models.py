"""Download the two pinned model files and verify their contents before installation."""
import hashlib
import os
from pathlib import Path
import tempfile
import urllib.request

MODELS = {
    "pose_landmarker_lite.task": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
    ),
    "object_detection_yolox_2022nov.onnx": (
        "https://huggingface.co/opencv/opencv_zoo/resolve/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx",
        "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
    ),
}


def main():
    directory = Path(__file__).resolve().parent / "models"
    directory.mkdir(exist_ok=True)
    for name, (url, expected) in MODELS.items():
        target = directory / name
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
            print(f"Verified {name}")
            continue
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            urllib.request.urlretrieve(url, temporary)
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {name}")
            os.replace(temporary, target)
            print(f"Installed {name}")
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
