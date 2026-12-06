"""Restore the original 1080p benchmark input from the files bundled with GitHub."""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent
EXPECTED = "89df935c6cb38d441acc0076f8400a09766d02024bea362906ad6add4ccdc920"


def restore():
    target = ROOT / "firefighter.mp4"
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest() != EXPECTED:
            raise ValueError(f"Unexpected contents in {target}. Move it aside before retrying.")
        return target
    digest = hashlib.sha256()
    with NamedTemporaryFile(dir=ROOT, delete=False) as out:
        temporary = Path(out.name)
    try:
        with temporary.open("wb") as out:
            for name in ("firefighter.part1", "firefighter.part2"):
                with (ROOT / name).open("rb") as part:
                    while block := part.read(1024 * 1024):
                        digest.update(block)
                        out.write(block)
        if digest.hexdigest() != EXPECTED:
            raise ValueError("The bundled recording is incomplete. Download the branch ZIP again.")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


if __name__ == "__main__":
    print(restore())
