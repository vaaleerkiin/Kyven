"""Migrate the shared Kyven environment to a single owner of the cv2 module."""
from __future__ import annotations

import subprocess
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def installed(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def main() -> None:
    headless = installed("opencv-python-headless")
    regular = installed("opencv-python")
    probe = [sys.executable, "-I", "-c", "import cv2; assert callable(cv2.connectedComponentsWithStats)"]
    if not headless and (not regular or subprocess.run(probe, capture_output=True, check=False).returncode == 0):
        return

    # Both wheels own the same files. Secure a replacement before uninstalling
    # the old wheel, including when a previous migration stopped partway.
    pip = [sys.executable, "-m", "pip", "--disable-pip-version-check"]
    requirement = f"opencv-python=={regular}" if regular else "opencv-python>=4.10,<5"
    with tempfile.TemporaryDirectory(prefix="kyven-opencv-") as directory:
        subprocess.run([*pip, "download", "--no-deps", "--only-binary=:all:",
                        "--dest", directory, requirement], check=True)
        wheel, = Path(directory).glob("*.whl")
        # Resolve NumPy before replacing any shared cv2 files.
        subprocess.run([*pip, "install", str(wheel)], check=True)
        if headless:
            subprocess.run([*pip, "uninstall", "--yes", "opencv-python-headless"], check=True)
        subprocess.run([*pip, "install", "--force-reinstall", "--no-deps", str(wheel)], check=True)
    subprocess.run(probe, check=True)


if __name__ == "__main__":
    main()
