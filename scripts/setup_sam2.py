"""Install and repair the shared SAM 2 / HQ-SAM 2 runtime."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

REQUIREMENTS = Path(__file__).resolve().parents[1] / "requirements"
WINDOWS_VERSION = "1.0+kyven.2"
WHEEL = f"hq_sam_2-{WINDOWS_VERSION}-cp310-abi3-win_amd64.whl"
WHEEL_SHA256 = "f8ba3a3aa36284c8df1c25648944634481b0958bad8f8070afb7455f735fc1b0"


def check_runtime() -> None:
    """Verify the installed package against the release the host is using."""
    if sys.platform == "win32":
        installed = distribution("HQ-SAM-2")
        if installed.version != WINDOWS_VERSION:
            raise RuntimeError(f"Kyven requires HQ-SAM-2 {WINDOWS_VERSION}, found {installed.version}")
        source = json.loads(installed.read_text("direct_url.json") or "{}")
        digest = source.get("archive_info", {}).get("hashes", {}).get("sha256")
        if digest and digest != WHEEL_SHA256:
            raise RuntimeError("The installed HQ-SAM-2 wheel differs from the Kyven release.")
    from kyven.runtime_checks import check_sam2

    check_sam2()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--core", action="store_true", help="Also install the pinned core runtime.")
    modes.add_argument("--check", action="store_true", help="Verify the installed runtime.")
    args = parser.parse_args()
    # A git update may be newer than the Kyven wheel already installed in .venv.
    sys.path.insert(0, str(REQUIREMENTS.parent / "src"))
    if args.check:
        check_runtime()
        return
    install = [sys.executable, "-m", "pip", "--disable-pip-version-check", "install"]
    if sys.platform == "win32":
        wheel = REQUIREMENTS / "wheels" / WHEEL
        if hashlib.sha256(wheel.read_bytes()).hexdigest() != WHEEL_SHA256:
            raise RuntimeError(f"SAM 2 wheel checksum mismatch: {wheel}")
        source = [wheel.as_uri() + "#sha256=" + WHEEL_SHA256]
    else:
        install.append("--no-build-isolation")
        source = ["-r", str(REQUIREMENTS / "sam2.txt")]

    subprocess.run([sys.executable, "-I", str(Path(__file__).with_name("setup_opencv.py"))],
                   check=True)
    deps = ["-r", str(REQUIREMENTS / "runtime-cu128.txt")] if args.core else []
    subprocess.run([*install, *source, *deps], check=True)

    # Older installs could have two distributions owning the same sam2 files.
    # Retire the other owner only after dependency resolution has succeeded.
    try:
        distribution("SAM-2")
    except PackageNotFoundError:
        conflict = False
    else:
        conflict = True
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "--yes", "SAM-2"], check=True)

    probe = [sys.executable, "-I", str(Path(__file__).resolve()), "--check"]
    from kyven.runtime_checks import verify_torch_install

    verify_torch_install(probe, [*install, "--force-reinstall", "--no-deps", *source],
                         repair_required=conflict)


if __name__ == "__main__":
    main()
