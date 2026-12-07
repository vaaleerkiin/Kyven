"""Install TAPNet and its declared dependencies into Kyven's prepared core runtime."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from importlib.metadata import Distribution, PackageNotFoundError, distribution
from pathlib import Path

REVISION = "c2cbab81cc06092b5f05bfe2da7bfec54e2079c9"
SHA256 = "efd172ff5271627c863f65f6494ea431a262951c9b29dd659f7d56c9c1cd4fdf"
TAPNET = f"tapnet @ https://codeload.github.com/google-deepmind/tapnet/zip/{REVISION}#sha256={SHA256}"


def pinned(package: Distribution) -> bool:
    source = json.loads(package.read_text("direct_url.json") or "{}")
    return (source.get("archive_info", {}).get("hashes", {}).get("sha256") == SHA256
            or source.get("vcs_info", {}).get("commit_id") == REVISION)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the installed tracking runtime.")
    parser.add_argument("--if-installed", action="store_true",
                        help="Repair a previously installed tracking runtime during a core update.")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from kyven.runtime_checks import check_tracking, verify_torch_install

    if args.check:
        check_tracking()
        return
    try:
        package = distribution("tapnet")
    except PackageNotFoundError:
        if args.if_installed:
            return
        package = None
    subprocess.run([sys.executable, "-I", str(Path(__file__).with_name("setup_opencv.py"))],
                   check=True)
    install = [sys.executable, "-m", "pip", "--disable-pip-version-check", "install"]
    target = f"tapnet=={package.version}" if package and pinned(package) else TAPNET
    subprocess.run([*install, "opencv-python>=4.10,<5", "OpenEXR==3.4.14", "dm-tree==0.1.10",
                    "einops==0.8.2", "einshape==1.0", target], check=True)
    probe = [sys.executable, "-I", str(Path(__file__).resolve()), "--check"]
    verify_torch_install(probe, [*install, "--force-reinstall", "--no-deps", TAPNET],
                         repair_required=not pinned(distribution("tapnet")))
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)


if __name__ == "__main__":
    main()
