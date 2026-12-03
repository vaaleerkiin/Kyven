"""Install a Kyven-managed LTX worker with existing or downloadable weights."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    # A standalone setup after a checkout update can precede the next wheel installation.
    sys.path.insert(0, str(ROOT / "src"))

from kyven.errors import KyvenError
from kyven.ltx_alpha import runtime
from kyven.ltx_alpha.assets import install_bundle

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--models", type=Path, help="Existing weights folder, read in place")
    action.add_argument("--install", action="store_true", help="Install into Kyven storage, using HF_TOKEN for missing weights")
    action.add_argument("--if-installed", action="store_true", help="Refresh caches for linked LTX nodes")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models", help="Kyven model root")
    variants = {"alpha": runtime.PROVIDER_ID, "clean-plate": runtime.CLEAN_ID, "inpaint": runtime.INPAINT_ID}
    parser.add_argument("--variant", choices=variants, default="alpha")
    args = parser.parse_args()
    try:
        if args.if_installed:
            for model_id in variants.values():
                if runtime.prepare_if_installed(args.models_dir, model_id):
                    print(f"{model_id} is ready.")
        else:
            model_id = variants[args.variant]
            source = args.models.resolve() if args.models else None
            install_bundle(args.models_dir.resolve(), model_id, source, download_missing=args.install)
            print(f"{model_id} is ready.")
    except KyvenError as exc:
        sys.exit(f"{exc.message}\n{exc.technical_detail}\n{exc.suggested_action}")
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Could not install the Kyven LTX worker: {exc}")
