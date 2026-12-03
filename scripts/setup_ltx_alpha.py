"""Prepare a private Kyven worker offline from an existing Windows portable installation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import Distribution, distributions
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    # A standalone setup after a checkout update can precede the next wheel installation.
    sys.path.insert(0, str(ROOT / "src"))

from kyven.errors import KyvenError
from kyven.ltx_alpha import runtime

PACKAGES = (
    "torch", "torchvision", "torchsde", "numpy", "einops", "transformers", "tokenizers",
    "sentencepiece", "safetensors", "av", "scipy", "tqdm", "psutil", "Pillow", "PyYAML",
    "aiohttp", "pydantic", "comfy-aimdo", "comfy-kitchen", "blake3", "OpenEXR",
    "kornia", "spandrel",
)
CORE_DIRS = ("comfy", "comfy_api", "comfy_config", "comfy_execution")
CORE_FILES = (
    "LICENSE", "comfyui_version.py", "nodes.py", "node_helpers.py", "folder_paths.py",
    "latent_preview.py", "protocol.py", "app/__init__.py", "app/governance.py", "app/logger.py",
    "utils/__init__.py", "utils/ed25519.py", "utils/mime_types.py", "utils/json_util.py",
    "comfy_extras/nodes_lt.py",
)


def _copy_file(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    try:
        os.link(src, dest)
    except OSError:
        shutil.copy2(src, dest)


def _packages(portable: Path) -> list[Distribution]:
    site = portable / "Lib/site-packages"
    marker_env = json.loads(subprocess.check_output(
        [str(portable / "python.exe"), "-I", "-B", "-c",
         "import json; from packaging.markers import default_environment; print(json.dumps(default_environment()))"],
        text=True,
    ))
    installed = {canonicalize_name(d.metadata["Name"]): d for d in distributions(path=[str(site)])
                 if d.metadata["Name"]}
    roots = [*PACKAGES, *(n for n in ("triton-windows", "torchaudio", "comfy-angle") if n in installed)]
    pending = [(name, "") for name in roots]
    visited = set()
    selected = {}
    while pending:
        raw_name, extra = pending.pop()
        name = canonicalize_name(raw_name)
        if (name, extra) in visited:
            continue
        visited.add((name, extra))
        if name not in installed:
            raise RuntimeError(f"The local Python environment is missing {name}")
        dist = selected[name] = installed[name]
        for item in dist.requires or ():
            req = Requirement(item)
            if req.marker is None or req.marker.evaluate({**marker_env, "extra": extra}):
                pending.extend((req.name, selected_extra) for selected_extra in {"", *req.extras})
    return [selected[k] for k in sorted(selected)]


def _stage_python(portable: Path, target: Path, packages: list[Distribution]) -> None:
    for file in portable.iterdir():
        if file.is_file() and (file.suffix.lower() in {".dll", ".pyd", ".zip"}
                               or file.name in {"python.exe", "LICENSE.txt"}):
            _copy_file(file, target / file.name)
    search_path, = portable.glob("python*._pth")
    (target / search_path.name).write_text(
        f"{search_path.stem}.zip\n.\nLib/site-packages\n../compute\n", encoding="ascii")
    source_site = (portable / "Lib/site-packages").resolve()
    target_site = target / "Lib/site-packages"
    for dist in packages:
        if not dist.files:
            raise RuntimeError(f"No installed file manifest for {dist.metadata['Name']}")
        for item in dist.files:
            if ".." in item.parts or item.is_absolute() or item.suffix == ".pyc":
                continue
            src = source_site / item
            if src.is_file():
                _copy_file(src, target_site / item)


def prepare(models_dir: Path, source: Path) -> None:
    core = source.resolve().parent
    portable = core.parent / "python_embeded"
    for relative in runtime.FILES.values():
        if not (source / relative).is_file():
            raise FileNotFoundError(source / relative)
    packages = _packages(portable)
    versions = {d.metadata["Name"]: d.version for d in packages}
    key = hashlib.sha256(json.dumps(
        [1, runtime.library_fingerprint(core, portable / "python.exe"),
         runtime.text_library_fingerprint(core, portable / "python.exe"), versions,
         CORE_DIRS, CORE_FILES], sort_keys=True).encode()).hexdigest()[:16]
    parent = runtime.directory(models_dir) / "runtimes"
    parent.mkdir(parents=True, exist_ok=True)
    location = parent / key
    if not location.exists():
        print(f"Preparing the private compute runtime from {len(packages)} local packages", flush=True)
        with tempfile.TemporaryDirectory(dir=parent, prefix=".setup-") as work:
            stage = Path(work) / "runtime"
            library = stage / "compute"
            for name in CORE_DIRS:
                shutil.copytree(core / name, library / name,
                                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            for name in CORE_FILES:
                dest = library / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(core / name, dest)
            extension = Path("custom_nodes") / "ComfyUI-LTXVideo"
            (library / extension).mkdir(parents=True)
            for name in ("LICENSE", *(f"{m}.py" for m in runtime.LTX_MODULES)):
                shutil.copy2(core / extension / name, library / extension / name)
            _stage_python(portable, stage / "python", packages)
            (stage / "packages.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")
            # Validate the staged interpreter before publishing or switching installations.
            env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
            probe = ("import torch, OpenEXR, comfy.sd, comfy_kitchen; "
                     "from comfy_extras.nodes_lt import LTXVConditioning")
            subprocess.run([str(stage / "python/python.exe"), "-I", "-B", "-c", probe],
                           env=env, cwd=stage, check=True)
            try:
                stage.rename(location)
            except FileExistsError:
                if not location.is_dir():
                    raise
    print("Verifying four local weights and preparing Python bytecode and the empty prompt", flush=True)
    runtime.link(models_dir, source, location / "compute", location / "python/python.exe")
    print(f"Kyven Alpha Gen ready at {location}\nLocal weights: {source}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--models", type=Path, help="Local portable ComfyUI/models folder")
    action.add_argument("--if-installed", action="store_true", help="Refresh caches for an existing Alpha Gen link")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models", help="Kyven model root")
    args = parser.parse_args()
    try:
        if args.if_installed:
            if runtime.prepare_if_installed(args.models_dir):
                print("Alpha Gen Python bytecode and empty prompt are ready.")
        else:
            prepare(args.models_dir.resolve(), args.models.resolve())
    except KyvenError as exc:
        sys.exit(f"{exc.message}\n{exc.technical_detail}\n{exc.suggested_action}")
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Could not prepare the offline LTX worker: {exc}")
