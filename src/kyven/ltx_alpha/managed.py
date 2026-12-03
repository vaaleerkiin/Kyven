"""Install the private Windows LTX worker from pinned upstream distributions."""
from __future__ import annotations

import hashlib
import json
import platform
import shutil
import sys
import tempfile
import urllib.request
import uuid
import zipfile
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

from kyven.errors import ErrorCode, KyvenError
from kyven.hashing import cached_file_sha256
from kyven.ltx_alpha import runtime
from kyven.ltx_alpha.downloads import check_cancelled, store_verified

LOCK = Path(__file__).parents[1] / "resources/models/ltx_runtime_windows.json"
WINDOWS_X64 = sys.platform == "win32" and platform.machine().lower() in {"amd64", "x86_64"}
CORE_DIRS = {"comfy", "comfy_api", "comfy_config", "comfy_execution"}
CORE_FILES = {
    "LICENSE", "comfyui_version.py", "nodes.py", "node_helpers.py", "folder_paths.py",
    "latent_preview.py", "protocol.py", "app/__init__.py", "app/governance.py", "app/logger.py",
    "utils/__init__.py", "utils/ed25519.py", "utils/mime_types.py", "utils/json_util.py",
    "comfy_extras/nodes_lt.py",
}
GUIDE_FILES = {"LICENSE", *(f"{name}.py" for name in runtime.LTX_MODULES)}


def _fetch(item, target, cancelled, progress):
    check_cancelled(cancelled)
    if (target.is_file() and target.stat().st_size == item["size"]
            and cached_file_sha256(target) == item["sha256"]):
        return
    try:
        # Public runtime sources never receive the model access token.
        with urllib.request.urlopen(item["url"], timeout=45) as response:
            store_verified(response, target, item["size"], item["sha256"], cancelled, progress, replace=True)
    except OSError as exc:
        raise KyvenError(ErrorCode.DEPENDENCY_MISSING, f"Could not download {target.name}.",
                         str(exc), True, "Retry Install. Completed packages are cached by Kyven.") from exc


def _extract(archive, target, kind, cancelled):
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        for entry in source.infolist():
            check_cancelled(cancelled)
            if entry.is_dir():
                continue
            parts = PurePosixPath(entry.filename).parts
            if any(part in {"..", "/"} or ":" in part or "\\" in part for part in parts):
                raise ValueError(f"Invalid path in upstream archive: {entry.filename}")
            rel = parts if kind == "python" else parts[1:]  # GitHub archives have a repository prefix.
            if not rel:
                continue
            name = "/".join(rel)
            if kind == "core" and rel[0] not in CORE_DIRS and name not in CORE_FILES:
                continue
            if kind == "guides" and name not in GUIDE_FILES:
                continue
            out = target.joinpath(*rel)
            out.parent.mkdir(parents=True, exist_ok=True)
            with source.open(entry) as src, out.open("wb") as dest:
                shutil.copyfileobj(src, dest, length=1024**2)


def _ready(location):
    try:
        expected = (location / "ready.sha256").read_text(encoding="ascii")
        return (location / "python/Lib/site-packages/torch/lib/torch_cuda.dll").is_file() and expected == (
            runtime.library_fingerprint(location / "compute", location / "python/python.exe"))
    except (OSError, ValueError):
        return False


def environment_name(lock_bytes):
    return "win64-v1-" + hashlib.sha256(lock_bytes.replace(b"\r\n", b"\n")).hexdigest()[:16]


def install(models_dir, report, cancelled=None):
    if not WINDOWS_X64:
        raise KyvenError(ErrorCode.DEPENDENCY_MISSING, "The managed LTX worker requires Windows x64 and NVIDIA CUDA.")
    lock_bytes = LOCK.read_bytes()
    lock = json.loads(lock_bytes)
    version = environment_name(lock_bytes)
    home = runtime.directory(models_dir)
    parent = home / "runtimes"
    location = parent / version
    for existing in (location, *sorted(parent.glob(version + "-repair-*"))):
        if _ready(existing):
            return existing
    parent.mkdir(parents=True, exist_ok=True)
    total = sum(item["size"] for group in lock.values() for item in group.values())
    done = 0
    archives = {}
    wheels = []
    for group, entries in lock.items():
        for name, item in entries.items():
            filename = (unquote(urlsplit(item["url"]).path.rsplit("/", 1)[1]) if group == "wheels"
                        else name + ".zip")
            file = home / "downloads" / item["sha256"] / filename
            message = f"Preparing {name} for the LTX runtime"
            report(.76 * done / total, message)
            _fetch(item, file, cancelled, lambda n, base=done, label=message: report(.76 * (base + n) / total, label))
            done += item["size"]
            if group == "wheels":
                wheels.append((file, item["sha256"]))
            else:
                archives[name] = file
    with tempfile.TemporaryDirectory(dir=parent, prefix=".ltx-setup-") as work:
        scratch = Path(work)
        stage = scratch / "runtime"
        python = stage / "python"
        core = stage / "compute"
        report(.77, "Installing private Python and LTX compute modules")
        _extract(archives["python"], python, "python", cancelled)
        _extract(archives["core"], core, "core", cancelled)
        _extract(archives["guides"], core / "custom_nodes/ComfyUI-LTXVideo", "guides", cancelled)
        (python / "python312._pth").write_text("python312.zip\n.\nLib/site-packages\n../compute\n", encoding="ascii")
        requirements = scratch / "requirements.txt"
        requirements.write_text("".join(f"{p.as_uri()} --hash=sha256:{sha}\n" for p, sha in wheels), encoding="utf-8")
        report(.83, "Installing PyTorch CUDA and its locked dependencies")
        runtime.run_setup([sys.executable, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check", "install",
                   "--no-input", "--no-cache-dir", "--no-index", "--no-deps", "--no-compile", "--require-hashes",
                   "--only-binary=:all:", "--platform", "win_amd64", "--implementation", "cp",
                   "--python-version", "3.12", "--abi", "cp312", "--target", str(python / "Lib/site-packages"),
                   "-r", str(requirements)], scratch, cancelled)
        report(.97, "Checking the isolated LTX worker")
        probe = ("import torch, OpenEXR, comfy.sd, comfy_kitchen; "
                 "from comfy_extras.nodes_lt import LTXVConditioning; "
                 "assert torch.version.cuda is not None, 'The CUDA build of PyTorch is required'")
        runtime.run_setup([str(python / "python.exe"), "-I", "-B", "-c", probe], scratch, cancelled)
        fingerprint = runtime.library_fingerprint(core, python / "python.exe")
        (stage / "ready.sha256").write_text(fingerprint, encoding="ascii")
        if not _ready(stage):
            raise KyvenError(ErrorCode.DEPENDENCY_MISSING, "The installed LTX CUDA runtime is incomplete.")
        check_cancelled(cancelled)
        # Keep published environments usable by running jobs, including during a repair.
        if location.exists() and not _ready(location):
            location = parent / f"{version}-repair-{uuid.uuid4().hex}"
        try:
            stage.rename(location)
        except OSError:
            if not _ready(location):
                raise
    return location
