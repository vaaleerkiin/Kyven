"""Resolve the read-only, workstation-local Alpha Gen installation."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from kyven.atomic_io import replace_with_retry
from kyven.errors import ErrorCode, KyvenError
from kyven.hashing import cached_file_sha256

PROVIDER_ID = "ltx-2.5-alpha-gen"
LICENSE_NAME = "LTX-2.x Community License"
LICENSE_URL = "https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Alpha-Gen"
PREPARE_WORKER = Path(__file__).with_name("prepare_worker.py")
FILES = {
    "transformer": "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
    "encoder": "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot-v2.safetensors",
    "vae": "vae/ltx-2.5-video-vae-conv-bf16.safetensors",
    "adapter": "loras/ltx-2.5-22b-ic-lora-alpha-gen-0.9.safetensors",
}
LTX_MODULES = ("iclora", "latents", "iclora_attention", "nodes_registry",
               "tiled_fusion_plan", "tiled_fusion_sampler")


def directory(models_dir: Path) -> Path:
    root = Path(os.environ.get("KYVEN_RUNTIME_DIR", models_dir.resolve().parent / ".runtime")).resolve()
    return root / "ltx-alpha"


def library_fingerprint(core: Path, python: Path) -> str:
    files = [core / "comfyui_version.py", core / "comfy_extras/nodes_lt.py", python]
    files.extend(core / "comfy" / name for name in (
        "sd.py", "samplers.py", "model_management.py", "model_patcher.py", "text_encoders/lt.py"))
    files.extend(core / "custom_nodes" / "ComfyUI-LTXVideo" / f"{n}.py" for n in LTX_MODULES)
    site = python.parent / "Lib/site-packages"
    for package in ("torch", "comfy_aimdo", "comfy_kitchen", "transformers", "openexr"):
        files.extend(sorted(site.glob(f"{package}-*.dist-info/METADATA")))
    return hashlib.sha256("".join(cached_file_sha256(p) for p in files).encode()).hexdigest()


def text_library_fingerprint(core: Path, python: Path) -> str:
    files = [python, core / "comfyui_version.py"]
    files.extend(core / "comfy" / name for name in (
        "sd.py", "sd1_clip.py", "text_encoders/lt.py", "text_encoders/gemma4.py",
        "text_encoders/llama.py", "ldm/lightricks/embeddings_connector.py", "ops.py"))
    sites = [python.parent / "Lib/site-packages"]
    if not sites[0].is_dir():
        # A directly linked virtualenv has its interpreter in Scripts or bin.
        prefix = python.parent.parent
        sites = [prefix / "Lib/site-packages", *sorted((prefix / "lib").glob("python*/*-packages"))]
    for package in ("torch", "transformers", "tokenizers", "comfy_kitchen", "safetensors"):
        for site in sites:
            files.extend(sorted(site.glob(f"{package}-*.dist-info/METADATA")))
    return hashlib.sha256("".join(cached_file_sha256(p) for p in files).encode()).hexdigest()


def _conditioning_key(config: dict) -> str:
    # Version 1 is the worker's empty LTXV prompt recipe. The encoder includes its tokenizer JSON.
    recipe = [1, config["assets"]["encoder"]["sha256"],
              text_library_fingerprint(Path(config["core"]), Path(config["python"]))]
    return hashlib.sha256(json.dumps(recipe).encode()).hexdigest()


def bytecode_directory(folder: Path, config: dict) -> Path:
    return folder / "bytecode" / config["library_key"][:16]


def worker_command(python: str, bytecode: str | None, *, prepare: bool = False) -> list[str]:
    command = [python, "-I", "-u", "-X", "utf8"]
    if not prepare:
        command.append("-B")
    if bytecode:
        command.extend(["-X", f"pycache_prefix={bytecode}"])
    return command


def worker_environment(folder: Path, overlap: float = 0.5) -> dict[str, str]:
    return {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HOME": str(folder / "huggingface"),
            "HF_HUB_CACHE": str(folder / "huggingface/hub"), "TRITON_CACHE_DIR": str(folder / "triton"),
            "TORCH_HOME": str(folder / "torch"), "LTXV_TILED_FUSION_T_OVERLAP": str(overlap),
            "LTXV_TILED_FUSION_SKIP_W0_LAT": "1"}


@contextmanager
def conditioning_target(prompt: Path, expected_hash: str | None) -> Iterator[Path]:
    """Rebuild damaged conditioning in a sibling file, then publish the successful repair."""
    try:
        damaged = expected_hash is not None and cached_file_sha256(prompt) != expected_hash
    except FileNotFoundError:
        damaged = False  # The worker already publishes a missing prompt atomically.
    if not damaged:
        yield prompt
        return
    replacement = prompt.with_name(f".repair-{uuid.uuid4().hex}.safetensors")
    try:
        yield replacement
        replace_with_retry(replacement, prompt)
    finally:
        replacement.unlink(missing_ok=True)


def _prepare_caches(folder: Path, config: dict) -> None:
    key = _conditioning_key(config)
    prompt = folder / f"empty-{key}.safetensors"
    try:
        previous = json.loads((folder / "local.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        previous = {}
    expected = None
    if isinstance(previous, dict) and previous.get("conditioning_key") == key:
        expected = previous.get("conditioning_sha256")
    command = worker_command(config["python"], str(bytecode_directory(folder, config)), prepare=True)
    encoder = Path(config["source"]) / FILES["encoder"]
    with (tempfile.TemporaryDirectory(dir=folder, prefix=".prepare-") as work,
          conditioning_target(prompt, expected) as target):
        command.extend([str(PREPARE_WORKER), config["core"], str(encoder), str(target)])
        result = subprocess.run(
            command, cwd=work, env=worker_environment(folder), stdin=subprocess.DEVNULL, check=False,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
        if result.returncode:
            raise KyvenError(ErrorCode.DEPENDENCY_MISSING, "Could not prepare the local Alpha Gen caches.",
                             result.stdout[-4000:] or f"Worker exit code {result.returncode}", True,
                             "Check the linked Python, CUDA GPU and empty-prompt encoder, then run setup again.")
    config["conditioning_key"] = key
    config["conditioning_sha256"] = cached_file_sha256(prompt)


def _prepare_and_publish(models_dir: Path, config: dict) -> dict:
    folder = directory(models_dir)
    folder.mkdir(parents=True, exist_ok=True)
    try:
        _prepare_caches(folder, config)
        _validate_link(config)
    except (OSError, ValueError) as exc:
        raise KyvenError(ErrorCode.DEPENDENCY_MISSING, "Could not prepare the local Alpha Gen caches.",
                         str(exc), True, "Check the runtime files and write access to the Kyven cache.") from exc
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, delete=False) as stream:
        json.dump(config, stream, indent=2)
    temporary = Path(stream.name)
    try:
        replace_with_retry(temporary, folder / "local.json")
    finally:
        temporary.unlink(missing_ok=True)
    return config


def link(models_dir: Path, source: Path, core: Path | None = None,
         python: Path | None = None) -> dict:
    source = source.expanduser().resolve()
    core = (core or source.parent).resolve()
    python = (python or core.parent / "python_embeded" / "python.exe").expanduser()
    python = python.parent.resolve() / python.name  # Keep a virtualenv's interpreter symlink.
    try:
        library_key = library_fingerprint(core, python)
        assets = {}
        for role, name in FILES.items():
            path = source / name
            stat = path.stat()
            assets[role] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                            "sha256": cached_file_sha256(path)}
    except OSError as exc:
        raise KyvenError(ErrorCode.MODEL_NOT_FOUND, "Local LTX runtime or weights are missing.",
                         str(exc), True, "Check the selected models, compute library and Python paths.") from exc
    config = {"source": str(source), "core": str(core), "python": str(python),
              "library_key": library_key, "assets": assets}
    return _prepare_and_publish(models_dir, config)


def _validate_link(config: dict, *, check_conditioning: bool = True) -> None:
    for role, name in FILES.items():
        path = Path(config["source"]) / name
        stat = path.stat()
        asset = config["assets"][role]
        if (stat.st_size, stat.st_mtime_ns) != (asset["size"], asset["mtime_ns"]):
            raise ValueError(f"{path.name} changed after linking")
    if library_fingerprint(Path(config["core"]), Path(config["python"])) != config["library_key"]:
        raise ValueError("The linked compute libraries changed")
    if check_conditioning and "conditioning_key" in config and _conditioning_key(config) != config["conditioning_key"]:
        raise ValueError("The linked text encoder libraries changed")


def configuration(models_dir: Path, *, check_conditioning: bool = True) -> dict:
    try:
        config = json.loads((directory(models_dir) / "local.json").read_text(encoding="utf-8"))
        _validate_link(config, check_conditioning=check_conditioning)
        return config
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise KyvenError(ErrorCode.DEPENDENCY_MISSING, "Link the local LTX Alpha Gen files.",
                         str(exc), True, "Run kyven ltx-alpha --link-models PATH using the local models folder.") from exc


def prepare_if_installed(models_dir: Path) -> bool:
    if not (directory(models_dir) / "local.json").exists():
        return False
    config = configuration(models_dir, check_conditioning=False)
    _prepare_and_publish(models_dir, config)
    return True
