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
from kyven.ltx_alpha.downloads import check_cancelled

PROVIDER_ID = "ltx-2.5-alpha-gen"
CLEAN_ID = "ltx-2.5-clean-plate"
CLEAN_ADAPTER = "loras/ltx-2.5-22b-ic-lora-clean-plate-1.0.safetensors"
INPAINT_ID = "ltx-2.5-inpaint"
INPAINT_ADAPTER = "loras/ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors"
MANIFEST_NAMES = {PROVIDER_ID: "local.json", CLEAN_ID: "clean-plate.json", INPAINT_ID: "inpaint.json"}
TASK_NAMES = {PROVIDER_ID: "Alpha Gen", CLEAN_ID: "Clean Plate", INPAINT_ID: "Inpaint (Beta)"}
LICENSE_NAME = "LTX-2.x Community License"
LICENSE_URL = "https://huggingface.co/Lightricks/LTX-2.5-22b-IC-LoRA-Alpha-Gen"
PREPARE_WORKER = Path(__file__).with_name("prepare_worker.py")
FILES = {
    "transformer": "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
    "encoder": "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot-v2.safetensors",
    "vae": "vae/ltx-2.5-video-vae-conv-bf16.safetensors",
    "adapter": "loras/ltx-2.5-22b-ic-lora-alpha-gen-0.9.safetensors",
}
DEFAULT_PRECISION = "int8"
TRANSFORMERS = {
    DEFAULT_PRECISION: FILES["transformer"],
    "nvfp4": "diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors",
    "bf16": "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
}
LTX_MODULES = ("iclora", "latents", "iclora_attention", "nodes_registry",
               "tiled_fusion_plan", "tiled_fusion_sampler")


def directory(models_dir: Path) -> Path:
    root = Path(os.environ.get("KYVEN_RUNTIME_DIR", models_dir.resolve().parent / ".runtime")).resolve()
    return root / "ltx-alpha"


def validate_precision(precision: str) -> str:
    if not isinstance(precision, str) or precision not in TRANSFORMERS:
        raise KyvenError(ErrorCode.INVALID_REQUEST, "Choose INT8, NVFP4 or BF16 for the LTX transformer.")
    return precision


def files_for(model_id: str, precision: str = DEFAULT_PRECISION) -> dict[str, str]:
    adapters = {PROVIDER_ID: FILES["adapter"], CLEAN_ID: CLEAN_ADAPTER, INPAINT_ID: INPAINT_ADAPTER}
    if model_id not in adapters:
        raise ValueError(f"Unknown LTX model {model_id}")
    return {**FILES, "adapter": adapters[model_id], "transformer": TRANSFORMERS[validate_precision(precision)]}


def manifest(models_dir: Path, model_id: str) -> Path:
    return directory(models_dir) / MANIFEST_NAMES[model_id]


def local_paths(source: Path, model_id: str, precision: str = DEFAULT_PRECISION) -> dict[str, Path]:
    paths = {role: source / name for role, name in files_for(model_id, precision).items()}
    encoder = paths["encoder"]
    official = encoder.with_name(encoder.name.replace("-v2.safetensors", ".safetensors"))
    if not encoder.exists():
        paths["encoder"] = official
    return paths


def weight_paths(config: dict) -> dict[str, Path]:
    paths = {}
    for role, name in files_for(config.get("provider_id", PROVIDER_ID), config.get("precision", DEFAULT_PRECISION)).items():
        asset = config["assets"][role]
        paths[role] = Path(asset["path"]) if "path" in asset else Path(config["source"]) / asset.get("filename", name)
    return paths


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


def _offline_environment(base):
    env = {k: v for k, v in base.items() if k.upper() not in {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"}}
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    return env


def worker_environment(folder: Path, overlap: float = 0.5) -> dict[str, str]:
    return {**_offline_environment(os.environ),
            "HF_HOME": str(folder / "huggingface"),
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


def run_setup(command, cwd, cancelled=None, *, env=None, error="Could not prepare the Kyven LTX runtime."):
    """Run an offline install step. Terminate it before returning on cancellation."""
    env = _offline_environment(os.environ if env is None else env)
    check_cancelled(cancelled)
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            while proc.poll() is None:
                check_cancelled(cancelled)
                try:
                    proc.wait(timeout=.25)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        if proc.returncode:
            log.seek(0, os.SEEK_END)
            log.seek(max(0, log.tell() - 4000))
            raise KyvenError(ErrorCode.DEPENDENCY_MISSING, error,
                             log.read().decode("utf-8", "replace"), True,
                             "Retry Install in Model Manager. Kyven reuses verified downloads.")


def _prepare_caches(folder: Path, config: dict, cancelled=None) -> None:
    key = _conditioning_key(config)
    prompt = folder / f"empty-{key}.safetensors"
    try:
        name = MANIFEST_NAMES[config.get("provider_id", PROVIDER_ID)]
        previous = json.loads((folder / name).read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        previous = {}
    expected = None
    if isinstance(previous, dict) and previous.get("conditioning_key") == key:
        expected = previous.get("conditioning_sha256")
    command = worker_command(config["python"], str(bytecode_directory(folder, config)), prepare=True)
    encoder = weight_paths(config)["encoder"]
    with (tempfile.TemporaryDirectory(dir=folder, prefix=".prepare-") as work,
          conditioning_target(prompt, expected) as target):
        command.extend([str(PREPARE_WORKER), config["core"], str(encoder), str(target)])
        name = TASK_NAMES[config.get("provider_id", PROVIDER_ID)]
        run_setup(command, work, cancelled, env=worker_environment(folder),
                  error=f"Could not prepare the local {name} caches.")
    config["conditioning_key"] = key
    config["conditioning_sha256"] = cached_file_sha256(prompt)


def _prepare_and_publish(models_dir: Path, config: dict, *, prepared: dict | None = None,
                         cancelled=None) -> dict:
    folder = directory(models_dir)
    folder.mkdir(parents=True, exist_ok=True)
    try:
        if prepared is None:
            _prepare_caches(folder, config, cancelled)
        else:
            config.update({k: prepared[k] for k in ("conditioning_key", "conditioning_sha256")})
        _validate_link(config)
    except (OSError, ValueError) as exc:
        raise KyvenError(ErrorCode.DEPENDENCY_MISSING, "Could not prepare the local Alpha Gen caches.",
                         str(exc), True, "Check the runtime files and write access to the Kyven cache.") from exc
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, delete=False) as stream:
        json.dump(config, stream, indent=2)
    temporary = Path(stream.name)
    try:
        if cancelled and cancelled():
            raise KyvenError(ErrorCode.CANCELLED, "LTX installation cancelled.")
        replace_with_retry(temporary, manifest(models_dir, config.get("provider_id", PROVIDER_ID)))
    finally:
        temporary.unlink(missing_ok=True)
    return config


def link(models_dir: Path, source: Path, core: Path | None = None,
         python: Path | None = None, *, model_id: str = PROVIDER_ID, shared: dict | None = None,
         expected: dict | None = None, paths: dict | None = None, cancelled=None,
         precision: str = DEFAULT_PRECISION) -> dict:
    names = files_for(model_id, precision)
    if core is None and python is None:
        from kyven.ltx_alpha.assets import install_bundle
        return install_bundle(models_dir, model_id, source, cancelled=cancelled, precision=precision)
    source = source.expanduser().resolve()
    core = (core or source.parent).resolve()
    python = (python or core.parent / "python_embeded" / "python.exe").expanduser()
    python = python.parent.resolve() / python.name  # Keep a virtualenv's interpreter symlink.
    try:
        library_key = library_fingerprint(core, python)
        assets = {}
        previous_paths = weight_paths(shared) if shared else {}
        for role, path in (paths or local_paths(source, model_id, precision)).items():
            stat = path.stat()
            prior = shared["assets"][role] if shared and previous_paths[role] == path else {}
            sha = (prior["sha256"] if (prior.get("size"), prior.get("mtime_ns")) == (stat.st_size, stat.st_mtime_ns)
                   else cached_file_sha256(path))
            if expected and (stat.st_size, sha) != expected[role]:
                raise KyvenError(ErrorCode.MODEL_NOT_FOUND, f"Size or SHA-256 mismatch for {path.name}.",
                                 suggested_action="Open Model Manager to see the pinned Hugging Face file.")
            assets[role] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                            "sha256": sha}
            if not path.is_relative_to(source):
                assets[role]["path"] = str(path)
            elif path != source / names[role]:
                assets[role]["filename"] = path.relative_to(source).as_posix()
    except OSError as exc:
        raise KyvenError(ErrorCode.MODEL_NOT_FOUND, "Local LTX runtime or weights are missing.",
                         str(exc), True, "Check the selected models, compute library and Python paths.") from exc
    config = {"source": str(source), "core": str(core), "python": str(python),
              "library_key": library_key, "assets": assets, "precision": precision}
    if (core.parent / "ready.sha256").is_file() and python == core.parent / "python/python.exe":
        config["managed_runtime"] = True
    if model_id != PROVIDER_ID:
        config["provider_id"] = model_id
    prepared = None
    if shared and shared.get("conditioning_key") == _conditioning_key(config) and shared["python"] == str(python):
        folder = directory(models_dir)
        prompt = folder / f"empty-{shared['conditioning_key']}.safetensors"
        if (shared["core"] == str(core) and bytecode_directory(folder, config).is_dir() and prompt.is_file()
                and cached_file_sha256(prompt) == shared.get("conditioning_sha256")):
            prepared = shared
    return _prepare_and_publish(models_dir, config, prepared=prepared, cancelled=cancelled)


def _validate_link(config: dict, *, check_conditioning: bool = True) -> None:
    for role, path in weight_paths(config).items():
        stat = path.stat()
        asset = config["assets"][role]
        if (stat.st_size, stat.st_mtime_ns) != (asset["size"], asset["mtime_ns"]):
            raise ValueError(f"{path.name} changed after linking")
    if library_fingerprint(Path(config["core"]), Path(config["python"])) != config["library_key"]:
        raise ValueError("The linked compute libraries changed")
    if config.get("managed_runtime"):
        root = Path(config["core"]).parent
        if ((root / "ready.sha256").read_text(encoding="ascii") != config["library_key"]
                or not (root / "python/Lib/site-packages/torch/lib/torch_cuda.dll").is_file()):
            raise ValueError("The managed CUDA runtime needs repair")
    if check_conditioning and "conditioning_key" in config and _conditioning_key(config) != config["conditioning_key"]:
        raise ValueError("The linked text encoder libraries changed")


def configuration(models_dir: Path, *, check_conditioning: bool = True, model_id: str = PROVIDER_ID) -> dict:
    try:
        config = json.loads(manifest(models_dir, model_id).read_text(encoding="utf-8"))
        if config.get("provider_id", PROVIDER_ID) != model_id:
            raise ValueError("The linked LTX adapter is for a different task")
        _validate_link(config, check_conditioning=check_conditioning)
        return config
    except (OSError, KeyError, TypeError, ValueError) as exc:
        name = TASK_NAMES.get(model_id, model_id)
        raise KyvenError(ErrorCode.DEPENDENCY_MISSING, f"Install or repair LTX {name} in Kyven Model Manager.",
                         str(exc), True, "Open Kyven Model Manager and click Install for this LTX model.") from exc


def prepare_if_installed(models_dir: Path, model_id: str = PROVIDER_ID) -> bool:
    if not manifest(models_dir, model_id).exists():
        return False
    config = configuration(models_dir, check_conditioning=False, model_id=model_id)
    _prepare_and_publish(models_dir, config)
    return True
