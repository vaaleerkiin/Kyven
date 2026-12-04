"""Install and share LTX adapters, and exercise recovery with tiny local distributions."""
import hashlib
import io
import json
import time
import urllib.request
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from kyven.errors import KyvenError
from kyven.ltx_alpha import assets, managed, runtime
from kyven.models.catalog import ModelCatalog
from kyven.models.operations import ModelOperationManager
from kyven.segment.providers.registry import ProviderRegistry


def zipped(entries):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    return buffer.getvalue()


@pytest.fixture
def distributions(tmp_path, monkeypatch):
    models = tmp_path / "Kyven with spaces Ж" / "models"
    monkeypatch.setenv("KYVEN_RUNTIME_DIR", str(models.parent / ".runtime"))
    monkeypatch.delenv("KYVEN_LTX_MODELS", raising=False)
    monkeypatch.setattr(managed, "WINDOWS_X64", True)
    files = set(managed.CORE_FILES) | {"comfy/" + name for name in (
        "sd.py", "samplers.py", "model_management.py", "model_patcher.py", "sd1_clip.py", "ops.py",
        "text_encoders/lt.py", "text_encoders/gemma4.py", "text_encoders/llama.py",
        "ldm/lightricks/embeddings_connector.py")}
    core = {"repo/" + name: "" for name in files | {"main.py", "web/index.html"}}
    guides = {"repo/" + name: "" for name in managed.GUIDE_FILES | {"example_workflows/sample.json"}}
    dist = "kyven_fixture-1.0.dist-info/"
    wheel = {"torch/lib/torch_cuda.dll": b"fixture", dist + "METADATA": "Metadata-Version: 2.1\nName: kyven-fixture\nVersion: 1.0\n",
             dist + "WHEEL": "Wheel-Version: 1.0\nGenerator: fixture\nRoot-Is-Purelib: true\nTag: py3-none-any\n"}
    wheel[dist + "RECORD"] = "".join(name + ",,\n" for name in (*wheel, dist + "RECORD"))
    data = {"python": zipped({"python.exe": "test placeholder", "python312._pth": "."}),
            "core": zipped(core), "guides": zipped(guides), "kyven_fixture-1.0-py3-none-any.whl": zipped(wheel)}
    lock = {"archives": {}, "wheels": {}}
    for name, content in data.items():
        group = "wheels" if name.endswith(".whl") else "archives"
        lock[group][name] = {"url": "https://fixtures.invalid/" + name, "size": len(content),
                             "sha256": hashlib.sha256(content).hexdigest()}
    lock_file = tmp_path / "lock.json"
    lock_file.write_text(json.dumps(lock))
    monkeypatch.setattr(managed, "LOCK", lock_file)
    public = []

    def open_public(url, timeout):
        assert isinstance(url, str) and url.startswith("https://fixtures.invalid/")
        name = url.rsplit("/", 1)[1]
        public.append(name)
        return io.BytesIO(data[name])

    monkeypatch.setattr(urllib.request, "urlopen", open_public)
    run_pip = runtime.run_setup
    steps = []

    def run(command, cwd, cancelled=None, **options):
        if "pip" in command:
            steps.append("install wheels")
            assert {"--no-index", "--no-deps", "--require-hashes"} <= set(command)
            run_pip(command, cwd, cancelled)  # Install only the local, tiny fixture wheel.
        elif str(runtime.PREPARE_WORKER) in command:
            steps.append("warm caches")
            cache, = (value.split("=", 1)[1] for value in command if value.startswith("pycache_prefix="))
            Path(cache).mkdir(parents=True, exist_ok=True)
            Path(command[-1]).write_bytes(Path(command[-2]).read_bytes())
        else:
            steps.append("check imports")
            assert command[-2] == "-c" and Path(command[0]).is_file()

    monkeypatch.setattr(runtime, "run_setup", run)
    return SimpleNamespace(models=models, data=data, public=public, steps=steps)


@pytest.mark.parametrize("precision", runtime.TRANSFORMERS)
def test_token_only_model_operations_install_all_adapters_and_share_the_worker(distributions, monkeypatch, precision):
    setup = distributions
    downloads, content = [], {}
    for model_id in assets.IDS:
        for role, original in assets.weights(model_id, precision).items():
            payload = original.file.encode()
            weight = assets.Weight(original.repo, original.revision, original.file,
                                   len(payload), hashlib.sha256(payload).hexdigest())
            if role == "adapter":
                monkeypatch.setitem(assets.ADAPTERS, model_id, weight)
            elif role == "transformer" and precision != runtime.DEFAULT_PRECISION:
                monkeypatch.setitem(assets.ALTERNATE_TRANSFORMERS, precision, weight)
            else:
                monkeypatch.setitem(assets.COMMON, role, weight)
            content[weight.url("resolve")] = payload

    def open_model(request, timeout):
        assert request.get_header("Authorization") == "Bearer hf_fixture"
        if request.full_url.endswith("/auth-check"):
            return io.BytesIO()
        downloads.append(request.full_url)
        return io.BytesIO(content[request.full_url])

    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: SimpleNamespace(open=open_model))
    manager = ModelOperationManager(ModelCatalog.builtin(), setup.models, ProviderRegistry())
    try:
        for mid in (runtime.CLEAN_ID, runtime.PROVIDER_ID, runtime.INPAINT_ID):
            operation = manager.submit("download", mid, license_accepted=True, download_missing=True,
                                       hf_token="hf_fixture", precision=precision)
            deadline = time.monotonic() + 15
            while manager.get(operation)["status"] in {"queued", "running"} and time.monotonic() < deadline:
                time.sleep(.025)
            assert manager.get(operation)["status"] == "succeeded", manager.get(operation)
    finally:
        manager.shutdown()
    configs = [runtime.configuration(setup.models, model_id=mid) for mid in assets.IDS]
    assert all(cfg["precision"] == precision and runtime.weight_paths(cfg)["transformer"] ==
               setup.models / "ltx" / runtime.TRANSFORMERS[precision] for cfg in configs)
    assert len({(cfg["python"], cfg["core"], cfg["conditioning_key"]) for cfg in configs}) == 1
    assert all(path.is_relative_to(setup.models / "ltx") for conf in configs for path in runtime.weight_paths(conf).values())
    assert set(downloads) == set(content) and len(downloads) == len(assets.COMMON) + len(assets.ADAPTERS)
    assert set(setup.public) == set(setup.data) and len(setup.public) == 4
    assert setup.steps == ["install wheels", "check imports", "warm caches"]
    worker = Path(configs[0]["core"])
    assert worker.is_relative_to(runtime.directory(setup.models))
    assert (worker / "comfy/sd.py").is_file() and (worker / "custom_nodes/ComfyUI-LTXVideo/LICENSE").is_file()
    assert not (worker / "main.py").exists() and not (worker / "web").exists()
    assert not (worker / "custom_nodes/ComfyUI-LTXVideo/example_workflows").exists()
    assert "hf_fixture" not in json.dumps(configs)


def test_interrupted_or_damaged_setup_can_retry_without_overwriting_a_published_runtime(distributions):
    setup = distributions
    original = setup.data["guides"]
    setup.data["guides"] = original[:-1]
    with pytest.raises(KyvenError, match="SHA-256"):
        managed.install(setup.models, lambda *args: None)
    assert not list(runtime.directory(setup.models).rglob("ready.sha256"))
    setup.data["guides"] = original
    first = managed.install(setup.models, lambda *args: None)
    assert managed.install(setup.models, lambda *args: None) == first
    assert setup.public.count("python") == setup.public.count("core") == 1
    assert setup.public.count("guides") == 2
    (first / "python/Lib/site-packages/torch/lib/torch_cuda.dll").unlink()
    repaired = managed.install(setup.models, lambda *args: None)
    assert first.is_dir() and repaired != first and managed._ready(repaired)
    assert setup.steps.count("install wheels") == 2 and len(setup.public) == 5
