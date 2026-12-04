import hashlib
import io
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from kyven.errors import ErrorCode, KyvenError
from kyven.ltx_alpha import assets, managed, runtime
from kyven.models.catalog import ModelCatalog
from kyven.models.operations import ModelOperationManager
from kyven.segment.providers.registry import ProviderRegistry


def tiny(data, filename):
    return assets.Weight("Lightricks/test", "1"*40, filename, len(data), hashlib.sha256(data).hexdigest())


@pytest.mark.parametrize("download_adapter", [False, True])
@pytest.mark.parametrize("model_id", assets.IDS)
@pytest.mark.parametrize("precision", runtime.TRANSFORMERS)
def test_link_official_encoder_and_download_only_missing_weights(tmp_path, monkeypatch, download_adapter, model_id, precision):
    source = tmp_path / "my existing weights"
    models = tmp_path / "kyven-models"
    monkeypatch.setenv("KYVEN_RUNTIME_DIR", str(tmp_path / "runtime"))
    common = {}
    download_urls = []
    for role, name in runtime.files_for(model_id, precision).items():
        name = name.replace("-v2.", ".") if role == "encoder" else name
        path = source/name
        path.parent.mkdir(parents=True, exist_ok=True)
        if role != "adapter" or not download_adapter:
            path.write_bytes(role.encode())
        weight = tiny(role.encode(), name)
        if role == "adapter":
            monkeypatch.setitem(assets.ADAPTERS, model_id, weight)
        else:
            common[role] = weight
            if role == "transformer" and precision != runtime.DEFAULT_PRECISION:
                monkeypatch.setitem(assets.ALTERNATE_TRANSFORMERS, precision, weight)
    monkeypatch.setattr(assets, "COMMON", common)
    monkeypatch.setattr(managed, "install", lambda *a: runtime.directory(models) / "runtimes/private")
    monkeypatch.setattr(runtime, "library_fingerprint", lambda *a: "compute")
    monkeypatch.setattr(runtime, "text_library_fingerprint", lambda *a: "text")
    monkeypatch.setattr(runtime, "_prepare_caches", lambda folder, cfg, cancel: cfg.update(
        conditioning_key=runtime._conditioning_key(cfg), conditioning_sha256="fixture"))
    def open_weight(request, **kwargs):
        download_urls.append(request.full_url)
        assert request.get_header("Authorization") == "Bearer hf_fixture"
        return io.BytesIO(b"adapter")

    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: SimpleNamespace(open=open_weight))
    config = assets.install_bundle(models, model_id, source, download_missing=download_adapter,
                                   precision=precision, token="hf_fixture")
    adapter = assets.ADAPTERS[model_id]
    assert download_urls == ([f"https://huggingface.co/api/models/{adapter.repo}/auth-check",
                              adapter.url("resolve")] if download_adapter else [])
    assert runtime.weight_paths(config)["encoder"].name.endswith("convrot.safetensors")
    rows = assets.file_rows(source, model_id, models, precision)
    assert all(r["state"] == "present" for r in rows)
    transformer = next(r for r in rows if r["role"] == "transformer")
    assert transformer["download_url"].endswith(runtime.TRANSFORMERS[precision])
    assert runtime.weight_paths(config)["transformer"] == source / runtime.TRANSFORMERS[precision]
    path = runtime.weight_paths(config)["adapter"]
    assert path.is_relative_to(assets.managed_models(models) if download_adapter else source)
    if download_adapter:
        assert not (source / runtime.files_for(model_id)["adapter"]).exists()
    assert all(not runtime.manifest(models, other).exists() for other in assets.IDS if other != model_id)
    spec = ModelCatalog.builtin().get(model_id)
    assert spec.snapshot(models)["installed"] and spec.snapshot(models)["library_folder"] == str(source)
    assert spec.snapshot(models)["precision"] == precision
    active_manifest = runtime.manifest(models, model_id).read_bytes()
    missing_precision = next(other for other in runtime.TRANSFORMERS if other != precision)
    with pytest.raises(KyvenError, match="missing|invalid|Missing"):
        assets.install_bundle(models, model_id, source, precision=missing_precision)
    assert runtime.manifest(models, model_id).read_bytes() == active_manifest
    assert ModelCatalog.builtin().remove(model_id, models)
    assert not spec.snapshot(models)["installed"]
    assert all(p.is_file() for p in runtime.weight_paths(config).values())


def test_fresh_install_with_just_a_token_authorizes_both_repos_before_fetching(tmp_path, monkeypatch):
    models = tmp_path / "Kyven/models"
    monkeypatch.delenv("KYVEN_LTX_MODELS", raising=False)
    monkeypatch.setenv("KYVEN_RUNTIME_DIR", str(tmp_path / ".runtime"))
    monkeypatch.setattr(managed, "install", lambda *args: pytest.fail("Started installing before checking access"))
    urls = []

    def open_request(request, **kwargs):
        assert request.get_header("Authorization") == "Bearer hf_fixture"
        urls.append(request.full_url)
        if len(urls) == 1:
            return io.BytesIO()
        raise urllib.error.HTTPError(request.full_url, 403, "Forbidden", {}, None)

    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: SimpleNamespace(open=open_request))
    assert assets.preferred_source(models, runtime.CLEAN_ID) == str(models / "ltx")
    assert all(item["state"] == "download" for item in assets.file_rows(None, runtime.CLEAN_ID, models))
    with pytest.raises(KyvenError) as err:
        assets.install_bundle(models, runtime.CLEAN_ID, download_missing=True, token="hf_fixture")
    assert urls == [f"https://huggingface.co/api/models/{repo}/auth-check"
                    for repo in (assets.BASE, assets.ADAPTERS[runtime.CLEAN_ID].repo)]
    assert assets.ADAPTERS[runtime.CLEAN_ID].repo in err.value.suggested_action
    assert not models.exists() and not runtime.manifest(models, runtime.CLEAN_ID).exists()


@pytest.mark.parametrize(("precision", "manual"), [("int8", False), ("nvfp4", True), ("bf16", False)])
def test_nuke_dialog_token_and_manual_setup(tmp_path, monkeypatch, precision, manual):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "hosts/nuke"))
    from kyven_nuke import ltx_models

    models = tmp_path / "new/Kyven/models"
    monkeypatch.setattr(ltx_models.config, "models_dir", lambda: models)
    monkeypatch.setenv("KYVEN_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.delenv("KYVEN_LTX_MODELS", raising=False)
    widgets = MagicMock()
    fields, buttons = [], {}
    widgets.QComboBox.return_value.findData.return_value = 0
    widgets.QComboBox.return_value.currentData.return_value = precision
    widgets.QCheckBox.return_value.isChecked.return_value = manual

    def field(initial=""):
        widget = MagicMock()
        widget.text.return_value = initial
        fields.append(widget)
        return widget

    def button(label):
        buttons[label] = MagicMock()
        return buttons[label]

    def submit():
        token, folder = fields
        assert folder.text() == "" and not models.exists()
        buttons["Install"].setEnabled.assert_called_with(True)
        buttons["Install"].setText.assert_called_with("Verify Local Files" if manual else "Install")
        html = widgets.QTextBrowser.return_value.setHtml.call_args.args[0]
        assert runtime.TRANSFORMERS[precision] in html and "folder:transformer" in html
        token.text.return_value = "hf_fixture"
        buttons["Install"].clicked.connect.call_args.args[0]()

    widgets.QLineEdit.side_effect = field
    widgets.QPushButton.side_effect = button
    widgets.QDialog.return_value.exec.side_effect = submit
    monkeypatch.setitem(sys.modules, "PySide6", SimpleNamespace(QtCore=MagicMock(), QtGui=MagicMock(), QtWidgets=widgets))
    result = ltx_models.choose_install({"model_id": runtime.CLEAN_ID, "display_name": "Clean Plate"},
                                       precision=precision, manual=manual)
    assert result == {"source": str(models / "ltx"), "precision": precision, "download_missing": not manual,
                      "license_accepted": not manual, "hf_token": None if manual else "hf_fixture"}
    assert fields[0].clear.called


def test_download_validation_cancel_and_no_credentials_on_cdn(tmp_path, monkeypatch):
    payload = b"fixture"
    weight = tiny(payload, "adapter.safetensors")
    target = tmp_path / weight.file
    seen = []

    def open_request(request, **kwargs):
        seen.append(request)
        return io.BytesIO(payload)

    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: SimpleNamespace(open=open_request))
    with pytest.raises(KyvenError) as err:
        assets._download(weight, target, "dummy", lambda: True, lambda amount: None)
    assert err.value.code == ErrorCode.CANCELLED and not list(tmp_path.iterdir())
    with pytest.raises(KyvenError, match="SHA-256"):
        assets._download(tiny(b"changed", weight.file), target, "dummy", None, lambda amount: None)
    assert not list(tmp_path.iterdir())
    assets._download(weight, target, "dummy", None, lambda amount: None)
    assert target.read_bytes() == payload
    target.write_bytes(b"already here")
    assets._download(weight, target, "dummy", None, lambda amount: None)
    assert target.read_bytes() == b"already here"
    req = seen[-1]
    assert req.get_header("Authorization") == "Bearer dummy"
    for url, auth in (("https://cdn-lfs.hf.co/file", None), ("https://huggingface.co/path", "Bearer dummy")):
        new = assets._HubRedirect().redirect_request(req, None, 302, "Found", {}, url)
        assert new.get_header("Authorization") == auth


def test_model_operation_never_exposes_ephemeral_token(tmp_path, monkeypatch):
    entered, finish = threading.Event(), threading.Event()
    recorded = []

    def install(models_dir, model_id, source, **kwargs):
        recorded.append((source, kwargs["token"], kwargs["download_missing"]))
        entered.set()
        assert finish.wait(3)

    monkeypatch.setattr(assets, "install_bundle", install)
    manager = ModelOperationManager(ModelCatalog.builtin(), tmp_path, ProviderRegistry())
    try:
        with pytest.raises(KyvenError):
            manager.submit("download", runtime.CLEAN_ID, str(tmp_path), download_missing=True)
        op = manager.submit("download", runtime.CLEAN_ID, str(tmp_path), True, download_missing=True, hf_token="hf_test_only")
        assert entered.wait(1)
        assert manager.submit("download", runtime.CLEAN_ID, str(tmp_path), True, download_missing=True) == op
        with pytest.raises(KyvenError, match="different options"):
            manager.submit("download", runtime.CLEAN_ID, str(tmp_path))
        with pytest.raises(KyvenError, match="different options"):
            manager.submit("download", runtime.CLEAN_ID, str(tmp_path), True, download_missing=True, precision="bf16")
        assert "hf_test_only" not in json.dumps(manager.get(op)) and "hf_test_only" not in repr(manager._operations)
        finish.set()
        for _ in range(100):
            if manager.get(op)["status"] == "succeeded":
                break
            time.sleep(.01)
        assert manager.get(op)["status"] == "succeeded"
        assert recorded == [(str(tmp_path), "hf_test_only", True)]
    finally:
        finish.set()
        manager.shutdown()
