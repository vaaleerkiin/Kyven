"""Launcher tests avoid opening a browser, a listener or a GPU worker."""
import json
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from kyven.alpha_web import __main__ as launch
from kyven.client import KyvenClient
from kyven.server.app import SERVER_API_VERSION

WEB_URL = f"http://127.0.0.1:18789/#{'a' * 43}"
WEB_HEALTH = (200, "", b'{"service":"kyven-alpha-web"}')


@pytest.mark.parametrize("jobs", [
    {}, {"counts": {"running": 0}}, {"counts": {"running": 1, "queued": 0}},
    {"counts": {"running": 0, "queued": 1}},
    {"counts": {"running": 0, "queued": 0}, "active_job_id": "busy"},
])
def test_restart_refuses_busy_or_unknown_queue(tmp_path, monkeypatch, jobs):
    client = Mock()
    client.health.return_value = {"jobs": jobs}
    monkeypatch.setattr(launch, "_connect", Mock(return_value=client))
    with pytest.raises(RuntimeError, match="busy"):
        launch.restart_backend(tmp_path)
    client.shutdown_server.assert_not_called()


def test_restart_waits_for_confirmed_shutdown(tmp_path, monkeypatch):
    client = Mock()
    client.health.return_value = {"jobs": {"counts": {"running": 0, "queued": 0}, "active_job_id": None}}
    client.shutdown_server.return_value = {"status": "stopping"}
    monkeypatch.setattr(launch, "_connect", Mock(return_value=client))
    monkeypatch.setattr(launch, "time", SimpleNamespace(sleep=Mock()))
    probe = Mock(side_effect=[ConnectionResetError(), (401, "Kyven/0.1", b""), None])
    monkeypatch.setattr(launch, "_probe", probe)
    launch.restart_backend(tmp_path)
    client.shutdown_server.assert_called_once_with()
    assert probe.call_count == 3
    monkeypatch.setattr(launch, "_probe", Mock(return_value=(401, "Kyven/0.1", b"")))
    with pytest.raises(RuntimeError, match="still listening"):
        launch.restart_backend(tmp_path)


def test_restart_preserves_the_original_stopped_journal(tmp_path):
    path = tmp_path / "alpha-web.queue.json"
    original = json.dumps({"version": 1, "jobs": [{"status": "cancelled"}, {"status": "succeeded"}]})
    path.write_text(original)
    launch._backup_queue(path)
    backup, = tmp_path.glob("*.json.bak")
    assert path.read_text() == backup.read_text() == original


@pytest.mark.parametrize("data", [b'{"version":1,"jobs":[{"status":"running"}]}', b"{}", b"broken"])
def test_restart_never_stops_a_server_with_an_unfinished_or_unreadable_journal(tmp_path, monkeypatch, data):
    monkeypatch.setenv("KYVEN_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(launch, "_probe", Mock(return_value=None))
    stop = Mock()
    monkeypatch.setattr(launch, "restart_backend", stop)
    journal = tmp_path / "alpha-web.queue.json"
    journal.write_bytes(data)
    assert launch.main(["--restart-server", "--no-browser"]) == 1
    assert journal.read_bytes() == data
    stop.assert_not_called()


@pytest.mark.parametrize("port", [18789, 18790])
def test_restart_refuses_live_web_launchers(tmp_path, monkeypatch, port):
    monkeypatch.setenv("KYVEN_RUNTIME_DIR", str(tmp_path))
    (tmp_path / "alpha-web.url").write_text(WEB_URL)
    monkeypatch.setattr(launch, "_probe", lambda p, path: WEB_HEALTH if p == 18789 else None)
    stop = Mock()
    monkeypatch.setattr(launch, "restart_backend", stop)
    assert launch.main(["--restart-server", "--no-browser", "--port", str(port)]) == 1
    stop.assert_not_called()


def test_legacy_checkout_installs_only_ocio_even_when_reopening(monkeypatch, tmp_path):
    (tmp_path / "alpha-web.url").write_text(WEB_URL)
    monkeypatch.setenv("KYVEN_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(launch, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "prefix", str(tmp_path / ".venv"))
    monkeypatch.setattr(launch, "_probe", Mock(return_value=WEB_HEALTH))
    missing = ModuleNotFoundError("missing", name="PyOpenColorIO")
    load = Mock(side_effect=[missing, object(), object()])
    monkeypatch.setattr(launch, "importlib", SimpleNamespace(import_module=load, invalidate_caches=Mock()))
    install = Mock()
    monkeypatch.setattr(subprocess, "run", install)
    for _ in range(2):
        assert launch.main(["--ensure-ocio", "--no-browser"]) == 0
    install.assert_called_once()
    command = install.call_args.args[0]
    assert command[:5] == [sys.executable, "-I", "-m", "pip", "install"]
    assert "--no-deps" in command and "--only-binary=:all:" in command
    assert command[-1] == "opencolorio==2.4.2"
    assert (tmp_path / "alpha-web.url").read_text() == WEB_URL


def test_missing_ocio_never_installs_outside_checkout_and_tolerates_offline(
    monkeypatch, tmp_path, capsys,
):
    monkeypatch.setattr(launch, "ROOT", tmp_path)
    missing = ModuleNotFoundError("missing", name="PyOpenColorIO")
    monkeypatch.setattr(launch, "importlib", SimpleNamespace(import_module=Mock(side_effect=missing)))
    install = Mock(side_effect=subprocess.CalledProcessError(1, ["pip"]))
    monkeypatch.setattr(subprocess, "run", install)
    launch._ensure_ocio()
    install.assert_not_called()
    monkeypatch.setattr(sys, "prefix", str(tmp_path / ".venv"))
    launch._ensure_ocio()
    install.assert_called_once()
    assert "Only sRGB and Linear Rec.709" in capsys.readouterr().err


def test_reuses_compatible_kyven(monkeypatch, tmp_path):
    (tmp_path / "server.token").write_text("a" * 42)
    monkeypatch.setattr(launch, "_probe", Mock(return_value=(401, "Kyven/0.1", b"")))
    child = Mock()
    monkeypatch.setattr(launch.subprocess, "Popen", child)
    health = {"service": "kyven", "api_version": SERVER_API_VERSION}
    monkeypatch.setattr(KyvenClient, "health", Mock(return_value=health))
    client = launch.ensure_backend(tmp_path)
    assert client.base_url == "http://127.0.0.1:18788"
    assert client.token == "a" * 42
    health["api_version"] -= 1
    with pytest.raises(RuntimeError, match="Incompatible"):
        launch.ensure_backend(tmp_path)
    child.assert_not_called()


def test_other_service_never_receives_token(monkeypatch, tmp_path):
    monkeypatch.setattr(launch, "_probe", Mock(return_value=(401, "Other", b"")))
    auth = Mock()
    monkeypatch.setattr(KyvenClient, "from_token_file", auth)
    with pytest.raises(RuntimeError, match="18788"):
        launch.ensure_backend(tmp_path)
    auth.assert_not_called()


def test_cold_start_uses_checkout_bootstrap(monkeypatch, tmp_path):
    backend = Mock()
    connect = Mock(side_effect=[None, backend])
    monkeypatch.setattr(launch, "_connect", connect)
    child = Mock()
    child.return_value.poll.return_value = None
    monkeypatch.setattr(launch.subprocess, "Popen", child)
    assert launch.ensure_backend(tmp_path) is backend
    command = child.call_args.args[0]
    assert command[:4] == [sys.executable, "-I", "-u",
                           str(launch.ROOT / "src/kyven/server/bootstrap.py")]
    assert command[-4:] == ["--port", "18788", "--token-file", str(tmp_path / "server.token")]
    child.return_value.terminate.assert_not_called()


@pytest.mark.parametrize("headless", [True, False])
def test_web_link_lifetime_and_interrupt(monkeypatch, tmp_path, capsys, headless):
    monkeypatch.setenv("KYVEN_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setenv("no_proxy", "")
    monkeypatch.setattr(launch, "_probe", Mock(return_value=None))
    monkeypatch.setattr(launch, "ensure_backend", Mock())
    browser = Mock(return_value=True)
    monkeypatch.setattr(launch.webbrowser, "open", browser)
    link = tmp_path / "alpha-web.url"

    def interrupt():
        assert link.read_text() == WEB_URL
        raise KeyboardInterrupt

    web = MagicMock()
    server = web.return_value.__enter__.return_value
    server.url = WEB_URL
    server.serve_forever.side_effect = interrupt
    monkeypatch.setitem(sys.modules, "kyven.alpha_web.app", SimpleNamespace(WebServer=web))
    assert launch.main(["--no-browser"] if headless else []) == 0
    web.return_value.__exit__.assert_called_once()
    assert not link.exists()
    assert "a" * 43 not in capsys.readouterr().out
    if headless:
        browser.assert_not_called()
    else:
        browser.assert_called_once_with(WEB_URL)


def test_reopen_only_trusted_loopback_link(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("KYVEN_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(launch, "_probe", Mock(return_value=WEB_HEALTH))
    backend = Mock()
    monkeypatch.setattr(launch, "ensure_backend", backend)
    browser = Mock(return_value=True)
    monkeypatch.setattr(launch.webbrowser, "open", browser)
    link = tmp_path / "alpha-web.url"
    for bad in (WEB_URL.replace("127.0.0.1", "localhost.example"), WEB_URL + "\n",
                WEB_URL.replace("18789", "9999"), "file:///test"):
        link.write_text(bad)
        assert launch.main([]) == 1
    link.write_text(WEB_URL)
    assert launch.main([]) == 0
    assert link.read_text() == WEB_URL
    browser.assert_called_once_with(WEB_URL)
    backend.assert_not_called()
    out, err = capsys.readouterr()
    assert "a" * 43 not in out + err
