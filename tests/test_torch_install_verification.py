"""Verify native model packages across the Windows host/worker boundary."""

import os
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import SimpleNamespace

import pytest

from kyven import runtime_checks
from kyven.server import bootstrap


@pytest.mark.parametrize("torch_loads", [False, True])
def test_failed_model_check_only_repairs_when_torch_loads(monkeypatch, tmp_path, torch_loads):
    windows = tmp_path / "Windows"
    host = {"SystemRoot": str(windows), "PATH": "Nuke/plugins", "CUDA_VISIBLE_DEVICES": "0"}
    monkeypatch.setattr(runtime_checks, "os", SimpleNamespace(name="nt", pathsep=os.pathsep, environ=host))
    calls = []
    monkeypatch.setattr(bootstrap, "reset_inherited_dll_directory", lambda: calls.append("reset"))
    probe = [sys.executable, "-I", "setup.py", "--check"]
    repair = [sys.executable, "-m", "pip", "install", "--no-deps", "model"]
    torch_probe = [sys.executable, "-I", "-c", "import torch"]

    def run(command, **kwargs):
        calls.append(command)
        if command != repair:
            path = kwargs["env"]["PATH"].split(os.pathsep)
            assert path == list(map(str, (Path(sys.executable).parent, windows / "System32", windows)))
            assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "0"
        if command == torch_probe and not torch_loads:
            raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, int(command == probe and calls.count(probe) == 1))

    monkeypatch.setattr(subprocess, "run", run)
    if torch_loads:
        runtime_checks.verify_torch_install(probe, repair, repair_required=False)
        assert calls == ["reset", probe, torch_probe, repair, probe]
    else:
        with pytest.raises(subprocess.CalledProcessError):
            runtime_checks.verify_torch_install(probe, repair, repair_required=False)
        assert calls == ["reset", probe, torch_probe]
    assert host["PATH"] == "Nuke/plugins"


@pytest.mark.skipif(os.name != "nt", reason="Tests Windows DLL search state")
@pytest.mark.parametrize(("package", "script"), [
    ("HQ-SAM-2", "setup_sam2.py"), ("tapnet", "setup_tracking.py"),
])
def test_real_model_check_resets_dll_directory_before_native_imports(tmp_path, package, script):
    try:
        version(package)
    except PackageNotFoundError:
        if os.environ.get("KYVEN_REQUIRE_RELEASE_ASSETS") == "1":
            pytest.fail(f"{package} must be installed in the Windows release check")
        pytest.skip(f"Optional runtime {package} is absent")
    entry = Path(__file__).parents[1] / "scripts" / script
    harness = """
import ctypes, runpy, sys
entry, host_dir = sys.argv[1:]
kernel = ctypes.windll.kernel32
def dll_directory():
    buffer = ctypes.create_unicode_buffer(32768)
    length = kernel.GetDllDirectoryW(len(buffer), buffer)
    assert length < len(buffer)
    return buffer.value
assert kernel.SetDllDirectoryW(host_dir) and dll_directory() == host_dir
seen = set()
def observe(event, args):
    if event == 'import' and args[0] in ('torch', 'numpy', 'OpenEXR'):
        current = dll_directory()
        assert current != host_dir, (args[0], current)
        if not seen:
            assert current == '', (args[0], current)
        seen.add(args[0])
sys.addaudithook(observe)
sys.argv = [entry, '--check']
runpy.run_path(entry, run_name='__main__')
assert 'torch' in seen
"""
    result = subprocess.run([sys.executable, "-I", "-c", harness, str(entry), str(tmp_path)],
                            capture_output=True, text=True, errors="replace", timeout=180, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
