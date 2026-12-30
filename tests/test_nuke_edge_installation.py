"""Verify the shipped native nodes without loading Nuke or downloading WAFT."""

import hashlib
import json
import runpy
import shutil
import struct
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT / "hosts/nuke"
NATIVE = Path("native/16.0/win64")
PLUGINS = ("KyvenSmartEdgeExtend", "KyvenForegroundRecovery")
WAFT = Path("plugins/Cattery/WAFT")


@pytest.mark.parametrize("name", PLUGINS)
def test_native_edge_binary_is_a_real_x64_nuke_dll(name):
    # Inspect as data on every platform. An LFS pointer or a renamed captions
    # DLL must not pass merely because the file exists.
    path = HOST / NATIVE / f"{name}.dll"
    data = path.read_bytes()
    assert data.startswith(b"MZ"), path
    pe, = struct.unpack_from("<I", data, 0x3C)
    assert data[pe:pe + 4] == b"PE\0\0"
    machine, = struct.unpack_from("<H", data, pe + 4)
    flags, = struct.unpack_from("<H", data, pe + 22)
    assert machine == 0x8664 and flags & 0x2000  # AMD64, IMAGE_FILE_DLL
    assert b"ddimage.dll\0" in data.lower()
    assert name.encode("ascii") + b"\0" in data


@pytest.fixture
def isolated_host(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "src"))
    monkeypatch.syspath_prepend(str(HOST))
    import kyven_nuke
    from kyven_nuke import viewer_captions

    # Resolve only the binaries installed in this fixture, even on a workstation
    # with more Nuke versions. Do not change the interpreter's actual platform.
    lookup = tmp_path / "hosts/nuke/kyven_nuke/viewer_captions.py"
    monkeypatch.setattr(viewer_captions, "__file__", str(lookup))
    monkeypatch.setattr(viewer_captions, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(kyven_nuke, "repair_segment_nodes", Mock())
    monkeypatch.setattr(kyven_nuke, "repair_dlss_nodes", Mock())
    nuke = Mock(
        spec=["menu", "root", "addUpdateUI", "addKnobChanged", "addOnScriptLoad", "allNodes",
              "pluginAddPath", "pluginPath", "createNode", "NUKE_VERSION_MAJOR",
              "NUKE_VERSION_MINOR", "GUI"],
        NUKE_VERSION_MAJOR=16, NUKE_VERSION_MINOR=0, GUI=True,
    )
    nuke.allNodes.return_value = []
    paths = []
    nuke.pluginAddPath.side_effect = paths.append
    nuke.pluginPath.return_value = paths
    monkeypatch.setitem(sys.modules, "nuke", nuke)
    installed = lookup.parents[1] / NATIVE
    installed.mkdir(parents=True)
    return nuke, installed, viewer_captions


@pytest.mark.parametrize("name", PLUGINS)
def test_bootstrap_finds_either_plugin_without_captions(isolated_host, name):
    nuke, installed, lookup = isolated_host
    shutil.copyfile(HOST / NATIVE / f"{name}.dll", installed / f"{name}.dll")
    runpy.run_path(str(HOST / "init.py"))
    assert lookup.plugin_directory(nuke, name) == installed
    assert nuke.pluginPath().count(installed.as_posix()) == 1
    assert (ROOT / WAFT).as_posix() in nuke.pluginPath()


@pytest.mark.parametrize("major,minor", [(15, 0), (15, 1), (16, 1)])
def test_bootstrap_never_falls_back_to_another_abi(isolated_host, major, minor):
    nuke, installed, lookup = isolated_host
    shutil.copytree(HOST / NATIVE, installed, dirs_exist_ok=True)
    nuke.NUKE_VERSION_MAJOR, nuke.NUKE_VERSION_MINOR = major, minor
    runpy.run_path(str(HOST / "init.py"))
    assert all(lookup.plugin_directory(nuke, name) is None for name in PLUGINS)
    assert installed.as_posix() not in nuke.pluginPath()


def test_installed_menu_creates_native_edge_nodes(isolated_host):
    nuke, installed, _ = isolated_host
    shutil.copytree(HOST / NATIVE, installed, dirs_exist_ok=True)
    runpy.run_path(str(HOST / "init.py"))
    runpy.run_path(str(HOST / "menu.py"))
    menu = nuke.menu.return_value.addMenu.return_value
    commands = {c.args[0]: c.args[1] for c in menu.addCommand.call_args_list}
    commands["Smart Edge Extend"]()
    nuke.createNode.assert_called_once_with("KyvenSmartEdgeExtend", inpanel=True)
    assert commands["Foreground Recovery"] == 'nuke.createNode("KyvenForegroundRecovery")'
    assert commands["WAFT SmartVector"] == 'nuke.createNode("WAFT")'
    assert nuke.pluginPath().count(installed.as_posix()) == 1


def test_portable_release_keeps_abi_paths_and_waft_helpers(tmp_path):
    release = runpy.run_path(str(ROOT / "scripts/package_release.py"))
    checkout = tmp_path / "clean checkout"
    shutil.copytree(HOST, checkout / "hosts/nuke", ignore=shutil.ignore_patterns("__pycache__"))
    for name in release["ROOT_FILES"]:
        shutil.copyfile(ROOT / name, checkout / name)
    # The complete model/worker integrity checks live in test_dlss_distribution.
    # Keep this packaging check runnable on a source clone with LFS pointers.
    dlss = checkout / "src/kyven/resources/dlss/windows_x64"
    dlss.mkdir(parents=True)
    (dlss / "manifest.json").write_text('{"sha256": {}}', encoding="utf-8")
    waft = checkout / WAFT
    shutil.copytree(ROOT / WAFT, waft, ignore=shutil.ignore_patterns("*.cat", "__pycache__"))
    models = {}
    for name in ("WAFT.cat", "WAFT_FP32.cat"):
        data = name.encode("ascii")
        (waft / name).write_bytes(data)
        models[name] = {"size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    (waft / "model-manifest.json").write_text(json.dumps({"models": models}), encoding="utf-8")
    archive = release["package_release"](checkout, tmp_path / "Kyven.zip")
    with zipfile.ZipFile(archive) as package:
        paths = [Path("hosts/nuke") / NATIVE / f"{name}.dll" for name in PLUGINS]
        paths.extend(Path("hosts/nuke") / name for name in (
            "init.py", "menu.py", "kyven_nuke/viewer_captions.py", "kyven_nuke/edge_node.py",
        ))
        paths.extend(WAFT / name for name in (
            "WAFT.gizmo", "cat.json", "cattery_waft.py", "waft_project_color.py",
        ))
        for path in paths:
            assert package.read("Kyven/" + path.as_posix()) == (ROOT / path).read_bytes()
