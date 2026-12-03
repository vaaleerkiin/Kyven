from __future__ import annotations

import ctypes
import json
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from kyven import cli
from kyven.server.bootstrap import reset_inherited_dll_directory


class ServerBootstrapTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows DLL search behavior")
    def test_reset_inherited_dll_directory_is_idempotent(self) -> None:
        reset_inherited_dll_directory()
        reset_inherited_dll_directory()


def test_native_vram_uses_first_visible_device_and_64_bit_size(monkeypatch):
    def device(pointer, ordinal):
        assert ordinal == 0
        ctypes.cast(pointer, ctypes.POINTER(ctypes.c_int))[0] = 3
        return 0

    def total(pointer, selected):
        assert selected.value == 3
        ctypes.cast(pointer, ctypes.POINTER(ctypes.c_size_t))[0] = 12288 * 1024**2
        return 0

    driver = SimpleNamespace(cuInit=Mock(return_value=0), cuDeviceGet=Mock(side_effect=device),
                             cuDeviceTotalMem_v2=Mock(side_effect=total))
    if os.name == "nt":
        monkeypatch.setattr(ctypes, "WinDLL", lambda *args, **kwargs: driver)
    else:
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(ctypes, "CDLL", lambda name: driver)
    assert cli._cuda_driver_vram_mb() == 12288
    driver.cuInit.return_value = 100
    assert cli._cuda_driver_vram_mb() is None
    driver.cuDeviceGet.assert_called_once()


def test_vram_retains_pytorch_fallback(monkeypatch):
    cuda = SimpleNamespace(is_available=Mock(return_value=True), get_device_properties=Mock(
        return_value=SimpleNamespace(total_memory=8192 * 1024**2)))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(cli, "_cuda_driver_vram_mb", lambda: 16384)
    assert cli._available_vram_mb() == 16384
    cuda.is_available.assert_not_called()
    monkeypatch.setattr(cli, "_cuda_driver_vram_mb", lambda: None)
    assert cli._available_vram_mb() == 8192
    cuda.get_device_properties.assert_called_once_with(0)
    cuda.is_available.return_value = False
    assert cli._available_vram_mb() is None


def test_model_list_probes_vram_once(monkeypatch, tmp_path, capsys):
    probe = Mock(return_value=8192)
    monkeypatch.setattr(cli, "_available_vram_mb", probe)
    assert cli.main(["models", "list", "--models-dir", str(tmp_path)]) == 0
    assert len(json.loads(capsys.readouterr().out)["models"]) > 1
    probe.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
