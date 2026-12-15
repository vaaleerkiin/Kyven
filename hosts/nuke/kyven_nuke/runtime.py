"""Start and communicate with the external Kyven process."""

from __future__ import annotations

import os
import queue
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Mapping
from pathlib import Path

from kyven_nuke import config
from kyven_nuke.client import NukeKyvenClient, NukeKyvenClientError

PORT = 18788
REQUIRED_API_VERSION = 66
LEGACY_PORTS = (8765, 8766, 8767, 8768, 8769, 18768, 18769, 18770, 18771, 18772, 18773, 18774, 18775, 18776, 18777, 18778, 18779, 18780, 18781, 18782, 18783, 18784, 18785, 18786, 18787)
_server_start_lock = threading.Lock()
_runtime_install_lock = threading.RLock()
_startup_cancel: threading.Event | None = None
_stop_generation = 0
_server_state_lock = threading.RLock()
_server_state = {
    "status": "unknown",
    "message": "Server state has not been checked.",
    "started_at": None,
    "elapsed_seconds": 0.0,
}


class RuntimeInstallCancelled(RuntimeError):
    """Raised when the artist cancels an optional model runtime installation."""


class ServerStartCancelled(RuntimeError):
    """The artist stopped the server while this start was running or queued."""


class ServerPythonMissing(RuntimeError):
    """A managed Windows venv launcher cannot find its underlying Python."""

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(
            "Kyven's Python is missing. Click Start Server to repair it or run "
            f"install.cmd -RepairServer in {config.root()}. {detail}"
        )


def _runtime_probe(runtime_id: str) -> str:
    if runtime_id == "base":
        return ("from kyven.server.bootstrap import reset_inherited_dll_directory; "
                "reset_inherited_dll_directory(); import numpy, PIL, onnxruntime, cv2, OpenEXR; "
                "from kyven.runtime_checks import check_opencv; check_opencv(); "
                "from scipy.sparse.linalg import splu; import kyven.server.app")
    if runtime_id == "mage-fill":
        executable = config.runtime_dir() / "mage-fill/venv" / (
            "Scripts/python.exe" if os.name == "nt" else "bin/python")
        return ("import subprocess; subprocess.run([" + repr(str(executable)) +
                ", '-I', " + repr(str(config.root() / "scripts/setup_mage_fill.py")) +
                ", '--check'], check=True)")
    if runtime_id == "moss-fill":
        executable = config.runtime_dir() / "moss-fill/venv" / (
            "Scripts/python.exe" if os.name == "nt" else "bin/python")
        return ("import subprocess; subprocess.run([" + repr(str(executable)) +
                ", '-I', " + repr(str(config.root() / "scripts/setup_moss_fill.py")) +
                ", '--check'], check=True)")
    if runtime_id == "core":
        # Compare with this checkout's wheel, including when .venv still contains
        # an older Kyven whose SAM package passes the old native hole-fill probe.
        setup = str(config.root() / "scripts/setup_sam2.py")
        bootstrap = str(config.root() / "src/kyven/server/bootstrap.py")
        return (f"import runpy; runpy.run_path({bootstrap!r})['reset_inherited_dll_directory'](); "
                "import torch, onnxruntime, timm, cv2; from scipy.sparse.linalg import splu; "
                "from transformers import VitMatteForImageMatting; "
                f"runpy.run_path({setup!r})['check_runtime']()")
    if runtime_id == "generative-fill":
        executable = config.runtime_dir() / runtime_id / "venv" / (
            "Scripts/python.exe" if os.name == "nt" else "bin/python")
        command = _runtime_install_command(runtime_id, executable) + ["--check"]
        return f"import subprocess; subprocess.run({command!r}, check=True)"
    if runtime_id == "dlss":
        return ("from kyven.server.bootstrap import reset_inherited_dll_directory; "
                "reset_inherited_dll_directory(); import OpenEXR; assert hasattr(OpenEXR, 'File')")
    raise RuntimeError(f"Unknown Kyven model runtime: {runtime_id}")


def _runtime_install_command(runtime_id: str, executable: Path) -> list[str]:
    if runtime_id == "tracking":
        return [str(executable), str(config.root() / "scripts/setup_tracking.py")]
    if runtime_id == "mage-fill":
        return [str(executable), str(config.root() / "scripts/setup_mage_fill.py")]
    if runtime_id == "moss-fill":
        return [str(executable), str(config.root() / "scripts/setup_moss_fill.py")]
    if runtime_id in {"core", "base", "server-repair"}:
        if os.name != "nt":
            raise RuntimeError("Automatic base runtime installation currently supports Windows only.")
        managed = config.root() / ".venv/Scripts/python.exe"
        if executable.resolve() != managed.resolve():
            raise RuntimeError("Automatic setup manages the repository .venv. Remove the KYVEN_PYTHON_EXECUTABLE override before installing it.")
        shell = Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        command = [str(shell), "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                   str(config.root() / "install.ps1")]
        if runtime_id == "server-repair":
            return command + ["-RepairServer"]
        command += ["-Model", "none"]
        return command + (["-RuntimeProfile", "base"] if runtime_id == "base" else [])
    if runtime_id == "generative-fill":
        return [str(executable), str(config.root() / "scripts/setup_generative_fill.py")]
    if runtime_id == "dlss":
        return [str(executable), "-m", "pip", "install", "--disable-pip-version-check", "OpenEXR==3.4.14"]
    if runtime_id != "hq-sam2":
        raise RuntimeError(f"Unknown Kyven model runtime: {runtime_id}")
    return [str(executable), "-I", str(config.root() / "scripts/setup_sam2.py")]


def _probe_runtime(executable: Path, runtime_id: str) -> bool:
    if not executable.is_file():
        return False
    scripts = {"tracking": "setup_tracking.py", "hq-sam2": "setup_sam2.py"}
    if runtime_id in scripts:
        args = [str(config.root() / "scripts" / scripts[runtime_id]), "--check"]
    else:
        args = ["-c", _runtime_probe(runtime_id)]
    result = subprocess.run(
        [str(executable), "-I", *args],
        env=_server_environment(executable_dir=executable.parent),
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=False)
    return result.returncode == 0


def _cancel_install(cancel_requested) -> None:
    if cancel_requested is not None and cancel_requested():
        raise RuntimeInstallCancelled("Runtime installation was cancelled.")


def _wait_for_install_idle(progress_callback, cancel_requested) -> bool:
    while True:
        _cancel_install(cancel_requested)
        try:
            health = client(timeout_seconds=1.0).health()
        except (OSError, NukeKyvenClientError):
            return False
        jobs = health.get("jobs", {})
        counts = jobs.get("counts", {})
        if not jobs.get("active_job_id") and not counts.get("running") and not counts.get("queued"):
            return True
        _report_progress(progress_callback, "Waiting for active Kyven processing before installing components...")
        time.sleep(0.2)


def _terminate_installer(process) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        killer = Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32/taskkill.exe"
        subprocess.run([str(killer), "/PID", str(process.pid), "/T", "/F"], check=False,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    else:
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def _run_runtime_installer(command, progress_callback=None, cancel_requested=None) -> None:
    environment = _server_environment(executable_dir=config.python_executable().parent)
    environment["KYVEN_RUNTIME_DIR"] = str(config.runtime_dir())
    environment["KYVEN_MODELS_DIR"] = str(config.models_dir())
    if Path(command[0]).name.lower() in {"powershell.exe", "pwsh.exe"}:
        # Let PowerShell discover its own modules, including Resolve-Path.
        environment.pop("PSMODULEPATH", None)
        # A first install must find the user's Python/py launcher. The inference
        # server's minimal PATH intentionally hides those locations.
        host = Path(sys.executable)
        nuke_dir = str(host.parent).replace("\\", "/").rstrip("/").lower()
        entries = []
        for entry in os.environ.get("PATH", "").split(os.pathsep):
            normalized = entry.replace("\\", "/").rstrip("/").lower()
            if entry and not (host.name.lower().startswith("nuke") and
                             (normalized == nuke_dir or normalized.startswith(nuke_dir + "/"))):
                entries.append(entry)
        environment["PATH"] = os.pathsep.join(entries + [environment["PATH"]])
    environment.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    process = subprocess.Popen(command, cwd=str(config.root()), env=environment,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        start_new_session=os.name != "nt")
    messages = queue.Queue()
    output = deque(maxlen=100)

    def read():
        try:
            for line in process.stdout:
                messages.put(line.rstrip())
        finally:
            messages.put(None)

    reader = threading.Thread(target=read, name="kyven-runtime-log", daemon=True)
    reader.start()
    last_update = 0.0
    try:
        while True:
            _cancel_install(cancel_requested)
            try:
                line = messages.get(timeout=0.2)
            except queue.Empty:
                continue
            if line is None:
                break
            if line:
                output.append(line)
                if time.monotonic() - last_update > 0.15:
                    _report_progress(progress_callback, line[-240:])
                    last_update = time.monotonic()
        process.wait()
        _cancel_install(cancel_requested)
        if process.returncode:
            raise RuntimeError("Runtime installation failed:\n" + "\n".join(output)[-4000:])
    finally:
        _terminate_installer(process)
        reader.join(timeout=2)
        process.stdout.close()


def ensure_core_runtime(progress_callback=None, cancel_requested=None) -> bool:
    return ensure_model_runtime("core", progress_callback, cancel_requested)


def ensure_model_runtime(runtime_id: str, progress_callback=None, cancel_requested=None) -> bool:
    """Install all required components from the manager without loading them in Nuke."""
    if not runtime_id:
        return False
    while not _runtime_install_lock.acquire(timeout=0.2):
        _cancel_install(cancel_requested)
        _report_progress(progress_callback, "Waiting for another runtime installation...")
    try:
        _cancel_install(cancel_requested)
        changed = False
        if runtime_id == "mage-fill":
            changed = ensure_model_runtime("base", progress_callback, cancel_requested)
        elif runtime_id in {"generative-fill", "hq-sam2", "moss-fill", "tracking"}:
            changed = ensure_core_runtime(progress_callback, cancel_requested)
        executable = config.python_executable()
        ready = _probe_runtime(executable, runtime_id)
        _cancel_install(cancel_requested)
        if ready:
            return changed
        command = _runtime_install_command(runtime_id, executable)
        if _wait_for_install_idle(progress_callback, cancel_requested):
            stop_server()
        _report_progress(progress_callback, f"Installing required runtime: {runtime_id}...")
        _run_runtime_installer(command, progress_callback, cancel_requested)
        if not _probe_runtime(config.python_executable(), runtime_id):
            raise RuntimeError(f"Runtime {runtime_id} was installed but failed its verification.")
        _cancel_install(cancel_requested)
        return True
    finally:
        _runtime_install_lock.release()


def server_state() -> dict[str, object]:
    with _server_state_lock:
        return dict(_server_state)


def _update_server_state(status: str, message: str, started_at: float | None = None) -> None:
    with _server_state_lock:
        if started_at is not None:
            _server_state["started_at"] = started_at
        origin = _server_state.get("started_at")
        _server_state.update(
            status=status,
            message=message,
            elapsed_seconds=(time.monotonic() - float(origin)) if origin is not None else 0.0,
        )


def _report_progress(callback, message: str) -> None:
    if callback is None:
        return
    try:
        callback(message)
    except Exception:  # noqa: BLE001 - a host UI callback must not abort server startup
        return


def _check_health(current: NukeKyvenClient) -> None:
    health = current.health()
    if int(health.get("api_version", 0)) != REQUIRED_API_VERSION:
        raise NukeKyvenClientError(
            f"Kyven server API {health.get('api_version')} is incompatible; "
            f"expected {REQUIRED_API_VERSION}."
        )


def _server_environment(
    source: Mapping[str, str] | None = None,
    executable_dir: Path | None = None,
) -> dict[str, str]:
    """Build a clean process environment isolated from Nuke's DLL and Python runtime."""
    environment = {
        str(key).upper(): value for key, value in (os.environ if source is None else source).items()
    }
    for key in (
        "PYTHONHOME",
        "PYTHONPATH",
        "QT_PLUGIN_PATH",
        "QT_QPA_PLATFORM_PLUGIN_PATH",
        "QML2_IMPORT_PATH",
        "TCL_LIBRARY",
        "TK_LIBRARY",
    ):
        environment.pop(key, None)
    system_root = environment.get("SYSTEMROOT") or environment.get("WINDIR") or r"C:\Windows"
    scripts_dir = executable_dir or config.executable().parent
    environment["PATH"] = os.pathsep.join(
        (str(scripts_dir), str(Path(system_root) / "System32"), system_root)
    )
    environment["PYTHONNOUSERSITE"] = "1"
    return environment


def _startup_failure(log_path: Path, return_code: int) -> RuntimeError:
    try:
        detail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:].strip()
    except OSError:
        detail = "Server log could not be read."
    if return_code == 103 and any(marker in detail.lower() for marker in (
        "did not find executable", "no python at",
    )):
        return _missing_python(f"Exit code 103. {detail}")
    return RuntimeError(f"Kyven server exited with code {return_code}. {detail}")


def _missing_python(detail: str) -> RuntimeError:
    if os.environ.get("KYVEN_PYTHON_EXECUTABLE"):
        return RuntimeError(f"Check or remove KYVEN_PYTHON_EXECUTABLE. {detail}")
    if (os.name == "nt" and config.python_executable() == config.root() / ".venv/Scripts/python.exe"
            and (config.root() / "install.ps1").is_file()):
        return ServerPythonMissing(detail)
    return RuntimeError(detail)


def _repair_server(progress_callback, cancelled: threading.Event) -> None:
    command = _runtime_install_command("server-repair", config.python_executable())
    if not _runtime_install_lock.acquire(blocking=False):
        raise RuntimeError("Wait for the current Kyven installation to finish, then click Start Server.")
    try:
        _update_server_state("starting", "Repairing Kyven Server's Python environment...")
        _report_progress(progress_callback, "Repairing Kyven Server's Python environment...")
        _cancel_install(cancelled.is_set)
        _run_runtime_installer(command, progress_callback, cancelled.is_set)
    except RuntimeInstallCancelled as exc:
        raise ServerStartCancelled("Kyven Server repair cancelled.") from exc
    finally:
        _runtime_install_lock.release()


def _server_entrypoint(executable: Path) -> list[str]:
    checkout = config.root() / "src" / "kyven" / "server" / "bootstrap.py"
    if checkout.is_file():
        return [str(executable), "-I", "-u", str(checkout)]
    return [str(executable), "-I", "-u", "-m", "kyven.server.bootstrap"]


def client(timeout_seconds: float = 10.0) -> NukeKyvenClient:
    return NukeKyvenClient.from_token_file(config.token_file(), port=PORT,
                                         timeout_seconds=timeout_seconds)


def _listener_pids(netstat_output: str, port: int = PORT) -> tuple[int, ...]:
    """Extract Windows listener PIDs for one exact TCP port."""

    found: set[int] = set()
    suffix = f":{port}"
    for line in netstat_output.splitlines():
        fields = line.split()
        if len(fields) < 5 or fields[0].upper() != "TCP" or fields[3].upper() != "LISTENING":
            continue
        if fields[1].endswith(suffix) and fields[4].isdigit():
            found.add(int(fields[4]))
    return tuple(sorted(found))


def _listening_legacy_ports(netstat_output: str) -> tuple[int, ...]:
    candidates = set(LEGACY_PORTS)
    found: set[int] = set()
    for line in netstat_output.splitlines():
        fields = line.split()
        if len(fields) < 5 or fields[0].upper() != "TCP" or fields[3].upper() != "LISTENING":
            continue
        token = fields[1].rsplit(":", 1)[-1]
        if token.isdigit() and int(token) in candidates:
            found.add(int(token))
    return tuple(sorted(found))


def _terminate_authenticated_listener() -> None:
    """Windows fallback for an older authenticated Kyven server without shutdown API."""

    if os.name != "nt":
        raise RuntimeError("The running Kyven server does not support remote shutdown.")
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    output = subprocess.check_output(
        ["netstat", "-ano"],
        text=True,
        errors="replace",
        creationflags=creation_flags,
    )
    pids = _listener_pids(output)
    if len(pids) != 1:
        raise RuntimeError(f"Could not identify one Kyven listener on port {PORT}: {pids}")
    os.kill(pids[0], signal.SIGTERM)


def _stop_running_server(timeout_seconds: float = 10.0) -> bool:
    """Stop only a listener authenticated by Kyven's token."""
    try:
        current = client(timeout_seconds=1.0)
        health = current.health()
    except (OSError, NukeKyvenClientError):
        return False
    if health.get("service") != "kyven":
        raise RuntimeError(f"Port {PORT} is not owned by a Kyven service.")
    try:
        current.shutdown_server()
    except (OSError, NukeKyvenClientError):
        _terminate_authenticated_listener()
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            client(timeout_seconds=1.0).health()
        except (OSError, NukeKyvenClientError):
            return True
        time.sleep(0.1)
    message = f"Kyven Server did not stop within {timeout_seconds:g} seconds."
    _update_server_state("failed", message)
    raise RuntimeError(message)


def stop_server(timeout_seconds: float = 10.0) -> bool:
    """Cancel current/queued starts and stop the authenticated local service."""
    global _stop_generation
    _update_server_state("stopping", "Stopping Kyven Server...")
    with _server_state_lock:
        _stop_generation += 1
        starting = _startup_cancel
        if starting is not None:
            starting.set()
    stopped = _stop_running_server(timeout_seconds)
    message = "Kyven Server startup cancelled." if starting is not None else "Kyven Server stopped."
    _update_server_state("stopped", message if stopped or starting is not None else "Kyven Server is stopped.")
    return stopped or starting is not None


def _unload_legacy_servers() -> None:
    """Release VRAM held by authenticated Kyven servers from older API revisions."""
    ports = LEGACY_PORTS
    if os.name == "nt":
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            output = subprocess.check_output(
                ["netstat", "-ano"],
                text=True,
                errors="replace",
                creationflags=creation_flags,
            )
            ports = _listening_legacy_ports(output)
        except (OSError, subprocess.SubprocessError):
            ports = ()
    for port in ports:
        try:
            legacy = NukeKyvenClient.from_token_file(
                config.token_file(),
                port=port,
                timeout_seconds=2.0,
            )
            health = legacy.health()
            if health.get("service") == "kyven":
                legacy.unload_all()
        except (OSError, NukeKyvenClientError):
            continue


def _terminate_startup(process: subprocess.Popen) -> None:
    """Reap only the child created by this launch, never an unrelated listener."""
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def _startup_stage(log_path: Path) -> str:
    try:
        with log_path.open("rb") as log:
            log.seek(max(0, log_path.stat().st_size - 2048))
            lines = log.read().decode("utf-8", errors="replace").splitlines()
        for line in reversed(lines):
            if line.startswith("[Kyven] "):
                return line.removeprefix("[Kyven] ")
    except OSError:
        pass
    return "Initializing backend"


def _launch_server(timeout_seconds: float, progress_callback, cancelled: threading.Event) -> NukeKyvenClient:
    started_at = time.monotonic()
    _update_server_state("starting", "Checking older Kyven server processes...", started_at)
    _report_progress(progress_callback, "Starting server: checking older processes...")
    _unload_legacy_servers()
    executable = config.python_executable()
    if not executable.is_file():
        raise _missing_python(f"Kyven Python executable was not found: {executable}")
    log_path = config.runtime_dir() / "server.log"
    config.runtime_dir().mkdir(parents=True, exist_ok=True)
    if cancelled.is_set():
        raise ServerStartCancelled("Kyven Server startup cancelled.")
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with log_path.open("w", encoding="utf-8") as log:
        _update_server_state("starting", "Launching isolated Python runtime...")
        _report_progress(progress_callback, "Starting server: launching runtime...")
        process = subprocess.Popen(
            _server_entrypoint(executable) + [
                "serve", "--models-dir", str(config.models_dir()), "--device", "auto",
                "--port", str(PORT), "--token-file", str(config.token_file()),
            ],
            cwd=str(config.root()),
            env={**_server_environment(executable_dir=executable.parent),
                 "KYVEN_RUNTIME_DIR": str(config.runtime_dir())},
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            creationflags=creation_flags,
        )
    deadline = time.monotonic() + timeout_seconds
    try:
        while time.monotonic() < deadline:
            if cancelled.is_set():
                raise ServerStartCancelled("Kyven Server startup cancelled.")
            return_code = process.poll()
            if return_code is not None:
                raise _startup_failure(log_path, return_code)
            try:
                current = client(timeout_seconds=1.0)
                _check_health(current)
            except (OSError, NukeKyvenClientError) as exc:
                if "incompatible" in str(exc).lower():
                    raise RuntimeError(f"{exc} Update Kyven's backend installation. Log: {log_path}") from exc
                elapsed = time.monotonic() - started_at
                message = f"{_startup_stage(log_path)} | {elapsed:.1f}s / {timeout_seconds:g}s"
                _update_server_state("starting", message)
                _report_progress(progress_callback, message)
                time.sleep(0.2)
                continue
            if cancelled.is_set():
                raise ServerStartCancelled("Kyven Server startup cancelled.")
            elapsed = time.monotonic() - started_at
            message = f"Kyven Server is ready in {elapsed:.1f}s."
            _update_server_state("ready", message)
            _report_progress(progress_callback, message)
            return current
        raise RuntimeError(f"Kyven Server did not become ready within {timeout_seconds:g} seconds. See {log_path}")
    except Exception:
        _terminate_startup(process)
        raise


def ensure_server(timeout_seconds: float = 120.0, progress_callback=None, *,
                  confirm_repair=None) -> NukeKyvenClient:
    """Serialize starts/restarts, report progress, and clean up failed child processes."""
    global _startup_cancel
    with _server_state_lock:
        generation = _stop_generation
    try:
        existing = client(timeout_seconds=1.0)
        _check_health(existing)
        _update_server_state("ready", "Kyven Server is ready.")
        _report_progress(progress_callback, "Kyven Server is ready.")
        return existing
    except (NukeKyvenClientError, OSError):
        pass
    _report_progress(progress_callback, "Checking startup; waiting for any other Kyven launch...")
    with _server_start_lock:
        with _server_state_lock:
            if generation != _stop_generation:
                raise ServerStartCancelled("Kyven Server startup cancelled.")
        try:
            existing = client(timeout_seconds=1.0)
            _check_health(existing)
            _update_server_state("ready", "Kyven Server is ready.")
            _report_progress(progress_callback, "Kyven Server became ready while waiting.")
            return existing
        except NukeKyvenClientError as exc:
            if "incompatible" in str(exc).lower():
                _update_server_state("restarting", "Restarting outdated Kyven Server...")
                _report_progress(progress_callback, "Restarting outdated Kyven Server...")
                _stop_running_server()
        except OSError:
            pass
        cancellation = threading.Event()
        with _server_state_lock:
            if generation != _stop_generation:
                raise ServerStartCancelled("Kyven Server startup cancelled.")
            _startup_cancel = cancellation
        try:
            try:
                return _launch_server(timeout_seconds, progress_callback, cancellation)
            except ServerPythonMissing as exc:
                # Only the explicit Start Server actions can offer a repair.
                # Never install software from a background job or loop on failure.
                if confirm_repair is None or not confirm_repair(exc.detail):
                    raise
                _repair_server(progress_callback, cancellation)
                return _launch_server(timeout_seconds, progress_callback, cancellation)
        except Exception as exc:
            status = "stopped" if cancellation.is_set() else "failed"
            _update_server_state(status, str(exc))
            _report_progress(progress_callback, str(exc))
            raise
        finally:
            with _server_state_lock:
                _startup_cancel = None
