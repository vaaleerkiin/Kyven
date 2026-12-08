"""One private ComfyUI process per queued MiniMax job."""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from kyven.errors import ErrorCode, KyvenError
from kyven.minimax_h3.graph import WEIGHTS

HERE = Path(__file__).parent
DEFAULT_HOME = HERE.parents[2] / ".runtime" / "minimax-h3"
OPENER = build_opener(ProxyHandler({}))


def _dependency_error(detail):
    return KyvenError(ErrorCode.DEPENDENCY_MISSING, "The local MiniMax H3 runtime is incomplete.",
                     str(detail), True, "Check the MiniMax H3 setup guide and finish downloading the five weights.")


@dataclass(frozen=True)
class MiniMaxRuntime:
    home: Path
    python: Path
    cpu_vae: bool = False
    conservative_offload: bool = False

    @classmethod
    def resolve(cls):
        home = Path(os.environ.get("KYVEN_MINIMAX_HOME", DEFAULT_HOME)).expanduser().resolve()
        python = os.environ.get("KYVEN_MINIMAX_PYTHON")
        try:
            options_path = home / "runtime.json"
            options = json.loads(options_path.read_text(encoding="utf-8")) if options_path.is_file() else {}
            python = python or options.get("python")
            cpu_vae = os.environ.get("KYVEN_MINIMAX_CPU_VAE", str(int(bool(options.get("cpu_vae"))))) == "1"
            conservative = os.environ.get("KYVEN_MINIMAX_CONSERVATIVE",
                                          str(int(bool(options.get("conservative_offload"))))) == "1"
            if not python:
                python = home / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            path = Path(python).expanduser().resolve()
        except (ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
            raise _dependency_error(exc) from exc
        return cls(home, path, cpu_vae, conservative)

    def signature(self):
        comfy = self.home / "ComfyUI"
        files = [self.python, comfy / "main.py", comfy / "comfy_extras/nodes_minimax_h3.py",
                 comfy / "custom_nodes/ComfyUI-ClipProj/clipproj_projection.py"]
        files.extend(comfy / "models" / folder / name for folder, name in WEIGHTS.items())
        signature = [("cpu_vae", self.cpu_vae), ("conservative_offload", self.conservative_offload)]
        for path in files:
            try:
                stat = path.stat()
                if not path.is_file() or stat.st_size == 0:
                    raise OSError("Missing or empty file")
            except OSError as exc:
                raise _dependency_error(path) from exc
            signature.append((str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        return signature

    @contextmanager
    def launch(self, scratch, token):
        comfy = self.home / "ComfyUI"
        directories = {key: scratch / key for key in ("input", "output", "temp", "user", "static", "plugins")}
        for folder in directories.values():
            folder.mkdir()
        plugin = directories["plugins"] / "KyvenH3"
        plugin.mkdir()
        shutil.copyfile(HERE / "tensors.py", plugin / "__init__.py")
        extra = scratch / "paths.json"
        extra.write_text(json.dumps({"kyven": {"custom_nodes": str(directories["plugins"])}}), encoding="utf-8")
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        args = [str(self.python), "-B", str(HERE / "bootstrap.py"), str(self.home),
                "--listen", "127.0.0.1", "--port", str(port), "--disable-auto-launch", "--disable-api-nodes",
                "--disable-all-custom-nodes", "--whitelist-custom-nodes", "ComfyUI-ClipProj", "KyvenH3",
                "--extra-model-paths-config", str(extra), "--front-end-root", str(directories["static"]),
                "--input-directory", str(directories["input"]), "--output-directory", str(directories["output"]),
                "--temp-directory", str(directories["temp"]), "--user-directory", str(directories["user"]),
                "--database-url", "sqlite:///:memory:", "--reserve-vram", "1.25", "--cache-ram", "6", "12"]
        if self.cpu_vae:
            args.append("--cpu-vae")
        if self.conservative_offload:
            args.extend(["--disable-dynamic-vram", "--disable-async-offload", "--disable-pinned-memory", "--lowvram"])
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONFAULTHANDLER": "1"}
        env.update(TEMP=str(directories["temp"]), TMP=str(directories["temp"]), TMPDIR=str(directories["temp"]),
                   TORCHINDUCTOR_CACHE_DIR=str(scratch / "inductor"), TRITON_CACHE_DIR=str(scratch / "triton"))
        log = scratch / "comfy.log"
        with log.open("wb") as stream:
            try:
                process = subprocess.Popen(args, cwd=comfy, env=env, stdin=subprocess.DEVNULL,
                                           stdout=stream, stderr=subprocess.STDOUT,
                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except OSError as exc:
                raise _dependency_error(exc) from exc
            worker = LocalComfy(port, process, log)
            try:
                worker.ready(token)
                yield worker
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()


class LocalComfy:
    def __init__(self, port, process, log):
        self.base = f"http://127.0.0.1:{port}"
        self.process = process
        self.log = log

    def request(self, route, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        message = Request(self.base + route, data=data, headers={"Content-Type": "application/json"})
        try:
            with OPENER.open(message, timeout=5) as response:
                return json.load(response)
        except HTTPError as exc:
            detail = exc.read(8000).decode(errors="replace")
            raise self.failure(detail) from exc

    def failure(self, message):
        with self.log.open("rb") as stream:
            stream.seek(max(0, self.log.stat().st_size - 24000))
            tail = stream.read().decode(errors="replace")
        fatal = tail.rfind("Windows fatal exception")
        tail = tail[fatal:fatal + 6500] if fatal >= 0 else tail[-7000:]
        exit_code = self.process.poll()
        status = f"ComfyUI exit code: {exit_code}\n" if exit_code is not None else ""
        detail = f"{message}\n{status}{tail}".strip()
        oom = any(word in detail.lower() for word in ("out of memory", "allocate memory", "paging file"))
        return KyvenError(ErrorCode.INFERENCE_FAILED,
                         "MiniMax H3 ran out of memory." if oom else "The local MiniMax H3 worker failed.",
                         detail, True, "Reduce Working Long Edge or Temporal Window and retry." if oom
                         else "Check the local runtime and checkpoint versions.")

    def ready(self, token):
        deadline = time.monotonic() + 150
        while time.monotonic() < deadline:
            token.raise_if_cancelled()
            if self.process.poll() is not None:
                raise self.failure("ComfyUI exited while starting.")
            try:
                self.request("/system_stats")
                return
            except OSError:
                time.sleep(.25)
        raise self.failure("ComfyUI startup timed out.")

    def generate(self, graph, token):
        token.raise_if_cancelled()
        try:
            prompt_id = self.request("/prompt", {"prompt": graph})["prompt_id"]
            while True:
                token.raise_if_cancelled()
                if self.process.poll() is not None:
                    raise self.failure("ComfyUI exited during inference.")
                history = self.request(f"/history/{prompt_id}").get(prompt_id)
                if history:
                    if not history["status"]["completed"]:
                        raise self.failure(json.dumps(history["status"])[-5000:])
                    return
                time.sleep(.5)
        except (OSError, ValueError, KeyError) as exc:
            raise self.failure(str(exc)) from exc
