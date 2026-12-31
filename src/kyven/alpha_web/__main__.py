"""Launch Alpha Gen in a browser using the shared local Kyven Server."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import webbrowser
from http.client import HTTPConnection, HTTPException
from pathlib import Path

from kyven.client import KyvenClient

ROOT = Path(__file__).resolve().parents[3]
BACKEND_PORT = 18788
WEB_PORT = 18789
OCIO_PACKAGE = "opencolorio==2.4.2"


def _ensure_ocio() -> None:
    """Upgrade pre-Alpha Web checkouts without reinstalling Kyven or its workers."""
    try:
        importlib.import_module("PyOpenColorIO")
        return
    except ImportError as exc:
        if exc.name != "PyOpenColorIO":
            print(f"Could not load OpenColorIO. {exc}", file=sys.stderr)
            return
    if sys.prefix == sys.base_prefix or Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        print(f"Install {OCIO_PACKAGE} in this environment for camera profiles.", file=sys.stderr)
        return
    print(f"Installing {OCIO_PACKAGE} in Kyven's .venv for camera color spaces...", flush=True)
    try:
        subprocess.run(
            [sys.executable, "-I", "-m", "pip", "install", "--no-input",
             "--disable-pip-version-check", "--only-binary=:all:", "--no-deps",
             "--retries", "1", "--timeout", "15", OCIO_PACKAGE],
            check=True,
        )
        importlib.invalidate_caches()
        importlib.import_module("PyOpenColorIO")
    except (OSError, ImportError, subprocess.CalledProcessError) as exc:
        print(f"OpenColorIO unavailable. {exc}\n"
              "Only sRGB and Linear Rec.709 are available. Retry with alpha-web.cmd.",
              file=sys.stderr)


def _probe(port: int, path: str) -> tuple[int, str, bytes] | None:
    probe = HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        probe.request("GET", path)
        response = probe.getresponse()
        return response.status, response.getheader("Server", ""), response.read(1024)
    except ConnectionRefusedError:
        return None
    finally:
        probe.close()


def _connect(runtime: Path) -> KyvenClient | None:
    # Check the service before sending a bearer token to a possibly occupied port.
    response = _probe(BACKEND_PORT, "/v1/health")
    if response is None:
        return None
    if response[0] != 401 or not response[1].startswith("Kyven/"):
        raise RuntimeError(f"Another service is using port {BACKEND_PORT}.")
    from kyven.server.app import SERVER_API_VERSION

    client = KyvenClient.from_token_file(runtime / "server.token", port=BACKEND_PORT)
    health = client.health()
    if (not isinstance(health, dict) or health.get("service") != "kyven"
            or health.get("api_version") != SERVER_API_VERSION):
        raise RuntimeError(f"Incompatible Kyven Server on port {BACKEND_PORT}. "
                           "Restart the server from the current Kyven checkout.")
    return client


def restart_backend(runtime: Path) -> None:
    """Retire an idle managed server. The normal launcher starts the replacement."""
    client = _connect(runtime)
    if client is None:
        return
    jobs = client.health().get("jobs") or {}
    counts = jobs.get("counts") or {}
    if jobs.get("active_job_id") or counts.get("running") != 0 or counts.get("queued") != 0:
        raise RuntimeError("Kyven Server is busy or its queue status is unknown. Wait until it is idle.")
    if client.shutdown_server().get("status") != "stopping":
        raise RuntimeError("Kyven Server did not confirm shutdown.")
    for _ in range(60):
        time.sleep(0.25)
        try:
            if _probe(BACKEND_PORT, "/v1/health") is None:
                return
        except (ConnectionResetError, HTTPException):
            continue
    raise RuntimeError("The previous server is still listening. Wait before trying again.")


def _backup_queue(journal: Path) -> None:
    try:
        raw = journal.read_bytes()
    except FileNotFoundError:
        return
    data = json.loads(raw)
    if (not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("jobs"), list)
            or any(not isinstance(job, dict) or not isinstance(job.get("status"), str) for job in data["jobs"])):
        raise ValueError(f"Cannot read the Overnight queue at {journal}.")
    if any(job["status"] not in {"succeeded", "cancelled", "failed"} for job in data["jobs"]):
        raise RuntimeError("An unfinished Overnight queue needs the existing server. "
                           "Open alpha-web.cmd without --restart-server to check it first.")
    with tempfile.NamedTemporaryFile(dir=journal.parent, prefix=journal.stem + "-",
                                     suffix=".json.bak", delete=False) as copy:
        copy.write(raw)
    print(f"Overnight queue backed up to {copy.name}", flush=True)


def ensure_backend(runtime: Path, timeout: float = 120) -> KyvenClient:
    """Reuse the managed server or start a shared process independent of the UI."""
    client = _connect(runtime)
    if client:
        return client
    print("Starting Kyven Server...", flush=True)
    runtime.mkdir(parents=True, exist_ok=True)
    log_path = runtime / "server.log"
    models = Path(os.environ.get("KYVEN_MODELS_DIR", ROOT / "models")).resolve()
    bootstrap = ROOT / "src/kyven/server/bootstrap.py"
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-I", "-u", str(bootstrap), "serve", "--device", "auto",
             "--models-dir", str(models), "--port", str(BACKEND_PORT),
             "--token-file", str(runtime / "server.token")],
            cwd=ROOT, env={**os.environ, "KYVEN_RUNTIME_DIR": str(runtime)},
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            start_new_session=os.name != "nt",
        )
    deadline = time.monotonic() + timeout
    try:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"Kyven Server exited during startup. Check {log_path}")
            client = _connect(runtime)
            if client:
                return client
            time.sleep(0.2)
        raise RuntimeError(f"Kyven Server startup timed out. Check {log_path}")
    except (Exception, KeyboardInterrupt):
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)
        raise


def _existing_web(port: int, link: Path) -> str | None:
    response = _probe(port, "/health") if port else None
    if response is None:
        return None
    try:
        matched = response[0] == 200 and json.loads(response[2]) == {"service": "kyven-alpha-web"}
    except ValueError:
        matched = False
    if not matched:
        raise RuntimeError(f"Port {port} is occupied. Choose another web port with --port.")
    url = link.read_text(encoding="utf-8")
    if not re.fullmatch(rf"http://127[.]0[.]0[.]1:{port}/#[A-Za-z0-9_-]{{43}}", url):
        raise RuntimeError(f"Invalid private Alpha Gen link at {link}.")
    return url


def _show_url(url: str, link: Path, no_browser: bool) -> None:
    print(f"Alpha Gen at {url.partition('#')[0]}", flush=True)
    if not no_browser:
        try:
            if webbrowser.open(url):
                return
        except (OSError, webbrowser.Error):
            pass
    print(f"Copy the private link from {link} into your local browser.", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=WEB_PORT, help="Local web interface port")
    parser.add_argument("--no-browser", action="store_true", help="Save the private link locally")
    parser.add_argument("--restart-server", action="store_true",
                        help="Back up the stopped Overnight queue and restart an idle Kyven Server")
    parser.add_argument("--ensure-ocio", action="store_true",
                        help="Install missing OpenColorIO in this checkout's .venv")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535 or args.port == BACKEND_PORT:
        parser.error(f"Choose a port between 0 and 65535 other than {BACKEND_PORT}.")

    runtime = Path(os.environ.get("KYVEN_RUNTIME_DIR", ROOT / ".runtime")).resolve()
    link = runtime / ("alpha-web.url" if args.port == WEB_PORT else f"alpha-web-{args.port}.url")
    try:
        existing = _existing_web(args.port, link)
        if args.restart_server and existing:
            raise RuntimeError("Alpha Web is still open. Finish or cancel the queue and close its launcher first.")
        if args.ensure_ocio:
            _ensure_ocio()
        if existing:
            _show_url(existing, link, args.no_browser)
            return 0
        from .app import WebServer

        # Keep the authenticated localhost client off any inherited HTTP proxy.
        bypass = os.environ.get("no_proxy", os.environ.get("NO_PROXY", ""))
        os.environ["no_proxy"] = f"{bypass},127.0.0.1".lstrip(",")
        journal = link.with_suffix(".queue.json")
        if args.restart_server:
            for other in runtime.glob("alpha-web*.url"):
                match = re.fullmatch(r"alpha-web(?:-(\d{1,5}))?\.url", other.name)
                if match and other != link and _existing_web(int(match[1] or WEB_PORT), other):
                    raise RuntimeError("Another Alpha Web launcher is still open. Close it before restarting.")
            _backup_queue(journal)
            restart_backend(runtime)
        client = ensure_backend(runtime)
        with WebServer(client, port=args.port, journal=journal) as server:
            fd, filename = tempfile.mkstemp(dir=runtime)
            temporary = Path(filename)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    stream.write(server.url)
                temporary.replace(link)
            finally:
                temporary.unlink(missing_ok=True)
            try:
                _show_url(server.url, link, args.no_browser)
                print("Ctrl+C to stop the web UI.", flush=True)
                server.serve_forever()
            finally:
                if link.exists() and link.read_text(encoding="utf-8") == server.url:
                    link.unlink()
    except KeyboardInterrupt:
        return 0
    except (ImportError, OSError, RuntimeError, ValueError, HTTPException, subprocess.SubprocessError) as exc:
        print(f"Could not run Alpha Gen. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
