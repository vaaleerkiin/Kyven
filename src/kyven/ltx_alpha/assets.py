"""Local LTX libraries and pinned, optional Hugging Face weight downloads."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from kyven.errors import ErrorCode, KyvenError
from kyven.hashing import cached_file_sha256
from kyven.ltx_alpha import managed, runtime
from kyven.ltx_alpha.downloads import check_cancelled, store_verified

BASE = "Lightricks/LTX-2.5"
BASE_REV = "69ecadd4932572caf956135d41cbcdbd697aa442"
IDS = (runtime.PROVIDER_ID, runtime.CLEAN_ID, runtime.INPAINT_ID)


@dataclass(frozen=True)
class Weight:
    repo: str
    revision: str
    file: str
    size: int
    sha256: str

    def url(self, action: str) -> str:
        return f"https://huggingface.co/{self.repo}/{action}/{self.revision}/{self.file}"


COMMON = {
    "transformer": Weight(BASE, BASE_REV, runtime.FILES["transformer"], 21504034224,
                          "c4279eeff115cbeaca494bd2183e7d768c38fe85a184dc6afbb7159157c44334"),
    "encoder": Weight(BASE, BASE_REV, runtime.FILES["encoder"].replace("-v2.", "."), 15372969374,
                      "6ce688a0aa98a5fa36a9f1e6c3f42152a498cc2b53ee8c15674c64244f91487f"),
    "vae": Weight(BASE, BASE_REV, runtime.FILES["vae"], 1452269922,
                  "685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d"),
}
ADAPTERS = {
    runtime.PROVIDER_ID: Weight("Lightricks/LTX-2.5-22b-IC-LoRA-Alpha-Gen",
                                "022929cacae064bc9c16f35e975110d707721499",
                                Path(runtime.FILES["adapter"]).name, 1308787472,
                                "d9e143f979e0756f0c83d772e6a8890f4c6b933db1f7d93fc06e25c179f3fd36"),
    runtime.CLEAN_ID: Weight("Lightricks/LTX-2.5-22b-IC-LoRA-Clean-Plate",
                             "87056fa96550168c92f69a4df911a83d8b2e003a",
                             Path(runtime.CLEAN_ADAPTER).name, 327318439,
                             "27f4f7ba552d3bf7273dd817291123a5934f17e7698ca9cd8945b079a5358393"),
    runtime.INPAINT_ID: Weight("Lightricks/LTX-2.3-22b-IC-LoRA-In-Outpainting",
                               "2518b28f758b5fd9d21089400ea983187156e490",
                               Path(runtime.INPAINT_ADAPTER).name, 1308778338,
                               "73dd0841c0d4f0eb26fb1f017781b841b2752021944ac5ecefe57917f6dae6b5"),
}
ALTERNATE_TRANSFORMERS = {
    "nvfp4": Weight(BASE, BASE_REV, runtime.TRANSFORMERS["nvfp4"], 18721548408,
                    "4b94231e734c1950f8f6826cb8bd8715d94be5b3e04f8256ee060c5bc3886c30"),
    "bf16": Weight(BASE, BASE_REV, runtime.TRANSFORMERS["bf16"], 42018190584,
                   "31eb3cad89b9e54e99dd3baf286f70825ac4f6c660a70d9184d895be76d7bff4"),
}


def weights(model_id, precision=runtime.DEFAULT_PRECISION):
    runtime.validate_precision(precision)
    return {**COMMON, "transformer": ALTERNATE_TRANSFORMERS.get(precision, COMMON["transformer"]),
            "adapter": ADAPTERS[model_id]}


def selected_precision(models_dir, model_id):
    try:
        config = json.loads(runtime.manifest(models_dir, model_id).read_text(encoding="utf-8"))
        precision = config.get("precision")
        if isinstance(precision, str) and precision in runtime.TRANSFORMERS:
            return precision
    except (OSError, ValueError, AttributeError):
        pass
    return runtime.DEFAULT_PRECISION


def managed_models(models_dir):
    return Path(models_dir).resolve() / "ltx"


def preferred_source(models_dir, model_id):
    for candidate in dict.fromkeys((model_id, *IDS)):
        try:
            path = Path(json.loads(runtime.manifest(models_dir, candidate).read_text(encoding="utf-8"))["source"])
            if path.is_absolute() and path.is_dir():
                return str(path)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    path = Path(os.environ.get("KYVEN_LTX_MODELS", ""))
    return str(path if path.is_absolute() and path.is_dir() else managed_models(models_dir))


def _candidates(source, models_dir, model_id, precision):
    storage = managed_models(models_dir)
    candidates = {}
    for role, filename in runtime.files_for(model_id, precision).items():
        names = [filename]
        if role == "encoder":
            names.append(filename.replace("-v2.", "."))
        destination = storage / names[-1]
        paths = dict.fromkeys(folder / name for folder in (source, storage) for name in names)
        paths.pop(destination, None)
        candidates[role] = (*paths, destination)
    return candidates


def file_rows(source, model_id, models_dir, precision=runtime.DEFAULT_PRECISION):
    candidates = _candidates(Path(source or managed_models(models_dir)), models_dir, model_id, precision)
    rows = []
    for role, weight in weights(model_id, precision).items():
        paths = candidates[role]
        existing = next((p for p in paths if p.is_file() and p.stat().st_size == weight.size), None)
        state = "present" if existing else "repair" if paths[-1].is_file() else "download"
        rows.append({"role": role, "destination": str(paths[-1]), "found": str(existing) if existing else None,
                     "size": weight.size,
                     "state": state, "url": weight.url("blob"), "download_url": weight.url("resolve"),
                     "access_url": f"https://huggingface.co/{weight.repo}"})
    return rows


class _HubRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("The Hugging Face download redirected outside HTTPS")
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None:
            redirected.remove_header("Authorization")
            if urlsplit(newurl).netloc == "huggingface.co" and req.has_header("Authorization"):
                redirected.add_unredirected_header("Authorization", req.get_header("Authorization"))
        return redirected


def _open_hub(url, repo, token):
    request = urllib.request.Request(url)
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        return urllib.request.build_opener(_HubRedirect).open(request, timeout=45)
    except urllib.error.HTTPError as exc:
        exc.close()
        if exc.code in (401, 403):
            raise KyvenError(ErrorCode.MODEL_NOT_FOUND, f"Hugging Face denied access to {repo}.",
                             suggested_action=f"Request access at https://huggingface.co/{repo} "
                             "and enter a read token for that account in Model Manager.") from None
        raise KyvenError(ErrorCode.MODEL_NOT_FOUND, f"Hugging Face returned HTTP {exc.code} for {repo}.") from None


def _download(weight, destination, token, cancelled, progress, *, repair=False):
    with _open_hub(weight.url("resolve"), weight.repo, token) as response:
        store_verified(response, destination, weight.size, weight.sha256, cancelled, progress, replace=repair)


def _shared_worker(models_dir, model_id):
    parent = runtime.directory(models_dir) / "runtimes"
    for candidate in dict.fromkeys((model_id, *IDS)):
        try:
            config = json.loads(runtime.manifest(models_dir, candidate).read_text(encoding="utf-8"))
            core, python = Path(config["core"]).resolve(), Path(config["python"]).resolve()
            if core.parent.parent != parent or python != core.parent / "python/python.exe":
                continue
            if config.get("managed_runtime"):
                version = managed.environment_name(managed.LOCK.read_bytes())
                if not core.parent.name.startswith(version):
                    continue
            return runtime.configuration(models_dir, model_id=candidate)
        except (KyvenError, OSError, TypeError, KeyError, ValueError):
            continue
    return None


def _verified(path, weight, previous):
    if not path.is_file():
        return False
    stat = path.stat()
    if stat.st_size != weight.size:
        return False
    if previous and (stat.st_size, stat.st_mtime_ns) == (previous["size"], previous["mtime_ns"]):
        return previous["sha256"] == weight.sha256
    return cached_file_sha256(path) == weight.sha256


def install_bundle(models_dir, model_id, source=None, *, download_missing=False, token=None, report=None, cancelled=None,
                   precision=None):
    """Reuse verified local weights. Install missing components into Kyven-owned directories."""
    precision = selected_precision(models_dir, model_id) if precision is None else runtime.validate_precision(precision)
    source = Path(source or preferred_source(models_dir, model_id))
    if not source.is_absolute() or (source != managed_models(models_dir) and not source.is_dir()):
        raise KyvenError(ErrorCode.INVALID_REQUEST, "Choose an existing weights folder or use Kyven storage.")
    source = source.resolve()
    report = report or (lambda fraction, message: None)
    check_cancelled(cancelled)
    shared = _shared_worker(models_dir, model_id)
    previous = {p: shared["assets"][k] for k, p in runtime.weight_paths(shared).items()} if shared else {}
    expected = weights(model_id, precision)
    paths, missing = {}, []
    for role, choices in _candidates(source, models_dir, model_id, precision).items():
        check_cancelled(cancelled)
        report(.01, f"Checking {choices[0].name}")
        found = next((p for p in choices if _verified(p, expected[role], previous.get(p))), None)
        paths[role] = found or choices[-1]
        if found is None:
            missing.append(role)
    if missing and not download_missing:
        raise KyvenError(ErrorCode.MODEL_NOT_FOUND, "Missing or unverified LTX weights.",
                         "\n".join(f"{expected[role].url('blob')}\n{paths[role]}" for role in missing), True,
                         "Open Manual Setup in Model Manager. Save each missing file to the folder shown, then click Verify Local Files.")
    if missing:
        token = token or os.environ.get("HF_TOKEN")
        report(.02, "Checking access to the selected Hugging Face models")
        for repo in dict.fromkeys(expected[role].repo for role in missing):
            check_cancelled(cancelled)
            with _open_hub(f"https://huggingface.co/api/models/{repo}/auth-check", repo, token):
                pass
    if shared:
        core, python = Path(shared["core"]), Path(shared["python"])
    else:
        location = managed.install(models_dir, lambda n, msg: report(.02 + .20*n, msg), cancelled)
        core, python = location / "compute", location / "python/python.exe"
    total = sum(expected[role].size for role in missing)
    done = 0
    for role in missing:
        check_cancelled(cancelled)
        name = paths[role].name
        _download(expected[role], paths[role], token, cancelled,
                  lambda n, base=done, label=name: report(.22 + .68 * (base + n) / total, f"Downloading {label}"),
                  repair=paths[role].is_file())
        done += expected[role].size
    check_cancelled(cancelled)
    report(.90, "Preparing Python bytecode and the empty prompt")
    return runtime.link(models_dir, source, core, python, model_id=model_id, shared=shared, paths=paths,
                        expected={k: (v.size, v.sha256) for k, v in expected.items()}, cancelled=cancelled,
                        precision=precision)
