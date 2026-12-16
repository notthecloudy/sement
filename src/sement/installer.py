"""Explicit, hash-verified model installer (R7 provider install lane).

Downloads happen ONLY here, on explicit user action via the dev_bridge
``POST /install`` / ``install_provider`` RPC or the sidecar
``install_provider`` method. Provider constructors/probes never download
and never import this module. ``huggingface_hub`` is imported lazily
inside functions: an absent hub raises coded ``E_HUB_UNAVAILABLE`` and
never breaks bridge/sidecar startup (this module imports only stdlib +
``sement.schema`` error types at module load).

Revision pins (full SHAs; architecture doc §6 prefixes verified against
the HF API): sd-inpaint ``8a4288a7...``, sam2.1-small ``ee5bba1d...``,
gdino-tiny ``a2bb814d...``; lama repo ``aee6d22f...`` with the known
file sha256/size from the HF siblings blobs API.

Download protocol (``_downloader`` injection / ``DEFAULT_DOWNLOADER``):
an object with ``hf_hub_download(repo_id, filename, revision, local_dir)``
and/or ``snapshot_download(repo_id, revision, local_dir)`` — i.e. the
``huggingface_hub`` module shape — or a callable taking those kwargs.
API protocol (``_api`` / ``DEFAULT_API``): object with
``model_info(repo_id, revision)`` returning siblings carrying ``lfs``
sha256 (attr or dict shape), or an ``HfApi`` factory. Verification runs
only when an API is available (plus the pinned lama sha on the real
download path when no API could be built).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .schema import ProviderFailedError

__all__ = [
    "DEFAULT_API",
    "DEFAULT_DOWNLOADER",
    "INSTALLABLE_PROVIDERS",
    "PROVIDER_MODELS",
    "install_provider",
    "install_status",
]

#: Injection points for transports/tests: set to a hub-shaped fake to
#: avoid real imports/downloads. ``None`` = lazy real ``huggingface_hub``.
DEFAULT_DOWNLOADER: Any = None
DEFAULT_API: Any = None

SD_INPAINT_REVISION = "8a4288a76071f7280aedbdb3253bdb9e9d5d84bb"
SAM2_REVISION = "ee5bba1d82bb8749febdf90f45e84b687142ba03"
GDINO_REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
LAMA_REVISION = "aee6d22f0a13e5e35af1c9a1c3afd62841fc6f3f"
LAMA_FILE_SHA256 = "7df918ac3921d3daf0aae1d219776cf0dc4e4935f035af81841b40adcf74fdf2"
LAMA_FILE_SIZE = 92591623

#: provider_id -> install spec. ``dest`` is relative to the models dir
#: (``<workspace>/models`` from the transports, else ``$SEMENT_MODELS_DIR``
#: layout-compatible paths).
PROVIDER_MODELS: dict[str, dict[str, Any]] = {
    "lama-onnx": {
        "licence_spdx": "Apache-2.0",
        "requires_openrail_confirm": False,
        "dests": [
            {
                "repo_id": "opencv/inpainting_lama",
                "revision": LAMA_REVISION,
                "kind": "file",
                "filename": "inpainting_lama_2025jan.onnx",
                "dest": str(Path("lama") / "lama.onnx"),
                "expected_sha256": LAMA_FILE_SHA256,
                "expected_size": LAMA_FILE_SIZE,
            }
        ],
    },
    "grounding-sam": {
        "licence_spdx": "Apache-2.0",
        "requires_openrail_confirm": False,
        "dests": [
            {
                "repo_id": "IDEA-Research/grounding-dino-tiny",
                "revision": GDINO_REVISION,
                "kind": "snapshot",
                "dest": "grounding-dino-tiny",
            },
            {
                "repo_id": "facebook/sam2.1-hiera-small",
                "revision": SAM2_REVISION,
                "kind": "snapshot",
                "dest": "sam2.1-hiera-small",
            },
        ],
    },
    "sd-inpaint": {
        "licence_spdx": "CreativeML-OpenRAIL-M",
        "requires_openrail_confirm": True,
        "dests": [
            {
                "repo_id": "stable-diffusion-v1-5/stable-diffusion-inpainting",
                "revision": SD_INPAINT_REVISION,
                "kind": "snapshot",
                "dest": "sd-inpainting",
            }
        ],
    },
}

INSTALLABLE_PROVIDERS = tuple(PROVIDER_MODELS)

_LOCKS_GUARD = threading.Lock()
_LOCKS: dict[str, threading.Lock] = {}


def _err(code: str, message: str) -> ProviderFailedError:
    return ProviderFailedError(message, code=code)


def _provider_lock(provider_id: str) -> threading.Lock:
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(provider_id, threading.Lock())


def _entry(provider_id: Any) -> dict[str, Any]:
    if not isinstance(provider_id, str) or provider_id not in PROVIDER_MODELS:
        raise _err(
            "E_UNKNOWN_PROVIDER",
            f"unknown installable provider: {provider_id!r}; "
            f"installable providers: {', '.join(INSTALLABLE_PROVIDERS)}",
        )
    return PROVIDER_MODELS[provider_id]


def _primary_path(entry: dict[str, Any], models_dir: Path) -> Path:
    return models_dir / entry["dests"][0]["dest"]


def _record_path(entry: dict[str, Any], models_dir: Path) -> Path:
    primary = _primary_path(entry, models_dir)
    record_dir = primary if entry["dests"][0]["kind"] == "snapshot" else primary.parent
    return record_dir / "install-record.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def install_status(provider_id: str, models_dir: str | Path) -> dict[str, Any]:
    """Report whether ``provider_id`` is installed under ``models_dir``.

    Installed means an ``install-record.json`` exists and every file it
    lists still exists. Unknown provider -> coded ``E_UNKNOWN_PROVIDER``.
    """
    entry = _entry(provider_id)
    models_dir = Path(models_dir)
    record: Any = None
    record_file = _record_path(entry, models_dir)
    if record_file.is_file():
        try:
            record = json.loads(record_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = None
    installed = False
    if isinstance(record, dict) and record.get("provider_id") == provider_id:
        files = record.get("files") or []
        installed = bool(files) and all(
            isinstance(f, dict) and f.get("name") and (models_dir / str(f["name"])).is_file()
            for f in files
        )
    else:
        record = record if isinstance(record, dict) else None
    return {
        "installed": installed,
        "record": record,
        "path": str(_primary_path(entry, models_dir)),
    }


def _resolve_downloader(_downloader: Any) -> tuple[Any, bool]:
    """Return (downloader, is_real_hub). Lazy-imports huggingface_hub."""
    if _downloader is not None:
        return _downloader, False
    if DEFAULT_DOWNLOADER is not None:
        return DEFAULT_DOWNLOADER, False
    try:
        import huggingface_hub as hub
    except Exception as exc:  # absent optional dep must not crash startup
        raise _err(
            "E_HUB_UNAVAILABLE",
            f"huggingface_hub not installed ({exc}); install the generative "
            "extra (uv sync --extra generative) to download provider weights",
        ) from exc
    return hub, True


def _resolve_api(_api: Any, downloader: Any, is_real: bool) -> Any:
    if _api is not None:
        return _api
    if DEFAULT_API is not None:
        return DEFAULT_API
    if not is_real:
        return None  # injected fake downloader + no fake API: skip API verify
    try:
        factory = getattr(downloader, "HfApi", None)
        return factory() if callable(factory) else None
    except Exception:
        return None


def _api_model_info(api: Any, repo_id: str, revision: str) -> Any:
    if api is None:
        return None
    fn = getattr(api, "model_info", None)
    if not callable(fn):
        return None
    try:
        return fn(repo_id=repo_id, revision=revision)
    except TypeError:
        try:
            return fn(repo_id, revision)
        except Exception:
            return None
    except Exception:
        return None  # API unavailable: verification is skipped (spec)


def _sibling_lfs_sha(info: Any, rfilename: str) -> str | None:
    if info is None:
        return None
    siblings = info.get("siblings") if isinstance(info, dict) else getattr(info, "siblings", None)
    for sib in siblings or []:
        name = sib.get("rfilename") if isinstance(sib, dict) else getattr(sib, "rfilename", None)
        if name != rfilename:
            continue
        lfs = sib.get("lfs") if isinstance(sib, dict) else getattr(sib, "lfs", None)
        if isinstance(lfs, dict):
            return lfs.get("sha256")
        return getattr(lfs, "sha256", None)
    return None


def _call_downloader(fn: Any, kwargs: dict[str, Any], what: str) -> Any:
    try:
        return fn(**kwargs)
    except ProviderFailedError:
        raise
    except Exception as exc:
        raise _err("E_DOWNLOAD_FAILED", f"{what} failed: {exc}") from exc


def _download_dest(downloader: Any, spec: dict[str, Any], dest_path: Path) -> None:
    if spec["kind"] == "file":
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        fn = getattr(downloader, "hf_hub_download", None)
        if not callable(fn) and callable(downloader):
            fn = downloader
        if not callable(fn):
            raise _err("E_DOWNLOAD_FAILED", "downloader provides no hf_hub_download")
        returned = _call_downloader(
            fn,
            {
                "repo_id": spec["repo_id"],
                "filename": spec["filename"],
                "revision": spec["revision"],
                "local_dir": str(dest_path.parent),
            },
            f"download of {spec['repo_id']}/{spec['filename']}",
        )
        landed = Path(returned) if returned else dest_path.parent / spec["filename"]
        if landed.resolve() != dest_path.resolve():
            if not landed.is_file():
                raise _err(
                    "E_DOWNLOAD_FAILED",
                    f"downloaded file missing at {landed}; expected under {dest_path.parent}",
                )
            shutil.move(str(landed), str(dest_path))
    else:  # snapshot
        dest_path.mkdir(parents=True, exist_ok=True)
        fn = getattr(downloader, "snapshot_download", None)
        if not callable(fn) and callable(downloader):
            fn = downloader
        if not callable(fn):
            raise _err("E_DOWNLOAD_FAILED", "downloader provides no snapshot_download")
        _call_downloader(
            fn,
            {
                "repo_id": spec["repo_id"],
                "revision": spec["revision"],
                "local_dir": str(dest_path),
            },
            f"snapshot download of {spec['repo_id']}",
        )


def _downloaded_files(spec: dict[str, Any], dest_path: Path) -> list[tuple[Path, str]]:
    """(absolute path, repo-relative name) per downloaded file."""
    if spec["kind"] == "file":
        return [(dest_path, spec["filename"])] if dest_path.is_file() else []
    out: list[tuple[Path, str]] = []
    if dest_path.is_dir():
        for p in sorted(dest_path.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(dest_path)
            if ".cache" in rel.parts or rel.as_posix() == "install-record.json":
                continue
            out.append((p, rel.as_posix()))
    return out


def _delete_provider_files(entry: dict[str, Any], models_dir: Path) -> None:
    """Remove everything this install put in place (hash-mismatch path)."""
    for spec in entry["dests"]:
        dest_path = models_dir / spec["dest"]
        if dest_path.is_file():
            dest_path.unlink(missing_ok=True)
        elif dest_path.is_dir():
            for child in sorted(dest_path.iterdir(), reverse=True):
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
    record_file = _record_path(entry, models_dir)
    record_file.unlink(missing_ok=True)


def _verify(
    entry: dict[str, Any],
    downloaded: list[tuple[dict[str, Any], Path, str]],
    computed: dict[Path, str],
    api: Any,
    is_real: bool,
) -> None:
    if api is not None:
        infos: dict[str, Any] = {}
        for spec, path, repo_rel in downloaded:
            repo_id = spec["repo_id"]
            if repo_id not in infos:
                infos[repo_id] = _api_model_info(api, repo_id, spec["revision"])
            expected = _sibling_lfs_sha(infos[repo_id], repo_rel)
            actual = computed[path]
            if expected and expected.lower() != actual.lower():
                raise _err(
                    "E_HASH_MISMATCH",
                    f"sha256 mismatch for {repo_id}/{repo_rel}: "
                    f"expected {expected}, downloaded file hashes to {actual}; "
                    "downloaded files deleted",
                )
        return
    if is_real:
        # No API on the real path: fall back to table-pinned sha256 (lama).
        for spec, path, _repo_rel in downloaded:
            expected = spec.get("expected_sha256")
            if expected and expected.lower() != computed[path].lower():
                raise _err(
                    "E_HASH_MISMATCH",
                    f"sha256 mismatch for {spec['repo_id']}/{spec['filename']}: "
                    f"expected {expected}, downloaded file hashes to {computed[path]}; "
                    "downloaded files deleted",
                )


def install_provider(
    provider_id: str,
    models_dir: str | Path,
    *,
    confirm_openrail: bool = False,
    _downloader: Any = None,
    _api: Any = None,
) -> dict[str, Any]:
    """Download, verify and record one provider's pinned weights.

    Returns ``{provider_id, path, files: [{name, sha256, size}], revision}``
    where ``name`` is the file path relative to ``models_dir``. Raises
    ``ProviderFailedError`` with a coded ``.code`` (unknown provider,
    missing OpenRAIL confirmation, hub unavailable, download/hash
    failure). Thread-safe per provider (single-flight via lock dict);
    an already-installed provider returns its record without downloading.
    """
    entry = _entry(provider_id)
    if entry["requires_openrail_confirm"] and confirm_openrail is not True:
        raise _err(
            "E_OPENRAIL_CONFIRM_REQUIRED",
            f"{provider_id} is published under the CreativeML OpenRAIL-M "
            "licence; explicit acceptance (confirm_openrail=True) is "
            "required before download",
        )
    models_dir = Path(models_dir)
    with _provider_lock(provider_id):
        status = install_status(provider_id, models_dir)
        if status["installed"] and isinstance(status["record"], dict):
            record = status["record"]
            return {
                "provider_id": provider_id,
                "path": status["path"],
                "files": record.get("files") or [],
                "revision": record.get("revision"),
            }
        downloader, is_real = _resolve_downloader(_downloader)
        api = _resolve_api(_api, downloader, is_real)
        downloaded: list[tuple[dict[str, Any], Path, str]] = []
        try:
            for spec in entry["dests"]:
                dest_path = models_dir / spec["dest"]
                _download_dest(downloader, spec, dest_path)
                downloaded.extend(
                    (spec, path, repo_rel)
                    for path, repo_rel in _downloaded_files(spec, dest_path)
                )
            if not downloaded:
                raise _err(
                    "E_DOWNLOAD_FAILED",
                    f"download of {provider_id} produced no files under {models_dir}",
                )
            computed = {path: _sha256_file(path) for _spec, path, _rel in downloaded}
            _verify(entry, downloaded, computed, api, is_real)
        except ProviderFailedError as exc:
            if exc.code == "E_HASH_MISMATCH":
                _delete_provider_files(entry, models_dir)
            raise
        files = [
            {
                "name": path.relative_to(models_dir).as_posix(),
                "sha256": computed[path],
                "size": path.stat().st_size,
            }
            for _spec, path, _rel in downloaded
        ]
        primary_revision = entry["dests"][0]["revision"]
        record = {
            "provider_id": provider_id,
            "revision": primary_revision,
            "revisions": {s["repo_id"]: s["revision"] for s in entry["dests"]},
            "files": files,
            "installed_at": datetime.now(timezone.utc).isoformat(),
        }
        record_file = _record_path(entry, models_dir)
        record_file.parent.mkdir(parents=True, exist_ok=True)
        record_file.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        return {
            "provider_id": provider_id,
            "path": str(_primary_path(entry, models_dir)),
            "files": files,
            "revision": primary_revision,
        }
