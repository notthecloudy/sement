"""Tests for the R7 provider installer (sement.installer) — fakes only.
"""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from sement import installer
from sement.providers.grounding_sam import (
    grounding_sam_provider_info,
    resolve_gdino_dir,
    resolve_sam2_dir,
)
from sement.providers.lama import lama_provider_info, resolve_model_path
from sement.providers.sd_inpaint import resolve_model_dir, sd_provider_info
from sement.schema import ProviderFailedError

LAMA_BYTES = b"fake-lama-onnx-bytes"
LAMA_SHA = hashlib.sha256(LAMA_BYTES).hexdigest()


class FakeDownloader:
    """huggingface_hub-shaped fake: writes small dummy files locally."""

    def __init__(self, file_bytes=LAMA_BYTES, snapshot_files=None):
        self.file_bytes = file_bytes
        self.snapshot_files = snapshot_files or {"config.json": b"{}", "model_index.json": b"{}"}
        self.calls = []

    def hf_hub_download(self, repo_id, filename, revision, local_dir):
        self.calls.append(("hf_hub_download", repo_id, filename, revision))
        dest = Path(local_dir) / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.file_bytes)
        return str(dest)

    def snapshot_download(self, repo_id, revision, local_dir):
        self.calls.append(("snapshot_download", repo_id, revision))
        base = Path(local_dir)
        base.mkdir(parents=True, exist_ok=True)
        for rel, data in self.snapshot_files.items():
            p = base / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        return str(base)


class FakeApi:
    """HF-API-shaped fake: model_info(...).siblings[].lfs.sha256."""

    def __init__(self, sha_by_repo_file):
        self.sha_by_repo_file = sha_by_repo_file  # {(repo, rfilename): sha256}

    def model_info(self, repo_id=None, revision=None):
        siblings = [
            SimpleNamespace(rfilename=name, lfs={"sha256": sha})
            for (repo, name), sha in self.sha_by_repo_file.items()
            if repo == repo_id
        ]
        return SimpleNamespace(siblings=siblings)


def _lama_api(sha=LAMA_SHA):
    return FakeApi({("opencv/inpainting_lama", "inpainting_lama_2025jan.onnx"): sha})


def test_lama_install_happy_and_idempotent(tmp_path):
    models_dir = tmp_path / "models"
    fake = FakeDownloader()
    result = installer.install_provider(
        "lama-onnx", models_dir, _downloader=fake, _api=_lama_api()
    )
    assert result["provider_id"] == "lama-onnx"
    assert result["revision"] == installer.LAMA_REVISION
    assert Path(result["path"]) == models_dir / "lama" / "lama.onnx"
    assert result["files"] == [
        {"name": "lama/lama.onnx", "sha256": LAMA_SHA, "size": len(LAMA_BYTES)}
    ]
    assert (models_dir / "lama" / "lama.onnx").read_bytes() == LAMA_BYTES

    record = json.loads((models_dir / "lama" / "install-record.json").read_text())
    assert record["provider_id"] == "lama-onnx"
    assert record["revision"] == installer.LAMA_REVISION
    assert record["files"] == result["files"]
    assert record["installed_at"]

    # Second call: installed record short-circuits, no re-download.
    again = installer.install_provider(
        "lama-onnx", models_dir, _downloader=fake, _api=_lama_api()
    )
    assert again["files"] == result["files"]
    assert len(fake.calls) == 1


def test_hash_mismatch_deletes_and_coded_error(tmp_path):
    models_dir = tmp_path / "models"
    fake = FakeDownloader()
    with pytest.raises(ProviderFailedError) as excinfo:
        installer.install_provider(
            "lama-onnx", models_dir, _downloader=fake, _api=_lama_api(sha="0" * 64)
        )
    assert excinfo.value.code == "E_HASH_MISMATCH"
    assert not (models_dir / "lama" / "lama.onnx").exists()
    assert not (models_dir / "lama" / "install-record.json").exists()
    assert installer.install_status("lama-onnx", models_dir)["installed"] is False


def test_sd_without_confirm_refused_no_download(tmp_path):
    models_dir = tmp_path / "models"
    fake = FakeDownloader()
    with pytest.raises(ProviderFailedError) as excinfo:
        installer.install_provider("sd-inpaint", models_dir, _downloader=fake)
    assert excinfo.value.code == "E_OPENRAIL_CONFIRM_REQUIRED"
    assert fake.calls == []
    assert not (models_dir / "sd-inpainting").exists()


def test_sd_with_confirm_installs_snapshot(tmp_path):
    models_dir = tmp_path / "models"
    fake = FakeDownloader(snapshot_files={"model_index.json": b"{}", "config.json": b"{}"})
    result = installer.install_provider(
        "sd-inpaint", models_dir, confirm_openrail=True, _downloader=fake
    )
    assert result["revision"] == installer.SD_INPAINT_REVISION
    assert Path(result["path"]) == models_dir / "sd-inpainting"
    names = {f["name"] for f in result["files"]}
    assert names == {"sd-inpainting/config.json", "sd-inpainting/model_index.json"}
    assert installer.install_status("sd-inpaint", models_dir)["installed"] is True


def test_grounding_sam_installs_both_snapshots(tmp_path):
    models_dir = tmp_path / "models"
    fake = FakeDownloader(snapshot_files={"config.json": b"{}"})
    result = installer.install_provider("grounding-sam", models_dir, _downloader=fake)
    assert result["revision"] == installer.GDINO_REVISION
    names = {f["name"] for f in result["files"]}
    assert names == {
        "grounding-dino-tiny/config.json",
        "sam2.1-hiera-small/config.json",
    }
    record = json.loads(
        (models_dir / "grounding-dino-tiny" / "install-record.json").read_text()
    )
    assert record["revisions"]["facebook/sam2.1-hiera-small"] == installer.SAM2_REVISION
    assert installer.install_status("grounding-sam", models_dir)["installed"] is True


def test_unknown_provider_coded_error(tmp_path):
    with pytest.raises(ProviderFailedError) as excinfo:
        installer.install_provider("nope", tmp_path / "models", _downloader=FakeDownloader())
    assert excinfo.value.code == "E_UNKNOWN_PROVIDER"
    with pytest.raises(ProviderFailedError) as excinfo:
        installer.install_status("nope", tmp_path / "models")
    assert excinfo.value.code == "E_UNKNOWN_PROVIDER"


def test_status_not_installed_then_installed(tmp_path):
    models_dir = tmp_path / "models"
    status = installer.install_status("lama-onnx", models_dir)
    assert status["installed"] is False
    assert status["record"] is None
    assert Path(status["path"]) == models_dir / "lama" / "lama.onnx"

    installer.install_provider(
        "lama-onnx", models_dir, _downloader=FakeDownloader(), _api=_lama_api()
    )
    status = installer.install_status("lama-onnx", models_dir)
    assert status["installed"] is True
    assert status["record"]["files"][0]["sha256"] == LAMA_SHA


def test_hub_unavailable_coded_error(tmp_path, monkeypatch):
    monkeypatch.setattr(installer, "DEFAULT_DOWNLOADER", None)
    monkeypatch.setattr(installer, "DEFAULT_API", None)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)  # import -> ImportError
    with pytest.raises(ProviderFailedError) as excinfo:
        installer.install_provider("lama-onnx", tmp_path / "models")
    assert excinfo.value.code == "E_HUB_UNAVAILABLE"


# --- provider resolution via SEMENT_MODELS_DIR ---


def test_lama_resolution_via_models_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SEMENT_LAMA_MODEL", raising=False)
    models_dir = tmp_path / "md"
    target = models_dir / "lama" / "lama.onnx"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"dummy")
    monkeypatch.setenv("SEMENT_MODELS_DIR", str(models_dir))
    assert resolve_model_path() == target
    assert lama_provider_info().status == "available"


def test_lama_env_beats_models_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    env_model = tmp_path / "env.onnx"
    env_model.write_bytes(b"env")
    monkeypatch.setenv("SEMENT_LAMA_MODEL", str(env_model))
    models_dir = tmp_path / "md"
    target = models_dir / "lama" / "lama.onnx"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"dummy")
    monkeypatch.setenv("SEMENT_MODELS_DIR", str(models_dir))
    assert resolve_model_path() == env_model


def test_grounding_resolution_via_models_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SEMENT_GDINO_MODEL", raising=False)
    monkeypatch.delenv("SEMENT_SAM2_MODEL", raising=False)
    models_dir = tmp_path / "md"
    for sub in ("grounding-dino-tiny", "sam2.1-hiera-small"):
        d = models_dir / sub
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}")
    monkeypatch.setenv("SEMENT_MODELS_DIR", str(models_dir))
    assert resolve_gdino_dir() == models_dir / "grounding-dino-tiny"
    assert resolve_sam2_dir() == models_dir / "sam2.1-hiera-small"
    # Dummy-complete dirs: never missing_weights (available vs unavailable
    # depending on whether the generative extra is installed).
    assert grounding_sam_provider_info().status != "missing_weights"


def test_sd_resolution_via_models_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SEMENT_SD_INPAINT_MODEL", raising=False)
    models_dir = tmp_path / "md"
    d = models_dir / "sd-inpainting"
    d.mkdir(parents=True)
    (d / "model_index.json").write_text("{}")
    monkeypatch.setenv("SEMENT_MODELS_DIR", str(models_dir))
    assert resolve_model_dir() == d
    assert sd_provider_info().status != "missing_weights"
