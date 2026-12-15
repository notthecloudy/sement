from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path

import cv2
import numpy as np

from .schema import ProjectManifest, Region, Source


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp-{uuid.uuid4().hex}"
    try:
        tmp.write_bytes(data)
        with open(tmp, "ab") as f:
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


class CASStore:
    """SHA-256 content-addressable store under <project>/blobs/<hh>/<rest>."""

    def __init__(self, project_dir: str | Path):
        self.project_dir = Path(project_dir)
        self.root = self.project_dir / "blobs"

    def path_for(self, blob_hash: str) -> Path:
        return self.root / blob_hash[:2] / blob_hash[2:]

    # short alias
    def blob_path(self, blob_hash: str) -> Path:
        return self.path_for(blob_hash)

    def put_bytes(self, data: bytes) -> str:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("put_bytes expects bytes")
        data = bytes(data)
        h = hashlib.sha256(data).hexdigest()
        p = self.path_for(h)
        if p.exists():
            return h
        _atomic_write_bytes(p, data)
        return h

    def get_bytes(self, blob_hash: str) -> bytes:
        return self.path_for(blob_hash).read_bytes()

    def exists(self, blob_hash: str) -> bool:
        return bool(blob_hash) and self.path_for(blob_hash).exists()

    def delete(self, blob_hash: str) -> bool:
        try:
            self.path_for(blob_hash).unlink()
            return True
        except FileNotFoundError:
            return False

    def remove(self, blob_hash: str) -> bool:
        return self.delete(blob_hash)


# Aliases
Store = CASStore
ContentAddressableStore = CASStore


def put_bytes(project_dir: str | Path, data: bytes) -> str:
    return CASStore(project_dir).put_bytes(data)


def get_bytes(project_dir: str | Path, blob_hash: str) -> bytes:
    return CASStore(project_dir).get_bytes(blob_hash)


def manifest_path(project_dir: str | Path) -> Path:
    return Path(project_dir) / "manifest.json"


def save_manifest(project_dir: str | Path, manifest: ProjectManifest) -> None:
    project_dir = Path(project_dir)
    project_dir.mkdir(parents=True, exist_ok=True)
    data = json.dumps(
        manifest.model_dump(by_alias=True, mode="json"), indent=2, sort_keys=True
    ).encode() + b"\n"
    _atomic_write_bytes(manifest_path(project_dir), data)


# spec-named wrappers
def save_project(project_dir: str | Path, manifest: ProjectManifest) -> None:
    save_manifest(project_dir, manifest)


def load_manifest(project_dir: str | Path) -> ProjectManifest:
    data = json.loads(manifest_path(project_dir).read_text())
    return ProjectManifest.model_validate(data)


def load_project(project_dir: str | Path) -> ProjectManifest:
    return load_manifest(project_dir)


def _image_size(data: bytes) -> tuple[int, int]:
    arr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        # Pillow fallback (e.g. formats cv2 struggles with)
        from PIL import Image
        import io

        with Image.open(io.BytesIO(data)) as im:
            return im.size[0], im.size[1]
    h, w = arr.shape[:2]
    return int(w), int(h)


def init_project(
    project_dir: str | Path,
    image_path: str | Path,
    kind: str = "photo",
    rights_note: str = "",
    project_id: str | None = None,
) -> ProjectManifest:
    project_dir = Path(project_dir)
    project_dir.mkdir(parents=True, exist_ok=True)
    data = Path(image_path).read_bytes()
    width, height = _image_size(data)
    store = CASStore(project_dir)
    blob = store.put_bytes(data)
    manifest = ProjectManifest(
        schema_version=1,
        project_id=project_id or uuid.uuid4().hex,
        source=Source(blob=blob, width=width, height=height, kind=kind, rights_note=rights_note),
        characters=[],
        regions=[],
        landmarks=[],
        relations=[],
        analyses=[],
        ops=[],
        head_op=-1,
    )
    save_manifest(project_dir, manifest)
    return manifest


create_project = init_project
