import hashlib
from pathlib import Path

import cv2
import numpy as np

from sement.store import CASStore, init_project, load_project, save_manifest


def test_put_get_roundtrip_and_hash(tmp_path):
    store = CASStore(tmp_path / "proj")
    data = b"hello sement\x00\xff bytes"
    h = store.put_bytes(data)
    assert h == hashlib.sha256(data).hexdigest()
    assert store.get_bytes(h) == data
    # idempotent re-put
    assert store.put_bytes(data) == h
    assert store.path_for(h) == tmp_path / "proj" / "blobs" / h[:2] / h[2:]


def test_atomic_manifest_save_load(tmp_path):
    import json as _json

    img = np.full((8, 8, 3), 128, dtype=np.uint8)
    img_path = tmp_path / "s.png"
    assert cv2.imwrite(str(img_path), img)
    project = tmp_path / "proj"
    manifest = init_project(project, img_path, kind="photo", rights_note="synthetic")
    assert manifest.schema_version == 2
    assert (project / "project.db").exists()
    snapshot = _json.loads((project / "manifest.json").read_text())
    assert snapshot["schema_version"] == 2
    loaded = load_project(project)
    assert loaded.project_id == manifest.project_id
    assert loaded.source.width == 8 and loaded.source.height == 8
    assert loaded.head_op == -1

    loaded.head_op = -1
    save_manifest(project, loaded)
    again = load_project(project)
    assert again.source.blob == manifest.source.blob
    assert again.schema_version == 2
    # no temp debris from atomic writes
    assert not list(project.rglob(".tmp-*"))


def test_delete_blob(tmp_path):
    store = CASStore(tmp_path / "p")
    h = store.put_bytes(b"x")
    assert store.exists(h)
    assert store.delete(h)
    assert not store.exists(h)
