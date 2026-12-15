import json
import shutil
import sqlite3
import struct
import zlib
from pathlib import Path

import pytest

from conftest import rect_mask, shirt_image, write_png
from sement import cli, mcp_server as ms
from sement.engine import Engine
from sement.schema import ImageTooLargeError, ProjectCorruptError
from sement.store import CASStore


def _setup_ws(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    write_png(ws / "source.png", shirt_image())
    write_png(ws / "shirt_mask.png", rect_mask())
    (ws / "masks.json").write_text(
        json.dumps({"masks": [{"label": "shirt", "mask": "shirt_mask.png"}]}))
    assert "error_code" not in ms.import_image(ws, "proj", "source.png")
    assert "error_code" not in ms.import_manual_masks(ws, "proj", "masks.json")
    return ws


def test_mcp_symlink_escape_rejected(tmp_path):
    ws = _setup_ws(tmp_path)
    outside = tmp_path / "outside.png"
    write_png(outside, shirt_image())
    (ws / "link.png").symlink_to(outside)

    res = ms.import_image(ws, "proj2", "link.png")
    assert res["error_code"] == "E_INVALID_PATH", res

    evil_dir = tmp_path / "evil"
    evil_dir.mkdir()
    (ws / "evillink").symlink_to(evil_dir, target_is_directory=True)
    res = ms.export_image(ws, "proj", "evillink/out.png")
    assert res["error_code"] == "E_INVALID_PATH", res
    assert not (evil_dir / "out.png").exists()


def test_store_blob_symlink_escape_flagged(shirt_project, tmp_path):
    engine = shirt_project["engine"]
    project = shirt_project["project"]
    mask_hash = engine.manifest.regions[0].mask_blob
    hh = mask_hash[:2]
    rest = mask_hash[2:]
    evil_dir = tmp_path / "evil"
    evil_dir.mkdir()
    evil_file = evil_dir / rest
    evil_file.write_bytes(b"evil-bytes")

    real_dir = project / "blobs" / hh
    shutil.rmtree(real_dir)
    real_dir.symlink_to(evil_dir, target_is_directory=True)

    # blob reads refuse to follow the escape, with a coded error
    with pytest.raises(ProjectCorruptError) as ei:
        engine.store.get_bytes(mask_hash)
    assert ei.value.code == "E_PROJECT_CORRUPT"
    # verify reports not-ok instead of reading through the symlink
    report = Engine(project).verify()
    assert report["ok"] is False, report
    assert report["errors"] or report["dangling_refs"]
    # the outside file is untouched
    assert evil_file.read_bytes() == b"evil-bytes"


def test_db_blob_hash_traversal_tamper_flagged(shirt_project, tmp_path):
    engine = shirt_project["engine"]
    project = shirt_project["project"]
    sentinel = tmp_path / "evil"
    sentinel.write_bytes(b"sentinel")

    conn = sqlite3.connect(project / "project.db")
    conn.execute("UPDATE regions SET mask_blob = ?", ("../evil",))
    conn.commit()
    conn.close()

    report = Engine(project).verify()
    assert report["ok"] is False, report
    assert report["errors"] or report["dangling_refs"]
    with pytest.raises(ProjectCorruptError) as ei:
        CASStore(project).get_bytes("../evil")
    assert ei.value.code == "E_PROJECT_CORRUPT"
    assert sentinel.read_bytes() == b"sentinel"


def _oversized_png(path: Path, width=20000, height=10):
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
                     + chunk(b"IEND", b""))


def test_oversized_png_header_engine_create_refused(tmp_path):
    img = tmp_path / "huge.png"
    _oversized_png(img)
    project = tmp_path / "proj"
    with pytest.raises(ImageTooLargeError) as ei:
        Engine.create(project, img)
    assert ei.value.code == "E_IMAGE_TOO_LARGE"
    # no partial project: no manifest/db written
    if project.exists():
        assert not (project / "manifest.json").exists()
        assert not (project / "project.db").exists()


def test_oversized_png_header_cli_init_refused(tmp_path, capsys):
    img = tmp_path / "huge.png"
    _oversized_png(img)
    project = tmp_path / "proj"
    rc = cli.main(["init", str(project), str(img)])
    out, err = capsys.readouterr()
    assert rc == 1
    payload = json.loads(err.strip().splitlines()[-1])
    assert payload["code"] == "E_IMAGE_TOO_LARGE"
    assert out == ""
    if project.exists():
        assert not (project / "manifest.json").exists()
        assert not (project / "project.db").exists()
