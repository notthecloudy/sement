from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import uuid
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .schema import (
    Appearance,
    Character,
    Confidence,
    ImageTooLargeError,
    OpRecord,
    ProjectCorruptError,
    ProjectLockedError,
    ProjectManifest,
    Proposal,
    Provenance,
    Region,
    Relation,
    Source,
)

try:  # Windows fallback for the single-writer project lock
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX
    fcntl = None  # type: ignore[assignment]

# Security cap: 16,384 px/side, 64 MP total (security-and-privacy.md §1).
MAX_IMAGE_SIDE = 16384
MAX_IMAGE_PIXELS = 64_000_000

try:
    from PIL import Image as _PILImage

    _PILImage.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
except Exception:  # pragma: no cover - Pillow is a hard dependency in practice
    _PILImage = None  # type: ignore[assignment]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _fsync_dir(path: Path) -> None:
    """Best-effort directory fsync (durability of the rename itself)."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp-{uuid.uuid4().hex}"
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


atomic_write_bytes = _atomic_write_bytes


# ---------------------------------------------------------------------------
# Single-writer project lock (<project>/.lock, non-blocking flock)
# ---------------------------------------------------------------------------


class ProjectLock:
    """Exclusive non-blocking lock on ``<project>/.lock``.

    Acquisition failure raises :class:`ProjectLockedError` immediately.
    Usable as a context manager; also via :func:`project_lock`.
    """

    def __init__(self, project_dir: str | Path):
        self.project_dir = Path(project_dir)
        self.lock_path = self.project_dir / ".lock"
        self._fd: int | None = None

    def acquire(self) -> "ProjectLock":
        if self._fd is not None:
            return self
        self.project_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:  # pragma: no cover - Windows
                import msvcrt

                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            os.close(fd)
            raise ProjectLockedError(
                f"project is locked by another writer: {self.project_dir}"
            ) from exc
        self._fd = fd
        return self

    def release(self) -> None:
        if self._fd is None:
            return
        fd, self._fd = self._fd, None
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_UN)
            else:  # pragma: no cover - Windows
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        finally:
            os.close(fd)

    def __enter__(self) -> "ProjectLock":
        return self.acquire()

    def __exit__(self, *exc) -> bool:
        self.release()
        return False


def project_lock(project_dir: str | Path) -> ProjectLock:
    return ProjectLock(project_dir)


lock_project = project_lock


def acquire_project_lock(project_dir: str | Path) -> ProjectLock:
    return ProjectLock(project_dir).acquire()


# ---------------------------------------------------------------------------
# CAS blob store (byte-compatible with v1: blobs/<hh>/<rest>)
# ---------------------------------------------------------------------------


def _contained_blob_path(root: Path, blob_hash: str) -> Path:
    """CAS path for ``blob_hash``, guaranteed inside ``root``.

    Invalid hashes (e.g. crafted ``../`` traversal) and symlinked prefix
    dirs escaping the CAS root raise ProjectCorruptError before any
    filesystem access outside the project.
    """
    if not isinstance(blob_hash, str) or not _is_hash64(blob_hash):
        raise ProjectCorruptError(f"invalid blob hash {blob_hash!r}: not a SHA-256 hex digest")
    candidate = root / blob_hash[:2] / blob_hash[2:]
    root_resolved = root.resolve()
    resolved = candidate.resolve()
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise ProjectCorruptError(f"blob {blob_hash} escapes CAS root via symlink")
    return candidate


class CASStore:
    """SHA-256 content-addressable store under <project>/blobs/<hh>/<rest>."""

    def __init__(self, project_dir: str | Path):
        self.project_dir = Path(project_dir)
        self.root = self.project_dir / "blobs"

    def path_for(self, blob_hash: str) -> Path:
        return _contained_blob_path(self.root, blob_hash)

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
        hh_dir = p.parent
        is_new_dir = not hh_dir.exists()
        _atomic_write_bytes(p, data)
        if is_new_dir:
            _fsync_dir(self.root)
        return h

    def get_bytes(self, blob_hash: str) -> bytes:
        return self.path_for(blob_hash).read_bytes()

    def exists(self, blob_hash: str) -> bool:
        if not blob_hash:
            return False
        try:
            return self.path_for(blob_hash).exists()
        except ProjectCorruptError:
            return False

    def delete(self, blob_hash: str) -> bool:
        try:
            self.path_for(blob_hash).unlink()
            return True
        except (FileNotFoundError, ProjectCorruptError):
            return False

    def remove(self, blob_hash: str) -> bool:
        return self.delete(blob_hash)

    # --- integrity / GC (operate on freshly loaded on-disk state) ---
    def verify(self) -> dict[str, Any]:
        manifest = load_project(self.project_dir)
        return verify_manifest(
            self.project_dir, manifest, _scan_pending_records(self.project_dir)
        )

    def gc(self, dry_run: bool = True) -> dict[str, Any]:
        manifest = load_project(self.project_dir)
        return gc_manifest(
            self.project_dir,
            manifest,
            _scan_pending_records(self.project_dir),
            dry_run=dry_run,
        )


# Aliases
Store = CASStore
ContentAddressableStore = CASStore


def put_bytes(project_dir: str | Path, data: bytes) -> str:
    return CASStore(project_dir).put_bytes(data)


def get_bytes(project_dir: str | Path, blob_hash: str) -> bytes:
    return CASStore(project_dir).get_bytes(blob_hash)


def manifest_path(project_dir: str | Path) -> Path:
    return Path(project_dir) / "manifest.json"


def db_path(project_dir: str | Path) -> Path:
    return Path(project_dir) / "project.db"


# ---------------------------------------------------------------------------
# Hash chain (project-format.md §2)
# ---------------------------------------------------------------------------


def genesis_hash(project_id: str) -> str:
    return hashlib.sha256(f"sement-v2-genesis:{project_id}".encode()).hexdigest()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=str)


def compute_op_hash(
    *,
    parent_hash: str,
    idx: int,
    type_: str,
    catalogue_op: str,
    plan_hash: str,
    region_id: str | None,
    input_blob: str | None,
    output_blob: str | None,
    affected_blob: str | None,
    params: dict[str, Any],
    seed: int | None,
    actor: str,
    confirm_degraded: bool,
    providers_used: list[str],
    degraded: bool,
) -> str:
    payload = {
        "parent_hash": parent_hash,
        "idx": idx,
        "type": type_,
        "catalogue_op": catalogue_op or type_,
        "plan_hash": plan_hash,
        "region_id": region_id,
        "input_blob": input_blob,
        "output_blob": output_blob,
        "affected_blob": affected_blob,
        "params": params,
        "seed": seed,
        "actor": actor,
        "confirm_degraded": bool(confirm_degraded),
        "providers_used": list(providers_used or []),
        "degraded": bool(degraded),
    }
    return hashlib.sha256(_canonical_json(payload).encode()).hexdigest()


def op_record_hash(op: OpRecord) -> str:
    return compute_op_hash(
        parent_hash=op.parent_hash,
        idx=op.index,
        type_=op.type,
        catalogue_op=op.catalogue_op,
        plan_hash=op.plan_hash,
        region_id=op.region_id,
        input_blob=op.input_blob,
        output_blob=op.output_blob,
        affected_blob=op.affected_blob,
        params=op.params,
        seed=op.seed,
        actor=op.actor,
        confirm_degraded=op.confirm_degraded,
        providers_used=op.providers_used,
        degraded=op.degraded,
    )


# ---------------------------------------------------------------------------
# SQLite project.db (project-format.md §2, pending kept as files per M0 spec)
# ---------------------------------------------------------------------------

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS blobs (
    hash TEXT PRIMARY KEY,
    size_bytes INTEGER NOT NULL,
    created_ts TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS characters (
    id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    bbox TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS regions (
    id TEXT PRIMARY KEY,
    character_id TEXT REFERENCES characters(id),
    label TEXT,
    custom INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'accepted',
    scope TEXT NOT NULL DEFAULT 'character',
    derived_from TEXT NOT NULL DEFAULT '[]',
    geometry_head_op INTEGER,
    mask_blob TEXT NOT NULL,
    bbox TEXT NOT NULL DEFAULT '[]',
    depth_rank INTEGER NOT NULL DEFAULT 0,
    visible INTEGER NOT NULL DEFAULT 1,
    occluded_by TEXT NOT NULL DEFAULT '[]',
    stale INTEGER NOT NULL DEFAULT 0,
    confidence TEXT NOT NULL DEFAULT '{}',
    appearance TEXT,
    provenance TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS proposals (
    id TEXT PRIMARY KEY,
    label TEXT,
    prompt TEXT NOT NULL DEFAULT '',
    character_id TEXT,
    scope TEXT NOT NULL DEFAULT 'character',
    status TEXT NOT NULL DEFAULT 'proposal',
    derived_from TEXT NOT NULL DEFAULT '[]',
    mask_blob TEXT NOT NULL,
    bbox TEXT NOT NULL DEFAULT '[]',
    confidence TEXT NOT NULL DEFAULT '{}',
    appearance TEXT,
    provenance TEXT NOT NULL DEFAULT '{}',
    source_head_op INTEGER NOT NULL DEFAULT -1,
    source_sha256 TEXT NOT NULL DEFAULT '',
    custom INTEGER NOT NULL DEFAULT 0,
    stale INTEGER NOT NULL DEFAULT 0,
    depth_rank INTEGER NOT NULL DEFAULT 0,
    visible INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS relations (
    type TEXT NOT NULL,
    from_id TEXT NOT NULL,
    to_id TEXT NOT NULL,
    UNIQUE (type, from_id, to_id)
);
CREATE TABLE IF NOT EXISTS analyses (
    idx INTEGER PRIMARY KEY,
    record TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ops (
    op_id TEXT PRIMARY KEY,
    idx INTEGER NOT NULL,
    parent_id TEXT REFERENCES ops(op_id),
    parent_hash TEXT NOT NULL DEFAULT '',
    op_hash TEXT NOT NULL DEFAULT '',
    type TEXT NOT NULL,
    catalogue_op TEXT NOT NULL DEFAULT '',
    plan_hash TEXT NOT NULL DEFAULT '',
    region_id TEXT REFERENCES regions(id),
    input_blob TEXT,
    output_blob TEXT,
    affected_blob TEXT,
    uncertainty_blob TEXT,
    stage_blobs TEXT NOT NULL DEFAULT '{}',
    params TEXT NOT NULL DEFAULT '{}',
    seed INTEGER,
    actor TEXT NOT NULL DEFAULT 'user',
    confirm_degraded INTEGER NOT NULL DEFAULT 0,
    providers_used TEXT NOT NULL DEFAULT '[]',
    degraded INTEGER NOT NULL DEFAULT 0,
    degraded_reasons TEXT NOT NULL DEFAULT '[]',
    endpoint_error_px REAL,
    metrics TEXT NOT NULL DEFAULT '{}',
    ts TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS ops_parent ON ops(parent_id);
"""


def _connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.isolation_level = None  # explicit BEGIN IMMEDIATE control
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute("PRAGMA synchronous=FULL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _j(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=str)


def _uj(text: Any, default: Any) -> Any:
    if text is None:
        return default
    try:
        return json.loads(text)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ProjectCorruptError(f"corrupt JSON in project.db: {exc}") from exc


def _is_hash64(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value.lower())
    )


def _collect_blob_refs(manifest: ProjectManifest) -> dict[str, list[str]]:
    refs: dict[str, list[str]] = {}

    def add(h: Any, ctx: str) -> None:
        if h and isinstance(h, str):
            refs.setdefault(h, []).append(ctx)

    add(manifest.source.blob, "source")
    add(manifest.source.clean_plate_blob, "source.clean_plate")
    for r in manifest.regions:
        add(r.mask_blob, f"region {r.id}")
    for p in manifest.proposals:
        add(p.mask_blob, f"proposal {p.id}")
    for op in manifest.ops:
        for name in ("input_blob", "output_blob", "affected_blob", "uncertainty_blob"):
            add(getattr(op, name), f"op {op.index} {name}")
        for stage, h in (op.stage_blobs or {}).items():
            add(h, f"op {op.index} stage {stage}")

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, val in node.items():
                if key in (
                    "mask_blob", "blob", "input_blob", "output_blob",
                    "affected_blob", "uncertainty_blob", "clean_plate_blob",
                ) and _is_hash64(val):
                    add(val, "analyses record")
                walk(val)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    for rec in manifest.analyses:
        walk(rec)
    return refs


def _insert_all(
    conn: sqlite3.Connection, manifest: ProjectManifest, project_dir: Path
) -> None:
    for table in ("ops", "regions", "proposals", "relations", "analyses", "characters", "blobs", "meta"):
        conn.execute(f"DELETE FROM {table}")

    head = manifest.ops[manifest.head_op] if 0 <= manifest.head_op < len(manifest.ops) else None
    meta = {
        "project_id": manifest.project_id,
        "schema_version": "2",
        "source_blob": manifest.source.blob,
        "source_width": str(manifest.source.width),
        "source_height": str(manifest.source.height),
        "source_kind": manifest.source.kind,
        "rights_note": manifest.source.rights_note,
        "head_op": str(manifest.head_op),
        "head_op_hash": (head.op_hash if head and head.op_hash else genesis_hash(manifest.project_id)),
        "created_ts": _now(),
        "app_version": "",
    }
    if manifest.source.clean_plate_blob:
        meta["clean_plate_blob"] = manifest.source.clean_plate_blob
    if head is not None and head.op_id:
        meta["head_op_id"] = head.op_id
    for k, v in meta.items():
        conn.execute("INSERT INTO meta(key, value) VALUES (?, ?)", (k, v))

    refs = _collect_blob_refs(manifest)
    store = CASStore(project_dir)
    for h in refs:
        p = store.path_for(h)
        size = p.stat().st_size if p.exists() else 0
        conn.execute(
            "INSERT OR IGNORE INTO blobs(hash, size_bytes, created_ts) VALUES (?, ?, ?)",
            (h, int(size), _now()),
        )

    for c in manifest.characters:
        conn.execute(
            "INSERT INTO characters(id, label, bbox) VALUES (?, ?, ?)",
            (c.id, c.label, _j(list(c.bbox))),
        )

    for r in manifest.regions:
        conn.execute(
            """INSERT INTO regions(id, character_id, label, custom, status, scope,
               derived_from, geometry_head_op, mask_blob, bbox, depth_rank, visible,
               occluded_by, stale, confidence, appearance, provenance)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                r.id, r.character_id, r.label, int(bool(r.custom)), r.status, r.scope,
                _j(list(r.derived_from)), r.geometry_head_op, r.mask_blob,
                _j(list(r.bbox)), int(r.depth_rank), int(bool(r.visible)),
                _j(list(r.occluded_by)), int(bool(r.stale)),
                _j(r.confidence.model_dump(mode="json")),
                _j(r.appearance.model_dump(mode="json")) if r.appearance else None,
                _j(r.provenance.model_dump(mode="json")),
            ),
        )

    for p in manifest.proposals:
        conn.execute(
            """INSERT INTO proposals(id, label, prompt, character_id, scope, status,
               derived_from, mask_blob, bbox, confidence, appearance, provenance,
               source_head_op, source_sha256, custom, stale, depth_rank, visible)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                p.id, p.label, p.prompt, p.character_id, p.scope, p.status,
                _j(list(p.derived_from)), p.mask_blob, _j(list(p.bbox)),
                _j(p.confidence.model_dump(mode="json")),
                _j(p.appearance.model_dump(mode="json")) if p.appearance else None,
                _j(p.provenance.model_dump(mode="json")),
                int(p.source_head_op), p.source_sha256,
                int(bool(p.custom)), int(bool(p.stale)), int(p.depth_rank),
                int(bool(p.visible)),
            ),
        )

    for rel in manifest.relations:
        conn.execute(
            "INSERT OR IGNORE INTO relations(type, from_id, to_id) VALUES (?, ?, ?)",
            (rel.type, rel.from_id, rel.to),
        )

    for i, rec in enumerate(manifest.analyses):
        conn.execute(
            "INSERT INTO analyses(idx, record) VALUES (?, ?)", (i, _j(rec))
        )

    for op in manifest.ops:
        conn.execute(
            """INSERT INTO ops(op_id, idx, parent_id, parent_hash, op_hash, type,
               catalogue_op, plan_hash, region_id, input_blob, output_blob,
               affected_blob, uncertainty_blob, stage_blobs, params, seed, actor,
               confirm_degraded, providers_used, degraded, degraded_reasons,
               endpoint_error_px, metrics, ts)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                op.op_id or f"op-{op.index}", int(op.index), op.parent_id,
                op.parent_hash, op.op_hash, op.type, op.catalogue_op or op.type,
                op.plan_hash, op.region_id, op.input_blob, op.output_blob,
                op.affected_blob, op.uncertainty_blob, _j(op.stage_blobs or {}),
                _j(op.params), op.seed, op.actor, int(bool(op.confirm_degraded)),
                _j(list(op.providers_used)), int(bool(op.degraded)),
                _j(list(op.degraded_reasons)), op.endpoint_error_px,
                _j(op.metrics), op.ts,
            ),
        )


def _write_db(project_dir: str | Path, manifest: ProjectManifest) -> None:
    project_dir = Path(project_dir)
    project_dir.mkdir(parents=True, exist_ok=True)
    try:
        conn = _connect(db_path(project_dir))
        try:
            conn.executescript(_SCHEMA_SQL)
            conn.execute("PRAGMA user_version=2")
            conn.execute("BEGIN IMMEDIATE")
            try:
                _insert_all(conn, manifest, project_dir)
                conn.execute("COMMIT")
            except BaseException:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
        finally:
            conn.close()
    except sqlite3.DatabaseError as exc:
        raise ProjectCorruptError(f"project.db is unreadable: {exc}") from exc


def _write_snapshot(project_dir: str | Path, manifest: ProjectManifest) -> None:
    project_dir = Path(project_dir)
    project_dir.mkdir(parents=True, exist_ok=True)
    data = json.dumps(
        manifest.model_dump(by_alias=True, mode="json"), indent=2, sort_keys=True
    ).encode() + b"\n"
    _atomic_write_bytes(manifest_path(project_dir), data)


def save_project(project_dir: str | Path, manifest: ProjectManifest) -> None:
    """Persist manifest: DB transaction first, generated snapshot second."""
    _write_db(project_dir, manifest)
    _write_snapshot(project_dir, manifest)


def save_manifest(project_dir: str | Path, manifest: ProjectManifest) -> None:
    save_project(project_dir, manifest)


def _db_to_manifest(conn: sqlite3.Connection) -> ProjectManifest:
    meta = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM meta")}
    try:
        source = Source(
            blob=meta["source_blob"],
            width=int(meta["source_width"]),
            height=int(meta["source_height"]),
            kind=meta.get("source_kind", "photo"),
            rights_note=meta.get("rights_note", ""),
            clean_plate_blob=meta.get("clean_plate_blob") or None,
        )
        project_id = meta["project_id"]
        head_op = int(meta.get("head_op", "-1"))
    except (KeyError, ValueError) as exc:
        raise ProjectCorruptError(f"project.db meta is incomplete: {exc}") from exc

    characters = [
        Character(id=r["id"], label=r["label"], bbox=list(_uj(r["bbox"], [])))
        for r in conn.execute("SELECT * FROM characters ORDER BY rowid")
    ]
    regions = [
        Region(
            id=r["id"], character_id=r["character_id"], label=r["label"],
            custom=bool(r["custom"]), status=r["status"], scope=r["scope"],
            derived_from=list(_uj(r["derived_from"], [])),
            geometry_head_op=r["geometry_head_op"], mask_blob=r["mask_blob"],
            bbox=list(_uj(r["bbox"], [])), depth_rank=int(r["depth_rank"]),
            visible=bool(r["visible"]), occluded_by=list(_uj(r["occluded_by"], [])),
            confidence=Confidence(**_uj(r["confidence"], {})),
            appearance=(Appearance(**_uj(r["appearance"], {})) if r["appearance"] else None),
            stale=bool(r["stale"]), provenance=Provenance(**_uj(r["provenance"], {})),
        )
        for r in conn.execute("SELECT * FROM regions ORDER BY rowid")
    ]
    proposals = [
        Proposal(
            id=r["id"], label=r["label"], prompt=r["prompt"],
            character_id=r["character_id"], scope=r["scope"], status=r["status"],
            derived_from=list(_uj(r["derived_from"], [])),
            mask_blob=r["mask_blob"], bbox=list(_uj(r["bbox"], [])),
            confidence=Confidence(**_uj(r["confidence"], {})),
            appearance=(Appearance(**_uj(r["appearance"], {})) if r["appearance"] else None),
            provenance=Provenance(**_uj(r["provenance"], {})),
            source_head_op=int(r["source_head_op"]), source_sha256=r["source_sha256"],
            custom=bool(r["custom"]), stale=bool(r["stale"]),
            depth_rank=int(r["depth_rank"]), visible=bool(r["visible"]),
        )
        for r in conn.execute("SELECT * FROM proposals ORDER BY rowid")
    ]
    relations = [
        Relation(type=r["type"], **{"from": r["from_id"]}, to=r["to_id"])
        for r in conn.execute("SELECT * FROM relations ORDER BY rowid")
    ]
    analyses = [
        _uj(r["record"], {})
        for r in conn.execute("SELECT record FROM analyses ORDER BY idx")
    ]
    ops = [
        OpRecord(
            index=int(r["idx"]), type=r["type"], plan_hash=r["plan_hash"],
            op_id=r["op_id"], parent_id=r["parent_id"], parent_hash=r["parent_hash"],
            op_hash=r["op_hash"], catalogue_op=r["catalogue_op"],
            region_id=r["region_id"], input_blob=r["input_blob"],
            output_blob=r["output_blob"], affected_blob=r["affected_blob"],
            uncertainty_blob=r["uncertainty_blob"],
            stage_blobs=dict(_uj(r["stage_blobs"], {}) or {}),
            params=dict(_uj(r["params"], {}) or {}), seed=r["seed"],
            actor=r["actor"] or "user", confirm_degraded=bool(r["confirm_degraded"]),
            providers_used=list(_uj(r["providers_used"], [])),
            degraded=bool(r["degraded"]),
            degraded_reasons=list(_uj(r["degraded_reasons"], [])),
            endpoint_error_px=r["endpoint_error_px"],
            metrics=dict(_uj(r["metrics"], {}) or {}), ts=r["ts"],
        )
        for r in conn.execute("SELECT * FROM ops ORDER BY idx")
    ]
    head_rec = ops[head_op] if 0 <= head_op < len(ops) else None
    return ProjectManifest(
        schema_version=2,
        project_id=project_id,
        source=source,
        characters=characters,
        regions=regions,
        proposals=proposals,
        relations=relations,
        analyses=[a if isinstance(a, dict) else {"record": a} for a in analyses],
        ops=ops,
        head_op=head_op,
        head_op_id=(head_rec.op_id if head_rec else None),
        head_op_hash=(head_rec.op_hash if head_rec and head_rec.op_hash else genesis_hash(project_id)),
    )


def _load_db(project_dir: Path) -> ProjectManifest:
    path = db_path(project_dir)
    try:
        conn = _connect(path)
        try:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version not in (1, 2):
                raise ProjectCorruptError(
                    f"unsupported project.db user_version={version!r}")
            tables = {
                r[0] for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'")
            }
            required = {"meta", "blobs", "characters", "regions", "proposals",
                        "relations", "analyses", "ops"}
            if not required.issubset(tables):
                raise ProjectCorruptError(
                    f"project.db missing tables: {sorted(required - tables)}")
            manifest = _db_to_manifest(conn)
            if version == 1:
                conn.execute("PRAGMA user_version=2")
            return manifest
        finally:
            conn.close()
    except ProjectCorruptError:
        raise
    except sqlite3.DatabaseError as exc:
        raise ProjectCorruptError(f"project.db is corrupt: {exc}") from exc


def _sweep_tmp(project_dir: Path) -> None:
    candidates: list[Path] = []
    if project_dir.exists():
        candidates.extend(project_dir.glob(".tmp-*"))
        blobs = project_dir / "blobs"
        if blobs.exists() and not blobs.is_symlink():
            # Skip symlinked prefix dirs: never unlink through a symlink.
            for hh in blobs.iterdir():
                if hh.is_dir() and not hh.is_symlink():
                    candidates.extend(hh.glob(".tmp-*"))
    for p in candidates:
        try:
            if p.is_file() and not p.is_symlink():
                p.unlink()
        except OSError:
            pass


def _maybe_regen_snapshot(project_dir: Path, manifest: ProjectManifest) -> None:
    """Regenerate a stale/missing/corrupt v2 snapshot; DB is authoritative.

    A v1 snapshot (pre-migration) is left untouched until first save.
    """
    snap = manifest_path(project_dir)
    regen = not snap.exists()
    if not regen:
        try:
            data = json.loads(snap.read_text())
        except (OSError, json.JSONDecodeError):
            regen = True
        else:
            if isinstance(data, dict) and data.get("schema_version") == 2:
                regen = (
                    data.get("head_op") != manifest.head_op
                    or data.get("project_id") != manifest.project_id
                    or data.get("head_op_id") != manifest.head_op_id
                )
            else:
                regen = False  # v1 snapshot: stays until first save
    if regen:
        try:
            _write_snapshot(project_dir, manifest)
        except Exception:
            pass


def _migrate_to_v2(m: ProjectManifest) -> ProjectManifest:
    """v1 -> v2 mapping (migration-from-poc.md §3, region-model §9)."""
    head_blob = m.source.blob
    if 0 <= m.head_op < len(m.ops) and m.ops[m.head_op].output_blob:
        head_blob = m.ops[m.head_op].output_blob

    # relations-derived caches (depth_rank / occluded_by recomputed)
    part_parents: dict[str, list[str]] = {}
    occluders: dict[str, list[str]] = {}
    for rel in m.relations:
        if rel.type == "PART_OF":
            part_parents.setdefault(rel.from_id, []).append(rel.to)
        elif rel.type == "OCCLUDES":
            occluders.setdefault(rel.to, []).append(rel.from_id)

    def depth(region_id: str, seen: frozenset[str] = frozenset()) -> int:
        if region_id in seen:
            return 0
        parents = [p for p in part_parents.get(region_id, [])]
        if not parents:
            return 0
        return 1 + max(depth(p, seen | {region_id}) for p in parents)

    regions: list[Region] = []
    for r in m.regions:
        geo = -1 if r.stale else m.head_op
        prov = r.provenance.model_copy(deep=True)
        if prov.source_head_op is None:
            prov.source_head_op = geo
        if not prov.source_image_hash:
            prov.source_image_hash = head_blob
        regions.append(
            Region(
                id=r.id, character_id=r.character_id, label=r.label,
                custom=r.custom, status="accepted",
                scope="character" if r.character_id else "scene",
                derived_from=[], geometry_head_op=geo, mask_blob=r.mask_blob,
                bbox=list(r.bbox), depth_rank=depth(r.id), visible=r.visible,
                occluded_by=list(occluders.get(r.id, [])),
                confidence=r.confidence.model_copy(deep=True),
                appearance=r.appearance.model_copy(deep=True) if r.appearance else None,
                stale=r.stale, provenance=prov,
            )
        )

    genesis = genesis_hash(m.project_id)
    ops: list[OpRecord] = []
    parent_id: str | None = None
    parent_hash = genesis
    for i, old in enumerate(m.ops):
        op_id = old.op_id or uuid.uuid4().hex
        stage = dict(old.stage_blobs or {})
        if old.uncertainty_blob and "holes" not in stage:
            stage["holes"] = old.uncertainty_blob
        op = OpRecord(
            index=i, type=old.type, plan_hash=old.plan_hash, op_id=op_id,
            parent_id=parent_id, parent_hash=parent_hash, op_hash="",
            catalogue_op=old.catalogue_op or old.type, region_id=old.region_id,
            input_blob=old.input_blob, output_blob=old.output_blob,
            affected_blob=old.affected_blob, uncertainty_blob=old.uncertainty_blob,
            stage_blobs=stage, params=dict(old.params), seed=old.seed,
            actor="legacy_unknown", confirm_degraded=False,
            providers_used=list(old.providers_used), degraded=old.degraded,
            degraded_reasons=list(old.degraded_reasons),
            endpoint_error_px=old.endpoint_error_px,
            metrics=dict(old.metrics), ts=old.ts,
        )
        op.op_hash = op_record_hash(op)
        ops.append(op)
        parent_id, parent_hash = op_id, op.op_hash

    proposals: list[Proposal] = []
    for rec in m.analyses:
        if not isinstance(rec, dict):
            continue
        for rd in rec.get("replaced_regions") or []:
            if not isinstance(rd, dict) or not rd.get("mask_blob"):
                continue
            prov_raw = rd.get("provenance") or {}
            prov = Provenance(**prov_raw) if isinstance(prov_raw, dict) else Provenance()
            prov.source = "historical_replaced"
            old_label = rd.get("label")
            if prov.prompt is None:
                prov.prompt = old_label
            if prov.source_head_op is None:
                prov.source_head_op = int(prov_raw.get("source_head_op") or -1) if isinstance(prov_raw, dict) else -1
            if not prov.source_image_hash:
                prov.source_image_hash = head_blob
            conf_raw = rd.get("confidence") or {}
            proposals.append(
                Proposal(
                    id=uuid.uuid4().hex, label=None,
                    prompt=str(old_label or ""),
                    character_id=rd.get("character_id"),
                    scope="character" if rd.get("character_id") else "scene",
                    status="proposal", derived_from=[],
                    mask_blob=str(rd["mask_blob"]),
                    bbox=list(rd.get("bbox") or []),
                    confidence=Confidence(**conf_raw) if isinstance(conf_raw, dict) else Confidence(),
                    appearance=(Appearance(**rd["appearance"]) if isinstance(rd.get("appearance"), dict) else None),
                    provenance=prov,
                    source_head_op=int(prov.source_head_op or -1),
                    source_sha256=prov.source_image_hash or head_blob,
                )
            )

    head_rec = ops[m.head_op] if 0 <= m.head_op < len(ops) else None
    return ProjectManifest(
        schema_version=2, project_id=m.project_id, source=m.source.model_copy(deep=True),
        characters=[c.model_copy(deep=True) for c in m.characters],
        regions=regions, proposals=proposals,
        landmarks=[lm.model_copy(deep=True) for lm in m.landmarks],
        relations=[rel.model_copy(deep=True) for rel in m.relations],
        analyses=list(m.analyses), ops=ops, head_op=m.head_op,
        head_op_id=head_rec.op_id if head_rec else None,
        head_op_hash=head_rec.op_hash if head_rec else genesis,
    )


def load_project(project_dir: str | Path) -> ProjectManifest:
    project_dir = Path(project_dir)
    _sweep_tmp(project_dir)
    if db_path(project_dir).exists():
        manifest = _load_db(project_dir)
        _maybe_regen_snapshot(project_dir, manifest)
        return manifest
    snap = manifest_path(project_dir)
    if not snap.exists():
        raise FileNotFoundError(str(snap))
    try:
        data = json.loads(snap.read_text())
    except json.JSONDecodeError as exc:
        raise ProjectCorruptError(f"manifest.json is corrupt: {exc}") from exc
    if not isinstance(data, dict):
        raise ProjectCorruptError("manifest.json is not a JSON object")
    version = data.get("schema_version", 1)
    if version not in (1, 2):
        raise ProjectCorruptError(f"unsupported schema_version={version!r}")
    try:
        manifest = ProjectManifest.model_validate(data)
    except Exception as exc:
        raise ProjectCorruptError(f"manifest.json is invalid: {exc}") from exc
    if version == 1:
        manifest = _migrate_to_v2(manifest)
    # Build the authoritative DB from the snapshot; snapshot file untouched.
    _write_db(project_dir, manifest)
    return manifest


def load_manifest(project_dir: str | Path) -> ProjectManifest:
    return load_project(project_dir)


# ---------------------------------------------------------------------------
# Verify + GC
# ---------------------------------------------------------------------------


def _scan_pending_records(project_dir: Path) -> list[dict[str, Any]]:
    pending_dir = Path(project_dir) / "pending"
    out: list[dict[str, Any]] = []
    if pending_dir.is_dir():
        for p in sorted(pending_dir.glob("*.json")):
            try:
                data = json.loads(p.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(data, dict):
                out.append(data)
    return out


def _pending_blobs(records: Any) -> set[str]:
    out: set[str] = set()
    for rec in records or []:
        if not isinstance(rec, dict):
            continue
        for key in ("preview_blob", "candidate_blob", "affected_blob", "uncertainty_blob"):
            v = rec.get(key)
            if v:
                out.add(str(v))
    return out


def _head_chain_ops(manifest: ProjectManifest) -> list[OpRecord]:
    if manifest.head_op < 0 or manifest.head_op >= len(manifest.ops):
        return []
    by_id = {op.op_id: op for op in manifest.ops if op.op_id}
    chain: list[OpRecord] = []
    cur: OpRecord | None = manifest.ops[manifest.head_op]
    seen: set[str] = set()
    while cur is not None:
        chain.append(cur)
        if cur.op_id in seen:
            break
        if cur.op_id:
            seen.add(cur.op_id)
        cur = by_id.get(cur.parent_id) if cur.parent_id else None
    chain.reverse()
    return chain


def verify_manifest(
    project_dir: str | Path,
    manifest: ProjectManifest,
    pending_records: Any = (),
) -> dict[str, Any]:
    project_dir = Path(project_dir)
    store = CASStore(project_dir)
    errors: list[str] = []
    missing: list[str] = []
    mismatches: list[str] = []
    dangling: list[str] = []

    refs = _collect_blob_refs(manifest)
    for h in _pending_blobs(pending_records):
        refs.setdefault(h, []).append("pending result")
    for h, ctxs in refs.items():
        try:
            p = store.path_for(h)
        except ProjectCorruptError as exc:
            errors.append(str(exc))
            for ctx in ctxs:
                dangling.append(f"{ctx} references invalid blob {h!r}")
            continue
        if not p.exists():
            if h not in missing:
                missing.append(h)
            for ctx in ctxs:
                dangling.append(f"{ctx} references missing blob {h}")
        else:
            digest = hashlib.sha256()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    digest.update(chunk)
            if digest.hexdigest() != h:
                mismatches.append(h)
                errors.append(f"blob {h} content does not hash to its name")

    char_ids = {c.id for c in manifest.characters}
    region_ids = {r.id for r in manifest.regions}
    proposal_ids = {p.id for p in manifest.proposals}
    if len(region_ids) != len(manifest.regions):
        errors.append("duplicate region ids")
    if len(proposal_ids) != len(manifest.proposals):
        errors.append("duplicate proposal ids")
    for r in manifest.regions:
        if r.character_id is not None and r.character_id not in char_ids:
            dangling.append(f"region {r.id} references missing character {r.character_id}")
        for src in r.derived_from or []:
            if src not in region_ids and src not in proposal_ids:
                dangling.append(f"region {r.id} derived_from missing {src}")
    for p in manifest.proposals:
        for src in p.derived_from or []:
            if src not in region_ids and src not in proposal_ids:
                dangling.append(f"proposal {p.id} derived_from missing {src}")
    for rel in manifest.relations:
        if rel.from_id not in region_ids and rel.from_id not in proposal_ids:
            dangling.append(f"relation {rel.type} from missing {rel.from_id}")
        if (rel.to not in region_ids and rel.to not in char_ids
                and rel.to not in proposal_ids):
            dangling.append(f"relation {rel.type} to missing {rel.to}")

    by_id: dict[str, OpRecord] = {}
    for op in manifest.ops:
        if not op.op_id:
            errors.append(f"op at index {op.index} has no op_id")
            continue
        if op.op_id in by_id:
            errors.append(f"duplicate op_id {op.op_id}")
        by_id[op.op_id] = op
    genesis = genesis_hash(manifest.project_id)
    for op in manifest.ops:
        if op.parent_id is None:
            expected_parent_hash = genesis
        elif op.parent_id in by_id:
            expected_parent_hash = by_id[op.parent_id].op_hash
        else:
            dangling.append(f"op {op.op_id} references missing parent {op.parent_id}")
            expected_parent_hash = op.parent_hash
        if op.parent_hash and op.parent_hash != expected_parent_hash:
            errors.append(f"op {op.op_id} parent_hash mismatch")
        if op.op_hash:
            if op_record_hash(op) != op.op_hash:
                errors.append(f"op {op.op_id} op_hash mismatch")
        else:
            errors.append(f"op {op.op_id} has empty op_hash")

    if not (-1 <= manifest.head_op < len(manifest.ops)):
        errors.append(f"head_op {manifest.head_op} out of range")
    elif manifest.head_op >= 0:
        head = manifest.ops[manifest.head_op]
        if manifest.head_op_id and head.op_id != manifest.head_op_id:
            errors.append("head_op_id does not match head op")

    # parent-chain cycle check from head
    if manifest.head_op >= 0:
        seen: set[str] = set()
        cur = manifest.ops[manifest.head_op]
        while cur is not None and cur.op_id:
            if cur.op_id in seen:
                errors.append("cycle in op parent chain")
                break
            seen.add(cur.op_id)
            cur = by_id.get(cur.parent_id) if cur.parent_id else None

    return {
        "ok": not (errors or missing or mismatches or dangling),
        "errors": errors,
        "missing_blobs": missing,
        "hash_mismatches": mismatches,
        "dangling_refs": dangling,
        "checked_blobs": len(refs),
    }


def verify_project(project_dir: str | Path) -> dict[str, Any]:
    return CASStore(project_dir).verify()


def _gc_roots(manifest: ProjectManifest, pending_records: Any) -> set[str]:
    roots: set[str] = {manifest.source.blob}
    if manifest.source.clean_plate_blob:
        roots.add(manifest.source.clean_plate_blob)
    for r in manifest.regions:
        roots.add(r.mask_blob)
    for p in manifest.proposals:
        roots.add(p.mask_blob)
    for op in _head_chain_ops(manifest):
        for name in ("input_blob", "output_blob", "affected_blob", "uncertainty_blob"):
            v = getattr(op, name)
            if v:
                roots.add(v)
        for v in (op.stage_blobs or {}).values():
            if v:
                roots.add(str(v))
    roots.update(_pending_blobs(pending_records))
    return roots


def _enumerate_blob_files(project_dir: Path) -> tuple[list[tuple[str, Path, int]], list[Path]]:
    blobs: list[tuple[str, Path, int]] = []
    tmps: list[Path] = []
    root = Path(project_dir) / "blobs"
    if root.is_dir():
        for hh in sorted(root.iterdir()):
            # Never enumerate through a symlinked prefix dir (containment).
            if hh.is_symlink() or not hh.is_dir() or len(hh.name) != 2:
                continue
            for f in sorted(hh.iterdir()):
                if f.is_symlink():
                    continue
                if f.name.startswith(".tmp-"):
                    tmps.append(f)
                elif f.is_file() and _is_hash64(hh.name + f.name):
                    blobs.append((hh.name + f.name, f, f.stat().st_size))
    return blobs, tmps


def gc_manifest(
    project_dir: str | Path,
    manifest: ProjectManifest,
    pending_records: Any = (),
    dry_run: bool = True,
) -> dict[str, Any]:
    project_dir = Path(project_dir)
    roots = _gc_roots(manifest, pending_records)
    files, tmps = _enumerate_blob_files(project_dir)
    candidates = [h for h, _p, _s in files if h not in roots]
    sizes = {h: s for h, _p, s in files}
    report: dict[str, Any] = {
        "dry_run": bool(dry_run),
        "candidates": candidates,
        "orphans": list(candidates),
        "candidate_count": len(candidates),
        "bytes": int(sum(sizes.get(h, 0) for h in candidates)),
        "deleted": [],
    }
    if dry_run:
        return report
    deleted: list[str] = []
    for h, p, _s in files:
        if h in candidates:
            try:
                p.unlink()
                deleted.append(h)
            except OSError:
                pass
            try:
                p.parent.rmdir()
            except OSError:
                pass
    for p in tmps:
        try:
            p.unlink()
        except OSError:
            pass
    report["deleted"] = deleted
    # Refresh blobs registry (rows for deleted hashes) after file deletion.
    save_project(project_dir, manifest)
    return report


def gc_project(project_dir: str | Path, dry_run: bool = True) -> dict[str, Any]:
    return CASStore(project_dir).gc(dry_run=dry_run)


# ---------------------------------------------------------------------------
# Project creation
# ---------------------------------------------------------------------------


def _image_size(data: bytes) -> tuple[int, int]:
    if _PILImage is not None:
        prev = _PILImage.MAX_IMAGE_PIXELS
        try:
            _PILImage.MAX_IMAGE_PIXELS = None
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with _PILImage.open(__import__("io").BytesIO(data)) as im:
                    return int(im.size[0]), int(im.size[1])
        except Exception:
            pass
        finally:
            _PILImage.MAX_IMAGE_PIXELS = prev
    arr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ProjectCorruptError("cannot decode source image")
    h, w = arr.shape[:2]
    return int(w), int(h)


def _check_image_limits(width: int, height: int) -> None:
    if width > MAX_IMAGE_SIDE or height > MAX_IMAGE_SIDE or width * height > MAX_IMAGE_PIXELS:
        raise ImageTooLargeError(
            f"image {width}x{height} exceeds limits "
            f"(side<={MAX_IMAGE_SIDE}px, pixels<={MAX_IMAGE_PIXELS})")


def init_project(
    project_dir: str | Path,
    image_path: str | Path,
    kind: str = "photo",
    rights_note: str = "",
    project_id: str | None = None,
) -> ProjectManifest:
    data = Path(image_path).read_bytes()
    width, height = _image_size(data)
    _check_image_limits(width, height)
    project_dir = Path(project_dir)
    project_dir.mkdir(parents=True, exist_ok=True)
    store = CASStore(project_dir)
    blob = store.put_bytes(data)
    manifest = ProjectManifest(
        schema_version=2,
        project_id=project_id or uuid.uuid4().hex,
        source=Source(blob=blob, width=width, height=height, kind=kind, rights_note=rights_note),
        characters=[],
        regions=[],
        proposals=[],
        landmarks=[],
        relations=[],
        analyses=[],
        ops=[],
        head_op=-1,
        head_op_id=None,
        head_op_hash=None,
    )
    manifest.head_op_hash = genesis_hash(manifest.project_id)
    save_project(project_dir, manifest)
    return manifest


create_project = init_project
