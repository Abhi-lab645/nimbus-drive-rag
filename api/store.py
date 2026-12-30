"""Versioned document snapshots. Readers see either side of a completed sync."""
import hashlib
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import embedding
import processing
from connectors import FileTooLarge

SCHEMA = """
CREATE TABLE IF NOT EXISTS state (
    id INTEGER PRIMARY KEY CHECK(id=1), generation INTEGER NOT NULL, fingerprint TEXT NOT NULL
);
INSERT OR IGNORE INTO state VALUES(1,0,'');
CREATE TABLE IF NOT EXISTS docs (
    doc_id TEXT PRIMARY KEY, file_name TEXT NOT NULL, path TEXT NOT NULL,
    revision TEXT NOT NULL, mime_type TEXT NOT NULL, source TEXT NOT NULL,
    archived INTEGER NOT NULL, digest TEXT NOT NULL, reason TEXT
);
CREATE TABLE IF NOT EXISTS chunks (
    doc_id TEXT NOT NULL REFERENCES docs ON DELETE CASCADE, chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL, page INTEGER, vector BLOB NOT NULL, PRIMARY KEY(doc_id,chunk_index)
);
"""
SUPPORTED = {
    "application/pdf", "text/plain", "application/vnd.google-apps.document",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
PIPELINE_VERSION = "2"


def supported(file):
    mime = file.mime_type.split(";")[0].strip().lower()
    if mime in ("", "application/octet-stream"):
        return Path(file.file_name).suffix.lower() in {".pdf", ".txt", ".docx"}
    return mime in SUPPORTED


class Busy(Exception):
    pass


def fingerprint():
    return f"{PIPELINE_VERSION}:{embedding.fingerprint()}"


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=2)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def sync(self, connector):
        result = dict(indexed=0, unchanged=0, metadata_updated=0, deleted=0, skipped=[])
        with self.connection() as db:
            try:
                db.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                if exc.sqlite_errorcode == sqlite3.SQLITE_BUSY:
                    raise Busy from exc
                raise
            state = db.execute("SELECT * FROM state").fetchone()
            rebuild = state["fingerprint"] != fingerprint()
            old = {row["doc_id"]: row for row in db.execute("SELECT * FROM docs")}
            files = connector.list_files()
            remaining = set(old)
            for file in files:
                remaining.discard(file.doc_id)
                previous = old.get(file.doc_id)
                folder_parts = [p.casefold().strip() for p in file.path.split("/")[:-1]]
                if "restricted" in folder_parts:
                    remaining.add(file.doc_id)
                    continue
                archived = "archive" in folder_parts
                same_type = previous and previous["mime_type"] == file.mime_type
                same_revision = same_type and previous["revision"] == file.revision
                if same_revision and not rebuild:
                    if previous["file_name"] == file.file_name and previous["path"] == file.path:
                        result["unchanged"] += 1
                    else:
                        self._rename(db, file, archived)
                        result["metadata_updated"] += 1
                    if previous["reason"]:
                        result["skipped"].append(dict(path=file.path, reason=previous["reason"]))
                    continue
                digest = ""
                reason = None
                chunks = []
                try:
                    if not supported(file):
                        raise processing.SkipDocument("unsupported")
                    data = connector.read(file)
                    digest = hashlib.sha256(data).hexdigest()
                    if same_type and previous["digest"] == digest and not rebuild:
                        self._rename(db, file, archived)
                        result["metadata_updated"] += 1
                        if previous["reason"]:
                            result["skipped"].append(dict(path=file.path, reason=previous["reason"]))
                        continue
                    chunks = processing.parse(file.file_name, file.mime_type, data)
                except (processing.SkipDocument, FileTooLarge) as exc:
                    reason = str(exc)
                    result["skipped"].append(dict(path=file.path, reason=reason))
                db.execute("DELETE FROM docs WHERE doc_id=?", (file.doc_id,))
                db.execute("INSERT INTO docs VALUES (?,?,?,?,?,?,?,?,?)", (
                    file.doc_id, file.file_name, file.path, file.revision, file.mime_type,
                    file.source, archived, digest, reason,
                ))
                for start in range(0, len(chunks), 32):
                    batch = chunks[start:start+32]
                    vectors = embedding.embed([c.text for c in batch])
                    for i, (chunk, vector) in enumerate(zip(batch, vectors, strict=True), start):
                        db.execute("INSERT INTO chunks VALUES(?,?,?,?,?)", (
                            file.doc_id, i, chunk.text, chunk.page,
                            np.asarray(vector, dtype=np.float32).tobytes(),
                        ))
                if chunks:
                    result["indexed"] += 1
            db.executemany("DELETE FROM docs WHERE doc_id=?", [(key,) for key in remaining])
            result["deleted"] = len(remaining)
            changed = rebuild or len(files) != result["unchanged"] or bool(remaining)
            db.execute("UPDATE state SET generation=generation+?, fingerprint=? WHERE id=1",
                       (int(changed), fingerprint()))
            result.update(self._stats(db))
        return result

    @staticmethod
    def _rename(db, file, archived):
        db.execute("UPDATE docs SET file_name=?,path=?,archived=?,revision=? WHERE doc_id=?",
                   (file.file_name, file.path, archived, file.revision, file.doc_id))

    @staticmethod
    def _stats(db):
        return dict(db.execute("""
            SELECT generation,(SELECT count(*) FROM docs WHERE reason IS NULL) AS documents,
                   (SELECT count(*) FROM chunks) AS chunks FROM state
        """).fetchone())

    def stats(self):
        with self.connection() as db:
            return self._stats(db)

    def snapshot(self, filters):
        conditions = []
        values = []
        if not filters.include_archive:
            conditions.append("archived=0")
        for name in ("doc_id", "file_name", "source"):
            value = getattr(filters, name)
            if value is not None:
                conditions.append(f"{name}=?")
                values.append(value)
        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        with self.connection() as db:
            db.execute("BEGIN")
            state = db.execute("SELECT * FROM state").fetchone()
            if state["generation"] and state["fingerprint"] != fingerprint():
                raise ValueError("Embedding configuration changed. Run /sync-drive again.")
            rows = [dict(row) for row in db.execute(
                "SELECT doc_id,file_name,path,source,chunk_index,text,page,vector "
                "FROM docs JOIN chunks USING(doc_id)" + where + " ORDER BY path,chunk_index", values)]
        for row in rows:
            row["vector"] = np.frombuffer(row["vector"], dtype=np.float32)
        return state["generation"], rows
