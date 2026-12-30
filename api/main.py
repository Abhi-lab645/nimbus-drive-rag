"""Run with uvicorn api.main:app from the repository root."""
import hashlib
import logging
import os
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

import embedding
from api.store import Busy, Store
from connectors import DriveConnector, LocalConnector
from search import rag

ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)


class Filters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    file_name: str | None = None
    doc_id: str | None = None
    source: Literal["local", "gdrive"] | None = None
    include_archive: bool = False


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=1500)
    top_k: int = Field(default=8, ge=1, le=16)
    filters: Filters = Field(default_factory=Filters)

    @field_validator("query")
    @classmethod
    def reject_blank(cls, value):
        if not value.strip():
            raise ValueError("Enter a question")
        return value


def create_app(*, connector_factory=None, store=None, mode=None):
    folder_id = os.getenv("DRIVE_FOLDER_ID", "").strip()
    mode = mode or os.getenv("SOURCE_MODE", "gdrive" if folder_id else "local")
    if mode not in ("local", "gdrive"):
        raise ValueError("Set SOURCE_MODE to local or gdrive")
    root = Path(os.getenv("LOCAL_SOURCE_DIR", ROOT / "nimbus_sample_data/drive_upload")).resolve()
    if mode == "gdrive" and not folder_id and connector_factory is None:
        raise ValueError("Set DRIVE_FOLDER_ID when SOURCE_MODE=gdrive")
    if connector_factory is None:
        connector_factory = (lambda: DriveConnector(folder_id)) if mode == "gdrive" else (lambda: LocalConnector(root))
    namespace = folder_id if mode == "gdrive" else str(root)
    key = hashlib.sha256(f"{mode}:{namespace}".encode()).hexdigest()[:24]
    if store is None:
        store = Store(Path(os.getenv("STATE_DIR", ROOT / ".state")) / f"{key}.sqlite3")
    cache = OrderedDict()
    lock = Lock()
    app = FastAPI(title="Nimbus Knowledge API", version="1.0.0",
                  description="Sync a document folder and ask questions with source evidence.")

    @app.get("/health")
    def health():
        return {"status": "ok", "source": mode, **store.stats()}

    @app.post("/sync-drive")
    def sync_drive():
        try:
            return {"source": mode, **store.sync(connector_factory())}
        except Busy as exc:
            raise HTTPException(409, "A sync is already running. Retry when it finishes.") from exc
        except embedding.ModelError as exc:
            raise HTTPException(503, str(exc)) from exc
        except Exception as exc:
            logger.exception("Document synchronization failed")
            raise HTTPException(502, "Sync failed. Check the source, credentials and parser tools in the server log.") from exc

    @app.post("/ask")
    def ask(body: Question):
        try:
            generation, rows = store.snapshot(body.filters)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        if generation == 0:
            raise HTTPException(409, "Run POST /sync-drive before asking a question.")
        cache_key = (generation, body.model_dump_json(), embedding.CHAT_MODEL)
        with lock:
            if cache_key in cache:
                cache.move_to_end(cache_key)
                return {**cache[cache_key], "cached": True}
        try:
            hits = rag.retrieve(body.query, rows, embedding.embed([body.query], query=True),
                                body.top_k) if rows else []
            response = {**rag.answer(body.query, hits), "generation": generation}
        except embedding.ModelError as exc:
            raise HTTPException(503, str(exc)) from exc
        with lock:
            cache[cache_key] = response
            if len(cache) > 256:
                cache.popitem(last=False)
        return {**response, "cached": False}

    return app


app = create_app()
