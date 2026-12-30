"""Run with uvicorn api.main:app from the repository root."""
import logging
import re
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator

import embedding
from api.store import Busy
from api.connection import Connections, ConnectionRequest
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
    previous_query: str | None = Field(default=None, max_length=1500)
    top_k: int = Field(default=8, ge=1, le=16)
    filters: Filters = Field(default_factory=Filters)

    @field_validator("query")
    @classmethod
    def reject_blank(cls, value):
        if not value.strip():
            raise ValueError("Enter a question")
        return value


def create_app(*, connector_factory=None, store=None, mode=None):
    connections = Connections(connector_factory=connector_factory, store=store, mode=mode)
    connection_lock = Lock()
    cache = OrderedDict()
    lock = Lock()
    app = FastAPI(title="Nimbus Knowledge API", version="1.0.0",
                  description="Sync a document folder and ask questions with source evidence.")

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=['localhost', '127.0.0.1', '[::1]', 'testserver'])
    app.mount('/assets', StaticFiles(directory=ROOT / 'web', check_dir=False), name='assets')

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        # Credential bodies must never appear in validation responses.
        details = [{key: error[key] for key in ('loc', 'msg', 'type')} for error in exc.errors()]
        return JSONResponse(status_code=422, content={'detail': details})

    @app.get('/', include_in_schema=False)
    def home():
        return FileResponse(ROOT / 'web/index.html')

    @app.get('/connection')
    def connection_status():
        return connections.current.public()

    @app.post('/connection')
    def configure_connection(body: ConnectionRequest, request: Request):
        origin = request.headers.get('origin')
        if origin and origin != str(request.base_url).rstrip('/'):
            raise HTTPException(403, 'Open this form from the local Nimbus app.')
        if not connection_lock.acquire(blocking=False):
            raise HTTPException(409, 'A connection test is already running.')
        try:
            result = connections.connect(body)
            with lock:
                cache.clear()
            return result
        except ValueError as exc:
            raise HTTPException(422, 'Check the folder ID and service-account JSON key.') from exc
        except Exception as exc:
            raise HTTPException(502, 'Could not access this Drive folder. Enable the Drive API, share the folder with the service-account email as Viewer, and check the JSON key and folder URL.') from exc
        finally:
            connection_lock.release()

    @app.get("/health")
    def health():
        context = connections.current
        return {"status": "ok", "source": context.mode, **context.store.stats()}

    @app.post("/sync-drive")
    def sync_drive():
        context = connections.current
        try:
            return {"source": context.mode, **context.store.sync(context.factory())}
        except Busy as exc:
            raise HTTPException(409, "A sync is already running. Retry when it finishes.") from exc
        except embedding.ModelError as exc:
            raise HTTPException(503, str(exc)) from exc
        except Exception as exc:
            logger.exception("Document synchronization failed")
            raise HTTPException(502, "Sync failed. Check the source, credentials and parser tools in the server log.") from exc

    @app.post("/ask")
    def ask(body: Question):
        context = connections.current
        try:
            generation, rows = context.store.snapshot(body.filters)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        if generation == 0:
            raise HTTPException(409, "Run POST /sync-drive before asking a question.")
        cache_key = (context.cache_key, generation, body.model_dump_json(), embedding.CHAT_MODEL)
        with lock:
            if cache_key in cache:
                cache.move_to_end(cache_key)
                return {**cache[cache_key], "cached": True}
        try:
            question = rag.resolve_question(body.query, body.previous_query)
            answer = (rag.document_link_answer(question, rows) or rag.named_policy_answer(question, rows) or
                      rag.refund_window_answer(question, rows) or
                      rag.policy_rule_answer(question, rows) or
                      rag.leave_entitlement_answer(question, rows) or rag.table_answer(question, rows))
            if answer is None:
                hits = rag.retrieve(question, rows, embedding.embed([question], query=True),
                                    body.top_k) if rows else []
                answer = rag.answer(question, hits)
            drive_ids = {r["doc_id"] for r in rows if r.get("source") == "gdrive"}
            for citation in answer.get("citations", []):
                if citation["doc_id"] in drive_ids and re.fullmatch(r"[A-Za-z0-9_-]+", citation["doc_id"]):
                    citation["url"] = f'https://drive.google.com/file/d/{citation["doc_id"]}/view'
            response = {**answer, "generation": generation,
                        "resolved_query": question}
        except embedding.ModelError as exc:
            raise HTTPException(503, str(exc)) from exc
        with lock:
            cache[cache_key] = response
            if len(cache) > 256:
                cache.popitem(last=False)
        return {**response, "cached": False}

    return app


app = create_app()
