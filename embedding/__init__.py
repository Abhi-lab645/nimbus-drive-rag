"""Ollama transport and asymmetric Nomic embeddings."""

import os

import httpx
import numpy as np

HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
if "://" not in HOST:
    HOST = "http://" + HOST
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen2.5:7b-instruct")


class ModelError(RuntimeError):
    """The configured Ollama server failed or returned unusable data."""


def fingerprint() -> str:
    return f"{EMBED_MODEL}:nomic-prefix-v1"


def request(endpoint: str, body: dict) -> dict:
    try:
        response = httpx.post(f"{HOST}/api/{endpoint}", json=body,
                              timeout=180, trust_env=False)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict) or "error" in data:
            raise ValueError
        return data
    except (httpx.HTTPError, ValueError) as exc:
        raise ModelError(f"Ollama {endpoint} failed. Check the host and installed model.") from exc


def embed(texts: list[str], *, query: bool = False) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    prefix = "search_query: " if query else "search_document: "
    batches = []
    try:
        for start in range(0, len(texts), 32):
            items = [prefix + text for text in texts[start:start + 32]]
            data = request("embed", {"model": EMBED_MODEL, "input": items, "truncate": False})
            batch = np.asarray(data["embeddings"], dtype=np.float32)
            if batch.ndim != 2 or len(batch) != len(items):
                raise ValueError
            batches.append(batch)
        vectors = np.concatenate(batches)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms == 0).any():
            raise ValueError
        return vectors / norms
    except (KeyError, TypeError, ValueError) as exc:
        raise ModelError("Invalid embedding response from Ollama.") from exc
