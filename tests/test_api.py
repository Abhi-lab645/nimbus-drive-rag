import shutil
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

import embedding
from api.main import create_app
from api.store import Store
from connectors import LocalConnector
from search import rag

FIXTURES = Path(__file__).resolve().parents[1] / "nimbus_sample_data"


def test_incremental_snapshot_and_question_cache(tmp_path, monkeypatch):
    root = tmp_path / "fixture"
    shutil.copytree(FIXTURES / "drive_upload", root)
    store = Store(tmp_path / "index.db")
    client = TestClient(create_app(connector_factory=lambda: LocalConnector(root), store=store))
    monkeypatch.setattr(embedding, "embed", lambda texts, **kw: np.ones((len(texts), 3), dtype="float32"))
    monkeypatch.setattr(rag, "answer", lambda q, hits: {
        "answer": hits[0]["text"] if hits else "unknown",
        "sources": [hits[0]["file_name"]] if hits else [],
    })

    def ask(file_name, **extra_filters):
        return client.post("/ask", json={"query": "refund window", "filters": {
            "file_name": file_name, **extra_filters}})

    assert ask("Refund_Policy.pdf").status_code == 409
    sync = client.post("/sync-drive").json()
    assert sync["documents"] == 11
    assert sorted(entry["reason"] for entry in sync["skipped"]) == ["corrupt", "empty", "encrypted", "unsupported"]
    assert client.post("/sync-drive").json()["generation"] == sync["generation"]
    assert "14 days" in ask("Refund_Policy.pdf").json()["answer"]
    assert ask("Refund_Policy.pdf").json()["cached"]
    assert ask("Refund_Policy_2024.pdf").json()["sources"] == []
    assert "30 days" in ask("Refund_Policy_2024.pdf", include_archive=True).json()["answer"]
    assert ask("Leadership_Compensation.txt", include_archive=True).json()["sources"] == []

    shutil.copyfile(FIXTURES / "sync_changes/Refund_Policy.pdf", root / "Policies/Refund_Policy.pdf")
    (root / "SOPs/IT_Security_SOP.txt").rename(root / "SOPs/SOP-SEC-014.txt")
    (root / "HR/Leave_Policy.docx").unlink()
    changed = client.post("/sync-drive").json()
    assert changed["generation"] == sync["generation"] + 1
    assert (changed["indexed"], changed["metadata_updated"], changed["deleted"]) == (1, 1, 1)
    updated = ask("Refund_Policy.pdf").json()
    assert not updated["cached"] and "10 days" in updated["answer"]
    assert ask("IT_Security_SOP.txt").json()["sources"] == []
    assert ask("SOP-SEC-014.txt").json()["sources"] == ["SOP-SEC-014.txt"]
    assert ask("Leave_Policy.docx").json()["sources"] == []
    assert client.post("/ask", json={"query": "  "}).status_code == 422
    assert client.post("/ask", json={"query": "policy", "top_k": 100}).status_code == 422

    # An upstream failure leaves the previous index usable after a process restart.
    (root / "SOPs/SOP-SEC-014.txt").write_text("Changed again")
    def offline(*args, **kwargs):
        raise embedding.ModelError("offline")

    monkeypatch.setattr(embedding, "embed", offline)
    assert client.post("/sync-drive").status_code == 503
    assert Store(store.path).stats()["generation"] == changed["generation"]
