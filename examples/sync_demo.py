"""Replay the three sample changes against a disposable copy with the real models."""
import os
from pathlib import Path
import shutil
import tempfile

from fastapi.testclient import TestClient

from api.main import create_app

DATA = Path(__file__).resolve().parents[1] / "nimbus_sample_data"


def main():
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory) / "drive_upload"
        shutil.copytree(DATA / "drive_upload", folder)
        os.environ.update(LOCAL_SOURCE_DIR=str(folder), STATE_DIR=str(Path(directory) / "index"))
        with TestClient(create_app(mode="local")) as client:
            def sync():
                reply = client.post("/sync-drive")
                reply.raise_for_status()
                print("Sync", reply.json(), flush=True)
                return reply.json()

            def ask(query):
                reply = client.post("/ask", json={"query": query})
                reply.raise_for_status()
                result = reply.json()
                print(query, result["answer"], result["sources"], flush=True)
                return result

            sync()
            refund = "What is our refund policy?"
            assert "14 days" in ask(refund)["answer"]
            shutil.copyfile(DATA / "sync_changes/Refund_Policy.pdf", folder / "Policies/Refund_Policy.pdf")
            (folder / "SOPs/IT_Security_SOP.txt").rename(folder / "SOPs/SOP-SEC-014.txt")
            (folder / "HR/Leave_Policy.docx").unlink()
            stats = sync()
            assert (stats["indexed"], stats["metadata_updated"], stats["deleted"]) == (1, 1, 1)
            assert "10 days" in ask(refund)["answer"]
            assert "SOP-SEC-014.txt" in ask("What does SOP-SEC-014 cover?")["sources"]
            assert not ask("How many earned leaves does an intern get?")["sources"]
            assert sync()["unchanged"] == 14


if __name__ == "__main__":
    main()
