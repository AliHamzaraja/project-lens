"""Exercise the release without a model download or access to the user's library."""
import json
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
import app
from document_store import Library


def check():
    with TemporaryDirectory() as folder, patch.object(app, "LIBRARY", Library(folder)), \
            patch.object(app, "DENSE", None), TestClient(app.app) as client:
        keys = []
        for name, content in [("notes.txt", b"The inspector found a leaking valve."),
                              ("schedule.md", b"# Training\nTraining is in April.\n## Opening\nThe garden opens in May.")]:
            response = client.post("/documents", files={"file": (name, content)})
            response.raise_for_status()
            keys.append(response.json()["document_id"])
        group = client.post("/collections", json=dict(name="Garden", document_ids=keys)).json()
        assert Library(folder).collections()[0]["document_ids"] == sorted(keys)
        section = client.get(f"/documents/{keys[1]}/sections/2").json()
        assert "opens in May" in section["text"]
        question = "What did the inspector find?"
        request = dict(original=question, question=question, document_ids=keys, generate=True)
        with patch.object(app.httpx, "stream") as stream:
            stream.return_value.__enter__.return_value.iter_lines.return_value = [
                json.dumps(dict(message=dict(content="The inspector found "), done=False)),
                json.dumps(dict(message=dict(content="a leaking valve. [1]"), done=True))]
            response = client.post("/chat/stream", json=request)
        response.raise_for_status()
        events = [json.loads(line) for line in response.iter_lines()]
        assert [e["type"] for e in events] == ["start", "delta", "delta", "checking", "final"]
        data = events[-1]["result"]["turn"]["data"]
        assert data["mode"] == "generated" and data["sources"][0]["document_id"] == keys[0]
        assert data["sources"][0]["section"] == 1
        client.delete(f"/collections/{group['id']}").raise_for_status()
        assert len(client.get("/documents").json()["documents"]) == 2
        print("PASS text and Markdown, section citations, collections and simulated streaming")


if __name__ == "__main__":
    check()
