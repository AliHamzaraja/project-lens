import threading
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
import app
from test_pdf import fixture, upload

client = TestClient(app.app)


class ComparisonTests(unittest.TestCase):
    def test_parallel_same_evidence(self):
        gate = threading.Barrier(2, timeout=4)
        prompts = {}

        def reply(endpoint, **kw):
            prompts[kw["model"]] = kw["messages"]
            gate.wait()
            return {"message": {"content": "Fewer JSON errors [1]."}}

        with patch.object(app, "search", wraps=app.search) as search, patch.object(app, "ollama", reply):
            data = client.post("/compare", json={"question":"Why did JSON parsing failures decrease?"}).json()
        search.assert_called_once()
        self.assertEqual(prompts[app.MODELS[0]], prompts[app.MODELS[1]])
        self.assertEqual([r["model"] for r in data["results"]], list(app.MODELS))
        self.assertIn("score", data["sources"][0])
        for row in data["results"]:
            self.assertGreaterEqual(row["seconds"], 0)
            self.assertEqual(row["citation"], "Valid source IDs")
            self.assertFalse(row["retry"])

    @patch("app.ollama")
    def test_no_evidence(self, mock):
        result = client.post("/compare", json={"question":"What is the capital of France?"}).json()
        self.assertEqual(result["results"], [])
        mock.assert_not_called()
        self.assertEqual(client.post("/compare", json={"question":" "}).status_code, 422)
        self.assertEqual(client.post("/compare", json={"question":"fruit","document_id":"expired"}).status_code,404)

    def test_model_failure_and_retry(self):
        def reply(endpoint, **kw):
            if kw["model"] == app.MODELS[0]:
                raise httpx.ConnectError("offline")
            return {"message":{"content": '{"source":"1"}' if "format" in kw else "Invalid [45]"}}

        with patch.object(app, "ollama", reply):
            a,b = client.post("/compare", json={"question":"JSON parsing"}).json()["results"]
        self.assertEqual(a["mode"], "offline")
        self.assertEqual(b["mode"], "extractive")
        self.assertTrue(b["retry"])

    def test_no_heading_shortcut(self):
        doc = upload(fixture("What changed in December\nOrchards started selling fresh apples this winter.")).json()
        q = dict(question="What changed in December?",document_id=doc["document_id"])
        with patch.object(app, "ollama", return_value={"message":{"content":"UNKNOWN"}}) as mock:
            result = client.post("/compare", json=q).json()
        self.assertEqual(mock.call_count,2)
        self.assertEqual(result["sources"][0]["page"],1)
        self.assertTrue(all(r["mode"]=="abstained" for r in result["results"]))

    def test_invalid_citation(self):
        with patch.object(app, "ollama", return_value={"message":{"content":"Missing [99]"}}):
            data = client.post("/compare", json={"question":"JSON parsing"}).json()
        self.assertEqual([r["citation"] for r in data["results"]],["Invalid","Invalid"])
