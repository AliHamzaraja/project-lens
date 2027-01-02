import json
import os
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import app
import lens_auth
import lens_trace
import pdf_search


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, LENS_AUTH_DIR=folder, CHROMA_DIR="", LENS_QUERY_CACHE="1"))
        self.enterContext(patch.object(app, "DENSE", None))
        self.enterContext(patch.object(pdf_search, "_cache", {}))
        self.addCleanup(lens_auth.accounts.cache_clear)
        self.a, self.b = (TestClient(app.app, base_url="http://127.0.0.1:8011") for _ in range(2))

    def login(self, client, user="alice", action="register", password="long test password"):
        response = client.post("/auth/" + action, headers={"X-Lens-Auth": "1"},
                               json=dict(username=user, password=password))
        if response.status_code == 200:
            html = client.get("/").text
            client.headers["X-Lens-Session"] = re.search('data-session="([^"]+)"', html)[1]
        return response

    def upload(self, client):
        return client.post("/documents", files={"file": ("private.md", b"# Staffing\nAva directed the store.")}).json()["document_id"]

    def test_gate_and_login(self):
        self.assertIn("Welcome back", self.a.get("/").text)
        for path in ("/documents", "/collections", "/openapi.json", "/retrieval-options"):
            self.assertEqual(self.a.get(path).status_code, 401)
        self.assertEqual(self.a.post("/auth/register", json={}).status_code, 403)
        self.assertEqual(self.login(self.a, password="short").status_code, 422)
        response = self.login(self.a)
        self.assertIn("HttpOnly", response.headers["set-cookie"])
        self.assertIn("SameSite=strict", response.headers["set-cookie"])
        self.assertEqual(self.login(self.b, "ALICE").status_code, 409)
        self.assertEqual(self.login(self.b, action="login", password="invalid secret").status_code, 401)
        self.assertEqual(self.login(self.b, action="login").status_code, 200)
        self.assertEqual(self.a.get("/documents", headers={"Origin": "http://localhost:1234"}).status_code, 403)
        self.assertEqual(self.a.get("/documents", headers={"Host": "example.org"}).status_code, 403)

    def test_logout_and_expiry(self):
        self.login(self.a)
        old = self.a.cookies.get(lens_auth.COOKIE)
        stale = self.a.headers["X-Lens-Session"]
        self.assertTrue(self.a.post("/auth/logout").is_success)
        self.b.cookies.set(lens_auth.COOKIE, old)
        self.b.headers["X-Lens-Session"] = stale
        self.assertEqual(self.b.get("/documents").status_code, 401)
        self.login(self.a, action="login")
        self.assertEqual(self.a.get("/documents", headers={"X-Lens-Session": stale}).status_code, 403)
        with patch.object(lens_auth, "time", return_value=lens_auth.time() + lens_auth.TTL + 5):
            self.assertEqual(self.a.get("/documents").status_code, 401)

    def test_isolation_including_warm_cache_and_streaming(self):
        self.login(self.a)
        self.login(self.b, "bravo")
        key = self.upload(self.a)
        group = dict(name="Team", document_ids=[key])
        self.assertTrue(self.a.post("/collections", json=group).is_success)
        query = dict(document_id=key, question="Who directed the store?", original="Who directed the store?")
        events = [json.loads(line) for line in self.a.post("/chat/stream", json=query).iter_lines()]
        self.assertEqual(events[-1]["type"], "final")
        self.assertEqual(self.b.get("/documents").json()["documents"], [])
        self.assertEqual(self.b.get("/collections").json(), [])
        self.assertEqual(self.b.post("/collections", json=group).status_code, 404)
        for suffix in ("file", "sections/1", "comparisons", "chats"):
            self.assertEqual(self.b.get(f"/documents/{key}/{suffix}").status_code, 404)
        for route in ("/ask", "/chat", "/summary"):
            self.assertEqual(self.b.post(route, json=query).status_code, 404)
        self.assertEqual(self.b.post("/chat/stream", json=query).json()["type"], "error")
        self.assertEqual(self.b.delete("/documents/" + key).status_code, 404)
        other = self.upload(self.b)
        self.assertNotEqual(key, other)
        self.assertEqual(self.a.post("/ask", json=dict(query, document_id=other)).status_code, 404)
        self.a.post("/auth/logout")
        self.login(self.a, action="login")
        self.assertEqual(self.a.get("/collections").json()[0]["document_ids"], [key])
        self.assertIn("Ava", self.a.get(f"/documents/{key}/chats").text)

    def test_scoped_query_cache(self):
        def embed(text):
            return [[1, 2]]
        token = lens_trace.current.set({})
        self.addCleanup(lens_trace.current.reset, token)
        for scope, expected in [("alice", "miss"), ("bravo", "miss"), ("alice", "hit")]:
            marker = lens_trace.workspace.set(scope)
            try:
                lens_trace.query_vector(embed, "model", "Question")
                self.assertEqual(lens_trace.current.get()["cache"], expected)
            finally:
                lens_trace.workspace.reset(marker)

    def test_embedding_storage_is_separate_and_survives_restart(self):
        import numpy as np
        with patch.dict(os.environ, CHROMA_DIR="enabled"), patch.object(app, "DENSE", "example"), \
                patch.object(app, "embed", side_effect=lambda texts: np.ones((len(texts), 3))) as embed:
            self.login(self.a)
            self.login(self.b, "bravo")
            first = self.upload(self.a)
            second = self.upload(self.b)
            self.assertEqual(embed.call_count, 2)
            self.assertTrue(self.a.delete("/documents/" + first).is_success)
            lens_auth.accounts.cache_clear()
            pdf_search._cache.clear()
            self.assertEqual(self.upload(self.b), second)
            self.assertEqual(embed.call_count, 2)

    def test_existing_library_is_not_inherited(self):
        with TemporaryDirectory() as old, patch.object(app, "LIBRARY", app.document_store.Library(old)):
            entry = app.LIBRARY.add(b"Pre-existing file.", "old.txt", pdf_search.Document)
            self.login(self.a)
            self.assertEqual(self.a.get("/documents").json()["documents"], [])
            self.assertEqual(self.a.get("/documents/" + entry["document_id"] + "/file").status_code, 404)
            self.assertEqual(app.LIBRARY.original(entry["document_id"]), b"Pre-existing file.")
