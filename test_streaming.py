import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import app
from document_store import Library
from test_pdf import client


def stream(*parts, done=True):
    connection = MagicMock()
    connection.__enter__.return_value.iter_lines.return_value = [
        json.dumps(dict(message=dict(content=text), done=done and i == len(parts)-1))
        for i, text in enumerate(parts)]
    return connection


class StreamingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(app, "DENSE", None))
        self.enterContext(patch.object(app, "LIBRARY", Library(self.enterContext(TemporaryDirectory()))))
        self.enterContext(patch.object(app.pdf_search, "_cache", {}))
        self.key = client.post("/documents", files={"file": ("info.txt", b"Ava directed the store.")}).json()["document_id"]
        self.query = dict(question="Who directed the store?", document_id=self.key, generate=True)

    def events(self, saved=False):
        path = "/chat/stream" if saved else "/ask/stream"
        query = dict(self.query, original=self.query["question"]) if saved else self.query
        response = client.post(path, json=query)
        self.assertEqual(response.headers["cache-control"], "no-store")
        return [json.loads(line) for line in response.iter_lines()]

    @patch.object(app.httpx, "stream")
    def test_chat_retry_saves_one_final(self, post):
        other = client.post("/documents", files={"file": ("extra.txt", b"The orchard grows apples.")}).json()["document_id"]
        self.query.pop("document_id")
        self.query["document_ids"] = [self.key, other]
        post.side_effect = [stream("Wrong [91]"), stream("Ava directed", " the store. [1]")]
        events = self.events(True)
        self.assertEqual([e["attempt"] for e in events if e["type"] == "start"], [1, 2])
        final = events[-1]
        self.assertEqual(final["type"], "final")
        self.assertNotIn("Ava", json.dumps(final["trace"]))
        self.assertEqual(final["trace"]["count"], 1)
        self.assertIn("Ava", final["result"]["turn"]["data"]["answer"])
        with app.LIBRARY.database() as db:
            rows = list(db.execute("SELECT payload FROM chat_turns"))
            self.assertEqual(len(rows), 1)
            self.assertNotIn("Wrong", rows[0][0])

    @patch.object(app.httpx, "stream")
    def test_incomplete_answer(self, post):
        post.return_value = stream("Partial [1]", done=False)
        events = self.events()
        self.assertEqual(events[-1]["result"]["mode"], "offline")
        self.assertNotIn("Partial", str(events[-1]))

    @patch.object(app.httpx, "stream")
    def test_abstain(self, post):
        post.return_value = stream("UNKNOWN")
        self.assertEqual(self.events()[-1]["result"]["mode"], "abstained")

    def test_search_and_errors(self):
        self.query["generate"] = False
        self.assertEqual(self.events()[-1]["result"], client.post("/ask", json=self.query).json())
        self.query["document_id"] = "missing"
        self.assertEqual(self.events()[-1]["type"], "error")
        self.assertEqual(client.post("/ask/stream", json={}).status_code, 422)
