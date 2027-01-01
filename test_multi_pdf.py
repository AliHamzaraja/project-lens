import tempfile
import unittest
from unittest.mock import patch

import app
from document_store import Library
from test_pdf import client, fixture, upload


class MultiPdfTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(app, "LIBRARY", Library(folder)))
        self.enterContext(patch.object(app, "DENSE", None))
        self.enterContext(patch.object(app.pdf_search, "_cache", {}))
        self.a, self.b, self.c = [
            upload(fixture(text)).json()["document_id"] for text in (
                "Apple orchards produce fruit.", "Pear orchards produce fruit.",
                "Boats cross rivers.")]
        self.query = dict(question="Compare orchards", document_ids=[self.a, self.b])
        self.group = f"/documents/{self.b}~{self.a}/comparisons"
        self.single = f"/documents/{self.a}/comparisons"

    def test_selected_sources_only(self):
        hits = client.post("/ask", json=self.query).json()["sources"]
        self.assertEqual({h["document_id"] for h in hits}, {self.a, self.b})
        self.assertEqual(len({h["filename"] for h in hits}), 2)
        self.assertTrue(all(h["filename"] in h["title"] and h["page"] == 1 for h in hits))
        query = dict(self.query, question="Where do boats cross rivers?")
        self.assertFalse(client.post("/ask", json=query).json()["sources"])

    def test_partial_matches(self):
        query = dict(self.query, document_ids=[self.a, self.c])
        data = client.post("/ask", json=query).json()
        self.assertIn("No matching passages in", data["answer"])
        self.assertEqual([h["document_id"] for h in data["sources"]], [self.a])

    def test_partial_chat_stores_coverage_separately(self):
        query = dict(self.query, original=self.query["question"], document_ids=[self.a, self.c])
        data = client.post("/chat", json=query).json()["turn"]["data"]
        self.assertNotIn("No matching passages in", data["answer"])
        self.assertEqual(len(data["missing"]), 1)
        self.assertIn("demo.pdf", data["missing"][0])
        self.assertEqual(data["sources"][0]["document_id"], self.a)

    def test_group_citation_coverage(self):
        with patch.object(app.pdf_math, "calculate", side_effect=AssertionError), patch.object(app, "ollama") as llm:
            for answer, mode in [("Fruit [1]", "abstained"), ("Fruit [1, 2]", "generated"),
                                 ("Fruit [99]", "abstained")]:
                llm.return_value = {"message": {"content": answer}}
                data = client.post("/ask", json=dict(self.query, generate=True)).json()
                self.assertEqual(data["mode"], mode)
                self.assertIn("demo.pdf", llm.call_args.kwargs["messages"][1]["content"])

    def test_history_isolation(self):
        with patch.object(app, "ollama", return_value={"message": {"content": "Fruit [1] [2]"}}):
            data = client.post("/compare", json=self.query).json()
        self.assertEqual(len(data["results"]), 2)
        self.assertIsNone(data["calculation"])
        url = self.group + "/" + str(data["history_id"])
        rating = dict(model=data["results"][0]["model"], rating="Correct")
        self.assertEqual(client.patch(url, json=rating).status_code, 200)
        self.assertEqual(client.get(self.group).json()[0]["results"][0]["rating"], "Correct")
        self.assertEqual(client.get(self.single).json(), [])
        self.assertEqual(client.get(f"/documents/{self.a}~{self.c}/comparisons").json(), [])
        client.post("/compare", json=dict(question="Submarines?", document_id=self.a))
        client.delete(self.group)
        self.assertEqual(client.get(self.group).json(), [])
        self.assertEqual(len(client.get(self.single).json()), 1)

    def test_delete_member(self):
        client.post("/compare", json=dict(self.query, question="Submarines?"))
        client.delete("/documents/" + self.b)
        self.assertEqual(client.post("/ask", json=self.query).status_code, 404)
        with app.LIBRARY.database() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM group_comparisons").fetchone()[0], 0)

    def test_invalid_selection(self):
        for fields in [dict(document_id=self.a), dict(document_ids=[]), dict(document_ids=["~"])]:
            self.assertEqual(client.post("/ask", json=dict(self.query, **fields)).status_code, 422)
