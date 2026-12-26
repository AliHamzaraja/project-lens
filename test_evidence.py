import unittest
from unittest.mock import patch

import app
from pdf_search import evidence_span, Document
from test_pdf import fixture, client, upload


class EvidenceTests(unittest.TestCase):
    def test_segment_share_and_sales(self):
        row = "Cloud Services $9.8B / 38.7%"
        share = evidence_span("What is the cloud services share?", row)
        self.assertTrue(app.matches_focus("38.7% [1]", share))
        self.assertTrue(app.matches_focus("38.7 percent", evidence_span("Cloud Services revenue share", row)))
        self.assertFalse(app.matches_focus("Not stated [1]", share))
        self.assertFalse(app.matches_focus("$9.8 billion", share))
        self.assertTrue(app.matches_focus("$9.8 billion", evidence_span("cloud services revenue", row)))

    def test_multiple(self):
        table = "Annual revenue needed 120x $1.4B 20x $8.0B 10x $16.0B"
        focus = evidence_span("How much revenue at a 20x multiple?", table)
        self.assertEqual(focus["quote"], "20x $8.0B")
        self.assertTrue(app.matches_focus("$8 billion [1]", focus))
        self.assertFalse(app.matches_focus("120x $1.4B", focus))

    def test_issuer(self):
        text = "Combined $80B. Acme received about $72 billion gross. It estimated $71 billion net."
        focus = evidence_span("How much did Acme raise?", text)
        self.assertFalse(app.matches_focus("$80B [1]", focus))
        self.assertTrue(app.matches_focus("$72 billion gross [1]", focus))
        self.assertIsNone(evidence_span("How much did Beta raise?", text))

    def test_schedule(self):
        text = "Earliest release date June 5, 2027 90 million Scheduled"
        focus = evidence_span("When can shareholders sell shares?", text)
        self.assertTrue(app.matches_focus("June 5, 2027", focus))
        self.assertFalse(app.matches_focus("March 3, 2027", focus))

    def test_risk_paraphrase(self):
        doc = Document(fixture("Contracts for unused capacity may create pressure."), "doc.pdf")
        self.assertEqual(doc.search("What are the things to worry about in this report?")[0]["method"], "expanded")
        self.assertEqual(doc.search("Should I worry about tornadoes?"), [])

    def test_ask_and_compare(self):
        key = upload(fixture("Widgets $6B / 24%")).json()["document_id"]
        self.addCleanup(client.delete, "/documents/" + key)
        q = dict(question="What is the widgets share?", document_id=key)
        with patch.object(app, "ollama", return_value={"message":{"content":"24% [1]"}}) as mock:
            answer = client.post("/ask", json=dict(**q, generate=True)).json()
            self.assertEqual(answer["reason"], "table_excerpt")
            self.assertIn("24%", answer["answer"])
            mock.assert_not_called()
            result = client.post("/compare", json=q).json()
            self.assertEqual(mock.call_count, 2)
            self.assertEqual([r["mode"] for r in result["results"]], ["generated"]*2)

    def test_wrong_row_rejected(self):
        text = "Annual revenue needed 10x $10B 20x $5B"
        question = "Revenue for a 20x multiple?"
        hits = Document(fixture(text), "demo.pdf").search(question)
        with patch.object(app, "ollama", side_effect=[
            {"message":{"content":"$10B [1]"}},
            {"message":{"content":'{"source":"1","quote":"10x $10B"}'}}]):
            self.assertEqual(app.generate(question, hits)["mode"], "source_only")
