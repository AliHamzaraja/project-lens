import unittest
from unittest.mock import patch

import app
from pdf_search import Document
from test_pdf import client, fixture


class DocumentIndependenceTests(unittest.TestCase):
    def test_same_text_different_names(self):
        raw = fixture("Orchid operates a warehouse.", "Risks include flooding and power failures.")
        def ranked(name):
            doc = Document(raw, name)
            return [(h["text"], h["method"], h["score"])
                    for h in doc.search("What are the major risks facing Orchid?")]
        self.assertTrue(ranked("Orchid.pdf"))
        self.assertEqual(ranked("Orchid.pdf"), ranked("random.pdf"))

    def test_filename_is_not_evidence(self):
        doc = Document(fixture("River flooding risks."), "Orchid.pdf")
        self.assertEqual(doc.search("What are the major risks facing Orchid?"), [])

    def test_demo_topics_from_data(self):
        with patch.object(app, "NOTES", [["example", "Wind power", "Example text"]]):
            self.assertEqual(client.get("/demo/topics").json(), {"topics":["Wind power"], "count":1})

    def test_new_model_names(self):
        with patch.object(app, "MATRICES", {"Oak":[[10,1],[1,10]], "Birch":[[9,2],[3,8]]}):
            self.assertIn("3 fewer", app.error_comparison("How many fewer errors for Oak vs Birch?")["answer"])

    def test_unsupported_number(self):
        hits = ["The project used 1,250 units and cost $32.50."]
        self.assertTrue(app.supported_details("1. Cost $32.5 [1]\n2. Used 1250 units [1]", hits))
        self.assertFalse(app.supported_details("Used 1251 units [1]", hits))

    def test_merged_quote(self):
        hits = ["The team arrived.", "Work began."]
        self.assertFalse(app.supported_details('“The team arrived. Work began.” [1][2]', hits))
        self.assertTrue(app.supported_details('“The team arrived.” [1]', hits))
