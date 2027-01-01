import unittest
from types import SimpleNamespace
from unittest.mock import patch
import httpx
from fastapi.testclient import TestClient
import app
from document_summary import summarize


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.doc = SimpleNamespace(name="Test.png", is_image=True, skipped=[],
                                   page_lines={1: ["Invoice 4821. Total due is $1,275.00."]}, ocr_pages=[1])

    def test_citations_owned_by_server(self):
        self.doc.page_lines[2] = ["Due March 15."]
        result = summarize(self.doc, lambda _: '{"ids":[2,2,0,-1,3,true,"4",99],"text":"invented"}')
        self.assertEqual(result["items"], [
            dict(label="Total due", text="$1,275.00", page=1, ocr=True),
            dict(text="Due March 15.", page=2, ocr=False)])

    def test_bad_model_output(self):
        for value in ('bad', '{}', 'null', '{"ids":[]}', '{"ids":["fake"]}'):
            result = summarize(self.doc, lambda _: value)
            self.assertEqual(result["mode"], "fallback")
            self.assertEqual(len(result["items"]), 2)

    def test_budget(self):
        self.doc.page_lines = {n: [str(n) + " word"*90] for n in range(1, 101)}
        def select(prompt):
            self.assertLess(len(prompt), 7000)
            self.assertIn("100 word", prompt)
            return '{"ids":[1,2,3,4,5,6,7]}'
        result = summarize(self.doc, select)
        self.assertTrue(result["partial"])
        self.assertEqual(len(result["items"]), 6)

    def test_skipped(self):
        self.doc.skipped = [2]
        self.assertTrue(summarize(self.doc)["partial"])

    def test_api(self):
        client = TestClient(app.app)
        payload = dict(document_id="lib_first")
        with patch.object(app, "active_pdf", return_value=self.doc) as opened, patch.object(app, "ollama") as api:
            self.assertEqual(client.post("/summary", json=payload).json()["mode"], "local")
            api.assert_not_called()
            opened.assert_called_once_with("lib_first")
            payload["chat_model"] = "qwen2.5:7b"
            api.return_value = {"response": '{"ids":[2]}'}
            data = client.post("/summary", json=payload).json()
            self.assertTrue(data["image"])
            self.assertEqual(data["mode"], "model")
            api.side_effect = httpx.ConnectError("Offline")
            self.assertEqual(client.post("/summary", json=payload).json()["mode"], "fallback")
            payload["chat_model"] = "unknown"
            self.assertEqual(client.post("/summary", json=payload).status_code, 422)

    def test_ignore_page_footer(self):
        self.doc.page_lines[1].append("Acme / Pagel")
        result = summarize(self.doc)
        self.assertEqual(len(result["items"]), 2)
        self.assertFalse(result["partial"])

    def test_fields_keep_source_and_number(self):
        self.doc.page_lines = {1: ["TEST / FICTIONAL OCR SAMPLE", "Payment details",
                                   "Invoice 0079", "The total amount due is $42.08.",
                                   "Payment is due on June 4, 2028."]}
        data = summarize(self.doc)
        self.assertTrue(data["sample"])
        self.assertEqual([(i["label"], i["text"]) for i in data["items"]],
                         [("Invoice number", "0079"), ("Total due", "$42.08"),
                          ("Payment deadline", "June 4, 2028")])
        self.assertTrue(all(i["page"] == 1 and i["ocr"] for i in data["items"]))

    def test_caveats_preserved(self):
        for sentence in ("The total due is $12.00 if approved.", "Payment is not due on April 1, 2027."):
            self.doc.page_lines = {1: [sentence]}
            self.assertEqual(summarize(self.doc)["items"][0]["text"], sentence)
