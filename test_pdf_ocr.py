import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import app
from document_store import Library
import pdf_ocr
import pdf_search
from test_pdf import client, fixture, upload


class OcrTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, LENS_OCR="1"))
        self.enterContext(patch.object(app, "DENSE", None))
        self.enterContext(patch.object(app, "LIBRARY", None))
        self.enterContext(patch.object(pdf_search, "_cache", {}))

    def test_native_text_bypasses_missing_tools(self):
        with patch("pdf_ocr.shutil.which", return_value=None):
            self.assertEqual(upload(fixture("Studio manager")).json()["ocr_pages"], [])
            self.assertEqual(upload(fixture("")).status_code, 503)

    def test_off_preserves_original_behavior(self):
        with patch.dict(os.environ, LENS_OCR="0"), patch("pdf_ocr.recognize") as read:
            self.assertEqual(upload(fixture("")).status_code, 422)
            self.assertEqual(upload(fixture("Revenue", "")).json()["skipped"], [2])
            read.assert_not_called()

    def test_mixed_pages(self):
        with patch("pdf_ocr.recognize", side_effect=["Mia Chen coordinates shipments.", ""]):
            doc = upload(fixture("Orders", "", "")).json()
        self.assertEqual(doc["ocr_pages"], [2])
        self.assertEqual(doc["skipped"], [3])
        for question, page in [("shipments", 2), ("orders", 1)]:
            result = client.post("/ask", json=dict(document_id=doc["document_id"], question=question))
            hit = result.json()["sources"][0]
            self.assertEqual((hit["page"], hit.get("ocr", False)), (page, page == 2))

    def test_library_duplicate_and_reopen(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        app.LIBRARY = Library(Path(folder))
        raw = fixture("Orders", "")
        with patch.dict(os.environ, LENS_OCR="0"):
            first = upload(raw).json()
        with patch("pdf_ocr.recognize", return_value="Shipping schedule"):
            updated = upload(raw).json()
            self.assertEqual(updated["document_id"], first["document_id"])
            self.assertTrue(updated["duplicate"])
            pdf_search._cache.clear()
            self.assertEqual(app.active_pdf(first["document_id"]).ocr_pages, [2])
            item = app.LIBRARY.listing()[0]
            self.assertEqual((item["ocr_pages"], item["skipped"], item["chunks"]), ([2], [], 2))
            self.assertEqual(app.LIBRARY.original(first["document_id"]), raw)

    def test_limit_counts_unreadable_pages(self):
        with patch("pdf_ocr.recognize", return_value="") as read:
            self.assertEqual(upload(fixture(*([""] * 21))).status_code, 413)
            self.assertEqual(read.call_count, 20)

    def test_timeout(self):
        with patch("pdf_ocr.status", return_value="ready"), \
                patch("pdf_ocr.subprocess.run", side_effect=subprocess.TimeoutExpired("test", 20)):
            self.assertEqual(upload(fixture("")).status_code, 504)

    def test_renderer_receives_one_based_page_and_no_shell(self):
        with patch("pdf_ocr.status", return_value="ready"), patch("pdf_ocr.subprocess.run") as run:
            run.return_value.stdout = b"Example"
            self.assertEqual(pdf_ocr.recognize(b"pdf", 3, monotonic()+30), "Example")
            render, read = run.call_args_list
            self.assertEqual(render.args[0][1:5], ["-f", "3", "-l", "3"])
            self.assertFalse(render.kwargs.get("shell", False))
            self.assertEqual(read.kwargs["input"], b"Example")
