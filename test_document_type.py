import tempfile
import unittest
from unittest.mock import patch

import app
import pdf_search
from document_store import Library
from document_type import classify
from test_pdf import client, fixture, upload


class DocumentTypeTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(app, "DENSE", None))
        self.enterContext(patch.object(app, "LIBRARY", None))
        self.enterContext(patch.object(pdf_search, "_cache", {}))

    def test_examples(self):
        cases = {
            "Invoice": "PAYMENT DETAILS Invoice 4821 Total amount due $1,275.00",
            "Order": "Equipment order 4821. The studio ordered six drafting tables.",
            "Report": "Field report. Opening schedule. Decision record.",
            "Receipt": "Receipt 721. Subtotal $21. Sales tax $2. Amount paid $23.",
            "Contract": "Service agreement. The parties accept the governing law.",
        }
        for label, text in cases.items():
            with self.subTest(label=label):
                self.assertEqual(classify([(1, text)]), label)

    def test_ambiguous_and_weak_signals(self):
        for text in ("Please send an invoice.", "Unrelated weather notes",
                     "Contract signature. Receipt amount paid."):
            self.assertEqual(classify([(1, text)]), "Other")

    def test_no_filename_signal(self):
        r = client.post("/documents", files={"file": ("invoice.pdf", fixture("Weekly notes"))})
        self.assertEqual(r.json()["document_type"], "Other")

    def test_library_and_backfill(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        lib = app.LIBRARY = Library(folder)
        raw = fixture("Receipt 1234. Amount paid in full.")
        key = upload(raw).json()["document_id"]
        self.assertEqual(lib.listing()[0]["document_type"], "Receipt")
        with lib.database() as db:
            db.execute("DROP TABLE document_types")
        self.assertIsNone(lib.listing()[0]["document_type"])
        pdf_search._cache.clear()
        app.active_pdf(key)
        self.assertEqual(lib.listing()[0]["document_type"], "Receipt")
        self.assertTrue(upload(raw).json()["duplicate"])
        lib.delete(key)
        with lib.database() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM document_types").fetchone()[0], 0)

    def test_mixed_needs_independent_pages(self):
        order = "Work order 27. Quantity 2."
        invoice = "Invoice 301. Total due $2."
        self.assertEqual(classify([(1, order), (2, order), (3, invoice)]), "Mixed · Order + Invoice")
        self.assertFalse(classify([(1, order), (1, invoice)]).startswith("Mixed"))
        self.assertEqual(classify([(1, order), (2, "Ask about an invoice.")]), "Order")
