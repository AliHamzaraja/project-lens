import os
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from fastapi import HTTPException

import pdf_search
from document_store import Library
from test_pdf import fixture


class ChunkDefaults(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("LENS_CHUNKS", None)
        self.enterContext(patch.object(pdf_search, "_cache", {}))
        self.text = "water " * 149 + "valve. " + "pump " * 180

    def test_default_and_override(self):
        self.assertEqual(len(list(pdf_search.split_page(self.text))), 3)
        os.environ["LENS_CHUNKS"] = "fixed"
        self.assertEqual(len(list(pdf_search.split_page(self.text))), 2)
        os.environ["LENS_CHUNKS"] = "typo"
        with self.assertRaises(ValueError):
            list(pdf_search.split_page(self.text))

    def test_same_count_different_text_and_reuse(self):
        with tempfile.TemporaryDirectory() as folder:
            embed = Mock(side_effect=lambda texts: np.ones((len(texts), 3)))
            def build(raw, name):
                return pdf_search.Document(raw, name, embed, cache_dir=folder, model="test")
            raw = fixture(self.text + " extra " * 30)
            with patch.dict(os.environ, LENS_CHUNKS="fixed"):
                old = build(raw, "test.pdf")
            new = build(raw, "test.pdf")
            self.assertEqual(len(old.chunks), len(new.chunks))
            self.assertNotEqual(old.chunks, new.chunks)
            self.assertEqual(new.vector_cache, "saved")
            self.assertEqual(build(raw, "test.pdf").vector_cache, "reused")
            self.assertEqual(embed.call_count, 2)
            short = fixture("A short water report.")
            with patch.dict(os.environ, LENS_CHUNKS="fixed"):
                build(short, "short.pdf")
            self.assertEqual(build(short, "short.pdf").vector_cache, "reused")

    def test_library_reopen_and_duplicate(self):
        with tempfile.TemporaryDirectory() as folder:
            library = Library(folder)
            raw = fixture(self.text)
            with patch.dict(os.environ, LENS_CHUNKS="fixed"):
                original = library.add(raw, "test.pdf", pdf_search.Document)
            key = original["document_id"]
            self.assertEqual(original["chunks"], 2)
            pdf_search.forget(key)
            library.open(key, pdf_search.Document)
            self.assertEqual(library.listing()[0]["chunks"], 3)
            with patch.dict(os.environ, LENS_CHUNKS="fixed"):
                duplicate = library.add(raw, "other.pdf", pdf_search.Document)
            self.assertEqual(duplicate["chunks"], 2)
            self.assertEqual(library.listing()[0]["chunks"], 2)
            self.assertEqual(duplicate["document_id"], key)
            self.assertEqual(library.original(key), raw)

    def test_limit_fallback_and_rejection(self):
        # Five fixed windows per page. Earlier sentence breaks require six.
        text = ("word " * 139 + "stop. ") * 5 + "word " * 80
        raw = fixture(*([text] * 100))
        self.assertGreater(len(list(pdf_search.split_page(text))), 5)
        chunks = pdf_search.extract(raw)[2]
        self.assertEqual(len(chunks), 500)
        self.assertEqual(chunks[-1][0], 100)
        self.assertEqual(len(chunks[0][1].split()), 180)
        with self.assertRaises(HTTPException) as error:
            pdf_search.extract(fixture(*([text + " more" * 31] * 100)))
        self.assertEqual(error.exception.status_code, 413)
