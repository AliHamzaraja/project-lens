import os
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import app
import pdf_ocr
import pdf_search
from document_store import Library
from test_pdf import client, fixture


def example(fmt="PNG", **kwargs):
    out = BytesIO()
    Image.new("RGB", (60, 40), "white").save(out, fmt, **kwargs)
    return out.getvalue()


def send(raw, name):
    return client.post("/documents", files={"file": (name, raw, "application/octet-stream")})


class ImageTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, LENS_OCR="1"))
        self.enterContext(patch.object(app, "LIBRARY", None))
        self.enterContext(patch.object(app, "DENSE", None))
        self.enterContext(patch.object(pdf_search, "_cache", {}))
        self.enterContext(patch("pdf_ocr.shutil.which", return_value="/mock"))
        self.run = self.enterContext(patch("pdf_ocr.subprocess.run"))
        self.run.return_value.stdout = b"Payment deadline is April 17."

    def test_jpeg_orientation(self):
        exif = Image.Exif()
        exif[274] = 6
        raw = example("JPEG", exif=exif)
        with Image.open(BytesIO(pdf_ocr.prepare_image(raw))) as img:
            self.assertEqual(img.size, (40, 60))
            self.assertFalse(img.getexif())

    def test_transparent_png(self):
        buf = BytesIO()
        Image.new("RGBA", (20, 20), (0, 0, 0, 0)).save(buf, "PNG")
        with Image.open(BytesIO(pdf_ocr.prepare_image(buf.getvalue()))) as img:
            self.assertEqual(img.getpixel((1, 1)), 255)

    def test_limits(self):
        buf = BytesIO()
        Image.new("L", (12001, 2)).save(buf, "PNG")
        self.assertEqual(send(buf.getvalue(), "huge.png").status_code, 413)
        self.assertEqual(send(b"x" * (pdf_search.MAX_BYTES + 1), "big.jpg").status_code, 413)
        self.run.assert_not_called()

    def test_unsupported_and_malformed(self):
        for raw, name in [(example(), "fake.jpg"), (example("GIF"), "file.gif"),
                          (example()[:18], "broken.png"), (example(), "file.pdf")]:
            self.assertEqual(send(raw, name).status_code, 422)
        self.run.assert_not_called()

    def test_disabled_or_empty(self):
        with patch.dict(os.environ, LENS_OCR="0"):
            self.assertEqual(send(example(), "off.png").status_code, 422)
            self.assertEqual(send(fixture("Normal text"), "demo.pdf").status_code, 200)
        self.run.return_value.stdout = b" "
        self.assertEqual(send(example(), "blank.png").status_code, 422)

    def test_direct_image_ocr(self):
        doc = send(example(), "sample.PNG").json()
        self.assertEqual(doc["ocr_pages"], [1])
        self.assertEqual(self.run.call_count, 1)
        self.assertEqual(self.run.call_args.args[0][0], "tesseract")
        result = client.post("/ask", json=dict(document_id=doc["document_id"], question="Payment deadline?"))
        hit = result.json()["sources"][0]
        self.assertEqual((hit["page"], hit["ocr"], hit["image"]), (1, True, True))

    def test_saved_originals_and_reopen(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        app.LIBRARY = Library(Path(folder))
        for fmt, name, mime in [("JPEG", "a.jpeg", "image/jpeg"), ("PNG", "b.png", "image/png")]:
            raw = example(fmt)
            key = send(raw, name).json()["document_id"]
            self.assertTrue(send(raw, name).json()["duplicate"])
            pdf_search._cache.clear()
            self.assertTrue(app.active_pdf(key).is_image)
            response = client.get(f"/documents/{key}/file")
            self.assertEqual(response.headers["content-type"], mime)
            self.assertEqual(response.content, raw)

    def test_mixed_selection(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        app.LIBRARY = Library(Path(folder))
        ids = [send(example(), "a.png").json()["document_id"],
               send(fixture("Payment deadline is May 13."), "b.pdf").json()["document_id"]]
        hits = client.post("/ask", json=dict(document_ids=ids, question="Payment deadline?")).json()["sources"]
        self.assertEqual({h["document_id"]: h.get("image", False) for h in hits}, dict(zip(ids, [True, False])))
