"""Small local regression suite, with generated English print and known transcripts."""
import argparse
import io
import json
import os
from pathlib import Path
import re
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont
import pdf_search
import pdf_ocr

ORDER = ("Equipment order 4821", "The project coordinator is Mia Chen.",
         "The studio ordered six drafting tables.")
BILL = ("Invoice 7632", "The total amount due is $1,275.00.",
        "Payment is due on March 15, 2027.")
RECEIPT = ("Receipt 9364", "Amount paid $462.75.", "Payment received on June 18, 2026.")
REPORT = ("Field report", "Opening schedule", "The site opened on May 12, 2026.")
FIELDS = {ORDER: ("4821", "Mia Chen", "six drafting tables"),
          BILL: ("7632", "$1,275.00", "March 15, 2027"),
          RECEIPT: ("9364", "$462.75", "June 18, 2026"),
          REPORT: ("May 12, 2026",)}
CASES = [("order.jpg", "Order", [ORDER]), ("invoice.png", "Invoice", [BILL]),
         ("combined.pdf", "Mixed · Order + Invoice", [ORDER, BILL]),
         ("records.pdf", "Mixed · Receipt + Report", [RECEIPT, REPORT])]


def fixture(name, pages):
    images = []
    for page in pages:
        image = Image.new("RGB", (1440, 960), "white")
        draw = ImageDraw.Draw(image)
        for n, line in enumerate(page):
            draw.text((80, 105 + n*140), line, fill="black", font=ImageFont.load_default(size=48))
        images.append(image)
    stream = io.BytesIO()
    if name.endswith(".pdf"):
        images[0].save(stream, "PDF", save_all=True, append_images=images[1:], resolution=150, quality=95)
    else:
        images[0].save(stream, "JPEG" if name.endswith(".jpg") else "PNG", quality=92)
    return stream.getvalue()


def distance(a, b):
    row = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        prev, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1]+1, prev[j]+1, prev[j-1]+(x != y)))
    return row[-1]


def contains(text, value):
    return bool(re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", text))


def benchmark():
    if pdf_ocr.status() != "ready":
        raise SystemExit("Enable LENS_OCR=1 and install Tesseract English and Poppler.")
    chars = words = ce = we = hits = fields = 0
    failures, files = [], []
    for name, label, pages in CASES:
        raw = fixture(name, pages)
        start = perf_counter()
        doc = pdf_search.Document(raw, name)
        elapsed = round((perf_counter()-start)*1000, 1)
        if doc.document_type != label or doc.ocr_pages != list(range(1, len(pages)+1)):
            failures.append(name + " classification or OCR pages")
        for number, page in enumerate(pages, 1):
            expected = " ".join(page)
            actual = " ".join(" ".join(doc.page_lines.get(number, [])).split())
            chars += len(expected)
            words += len(expected.split())
            ce += distance(expected, actual)
            we += distance(expected.split(), actual.split())
            for field in FIELDS[page]:
                fields += 1
                if contains(actual, field):
                    hits += 1
                else:
                    failures.append(f"{name} page {number} missing {field}")
        files.append(dict(file=name, label=doc.document_type, ocr_pages=doc.ocr_pages, ingest_ms=elapsed))
    return dict(files=files, pages=sum(len(p) for _, _, p in CASES),
                character_error_rate=round(ce/chars, 5), word_error_rate=round(we/words, 5),
                matched_fields=hits, total_fields=fields, failures=failures)


def smoke():
    from fastapi.testclient import TestClient
    import app
    with TestClient(app.app) as client:
        for name, label, pages in CASES:
            upload = client.post("/documents", files={"file": (name, fixture(name, pages))})
            upload.raise_for_status()
            data = upload.json()
            assert data["document_type"] == label, data
            source = dict(document_id=data["document_id"])
            summary = client.post("/summary", json=source)
            summary.raise_for_status()
            result = summary.json()
            assert result["image"] == (not name.endswith(".pdf"))
            for index, page in enumerate(pages, 1):
                excerpts = " ".join(x["text"] for x in result["items"] if x["page"] == index and x["ocr"])
                assert contains(excerpts, FIELDS[page][0]), (name, excerpts)
        print("PASS OCR uploads, classification and cited local summaries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    os.environ["LENS_OCR"] = "1"
    result = benchmark()
    report = json.dumps(result, indent=2)
    print(report)
    if args.output:
        args.output.write_text(report+"\n", encoding="utf-8")
    if result["failures"]:
        raise SystemExit(1)
    if args.smoke:
        smoke()
