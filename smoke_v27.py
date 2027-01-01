"""Read on stdin by docker-v27.sh. Uses an in-memory two-page PDF."""
import sys
import numpy as np
from io import BytesIO

from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

import app
import pdf_rank


def fixture():
    writer = PdfWriter()
    for text in ["A power surge was suspected as the cause of the shutdown.",
                 "A broken fan caused the shutdown."]:
        page = writer.add_blank_page(width=612, height=792)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    out = BytesIO()
    writer.write(out)
    return out.getvalue()


def check(neural):
    if neural:
        # Run outside FastAPI so a model failure prints its original traceback.
        print("Checking MiniLM loading and CPU scoring", flush=True)
        scores = np.asarray(pdf_rank.encoder().predict(
            [("What caused the shutdown?", passage) for passage in
             ("A broken fan caused the shutdown.", "Power loss was suspected.")],
            batch_size=8, show_progress_bar=False)).reshape(-1)
        assert scores.size == 2 and np.isfinite(scores).all(), scores
        print("PASS MiniLM scoring", flush=True)
        pdf_rank.encoder.cache_clear()  # The API must load the model independently.
    with TestClient(app.app) as client:
        assert b"retrievalPanel" in client.get("/").content
        options = client.get("/retrieval-options").json()
        assert options["neural"] == options["dense"] == neural, options
        assert options["defaults"]["rank"] == "coverage"
        uploaded = client.post("/documents", files={"file": ("check.pdf", fixture(), "application/pdf")})
        uploaded.raise_for_status()
        query = dict(document_id=uploaded.json()["document_id"], question="What caused the shutdown?",
                     generate=False)
        for rank in ("coverage", "cross", "evidence"):
            settings = dict(lexical="bm25", fusion="rrf" if neural else "weighted", rank=rank)
            result = client.post("/ask", json=dict(query, retrieval=settings))
            if not neural and rank != "coverage":
                assert result.status_code == 422, result.text
                continue
            assert result.status_code == 200, (rank, result.text)
            data = result.json()
            assert {h["page"] for h in data["sources"]} == {1, 2}, data
            assert data["retrieval"]["rank"] == rank
        if neural:
            assert pdf_rank.encoder.cache_info().currsize == 1
        assert client.get("/retrieval-options").json() == options
    print("PASS", "neural" if neural else "standard", flush=True)


if __name__ == "__main__":
    check(sys.argv[1] == "neural")
