"""Paired long-page retrieval experiment. Run as a standalone process."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

# Each target is a complete evidence span. Only the page and question enter search.
REPORTS = {
    "Water": [
        ("Why was the north intake shut down after inspection?",
         "The north intake was shut down after inspection on the recommendation of the regional water quality officer because the laboratory identified traces of industrial solvent in the upstream sampling tank despite the earlier field test showing normal acidity and acceptable levels of dissolved oxygen."),
        ("When did the north intake resume service?",
         "The north intake resumed service on September 14 after two clear samples."),
        ("What repair did the east pumping station require and how long did it take?",
         "The east pumping station required a replacement seal on its secondary discharge valve after the overnight pressure test. The crew completed that repair in eleven hours using parts collected from the regional maintenance depot."),
        ("How much did the west reservoir inspection cost?",
         "The west reservoir inspection cost 6400 dollars including travel and equipment hire."),
    ],
    "Museum": [
        ("Which group funded the textile gallery renovation?",
         "The textile gallery renovation was funded by the Friends of Riverside Museum."),
        ("What caused the closure of the sculpture hall?",
         "The closure of the sculpture hall followed a routine safety inspection carried out by a team of independent structural engineers that found the steel supports beneath the largest marble exhibit had shifted far enough to put the surrounding display cases at risk of collapse."),
        ("How many visitors attended the final evening tour?",
         "The final evening tour attracted 184 visitors after the ticket office removed duplicate reservations."),
        ("Who took over the archive and what was their first decision?",
         "The archive passed to a new curator named Dana Morris following the retirement of the founding director in March. Her first decision was to move the photographic negatives into a dedicated cold storage room."),
    ],
}

CONTEXT = [
    "The board received the quarterly report at its regular meeting in the municipal offices near the central station.",
    "Staff reviewed the inspection calendar and checked the dates against the earlier schedule circulated to maintenance contractors.",
    "The finance office requested copies of all receipts before approving any additional payments for equipment or repairs.",
    "Several residents asked whether the proposed closure would affect public access during the first week of September.",
    "The committee discussed a temporary reduction in service while the contractor completed work on the main entrance.",
    "An earlier draft estimated that the inspection would cost 8200 dollars including an allowance for overnight travel.",
    "The final invoice for the electrical work remained open pending a second review by the finance director.",
    "A separate team recorded attendance at the public meeting and invited visitors to submit written comments by Friday.",
    "The communications office agreed to publish a revised timetable once the board had approved the operating plan.",
    "An independent review found that the previous estimate had included duplicate entries from two different departments.",
    "The regional office appointed a temporary coordinator to monitor the remaining work and report any delays to management.",
    "An earlier proposal called for service to resume on September 10 provided the necessary checks were completed.",
    "The director requested an updated list of suppliers and a comparison of repair costs across the entire district.",
    "The safety officer confirmed that the main entrance could remain open during the next phase of renovation.",
    "The committee agreed to keep the original records available for inspection until the end of the financial year.",
    "The next public meeting will include a presentation on equipment replacement and the allocation of funds for training.",
    "The board deferred a decision on the funding request until the next round of applications in October.",
    "The records team moved the older inspection files into storage and scanned the remaining papers for internal review.",
]


def pages():
    for name, cases in REPORTS.items():
        blocks = CONTEXT.copy()
        for position, (_, span) in zip((2, 7, 12, 17), cases):
            blocks.insert(position, span)
        # Rotate entire blocks, never splitting the annotated evidence.
        for offset in range(len(blocks)):
            yield name, offset, " ".join(blocks[offset:] + blocks[:offset]), cases


def rank(span, hits):
    return next((i for i, h in enumerate(hits[:3], 1) if span in h["text"]), None)


def run():
    import app
    import pdf_rank
    from test_pdf import fixture
    rows = []
    counts = {"fixed": 0, "sentence": 0}
    for name, offset, text, cases in pages():
        raw = fixture(text)
        docs = {}
        for mode in counts:
            with patch.dict(os.environ, LENS_CHUNKS=mode):
                doc = app.build_pdf(raw, name + ".pdf")
            if doc.pages != 1 or doc.chunks != [(1, t) for t in split(text, mode)]:
                raise ValueError(f"PDF text changed during extraction in {name} at {offset}")
            docs[mode] = doc
            counts[mode] += len(doc.chunks)
        for question, span in cases:
            row = dict(report=name, offset=offset, question=question, evidence=span)
            query = app.embed([question]) if app.DENSE else None
            for mode, doc in docs.items():
                hits = doc.search(question, query_embedding=query)
                row[mode] = dict(intact=any(span in t for _, t in doc.chunks),
                                 rank=rank(span, hits), hits=[h["text"] for h in hits[:3]])
            rows.append(row)
    summary = dict(embedding=app.DENSE or "keyword", ranking=pdf_rank.MODE,
                   questions=len({r["question"] for r in rows}), trials=len(rows))
    for mode in counts:
        summary[mode] = dict(chunks=counts[mode], intact=sum(r[mode]["intact"] for r in rows),
                             first=sum(r[mode]["rank"] == 1 for r in rows),
                             top3=sum(r[mode]["rank"] is not None for r in rows))
    for a, b, label in [("sentence", "fixed", "gained"), ("fixed", "sentence", "lost")]:
        summary[label] = sum(r[a]["rank"] is not None and r[b]["rank"] is None for r in rows)
    return dict(summary=summary, rows=rows)


def split(text, mode):
    from pdf_search import split_page
    with patch.dict(os.environ, LENS_CHUNKS=mode):
        return list(split_page(text))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    for key in ("DOCUMENT_DIR", "CHROMA_DIR"):
        os.environ.pop(key, None)
    result = run()
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))
