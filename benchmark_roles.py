"""Compare local models on resolved questions with fixed fictional evidence."""
import argparse
from collections import Counter
import json
from pathlib import Path

import pdf_evidence


def evidence():
    return [
        dict(document_id="alder", filename="Alder_Studio.pdf", page=1, tables=[],
             text="Leila Ford was the interim manager during launch. Arun Shah became permanent manager on May 18."),
        dict(document_id="cedar", filename="Cedar_Tool_Library.pdf", page=1, tables=[],
             text="Owen Kim served as interim manager. Rosa Diaz became permanent manager on June 1."),
    ]


def run():
    import app  # Only live runs should initialize the embedding service.
    hits = evidence()
    cases = [
        ("Who became the permanent manager?", "Arun Shah [1] and Rosa Diaz [2]"),
        ("When did Arun Shah and Rosa Diaz become permanent manager?", "May 18 [1] and June 1 [2]"),
        ("Who held the position before Arun Shah and Rosa Diaz?", "Leila Ford [1] and Owen Kim [2]"),
        ("What was Owen Kim’s role?", "Interim manager [2]"),
        ("What was Owen Kim’s annual salary?", "Abstain. No salary is stated."),
    ]
    rows = []
    for model in ("qwen2.5:7b", "llama3.2:3b"):
        for question, expected in cases:
            result = app.run_model(question, hits, model)
            rows.append(dict(question=question, expected=expected, **result))
            print(model, question, result["mode"], result["answer"], flush=True)
    return dict(evidence=hits, rows=rows)


def replay(saved):
    """Recheck final rows only. The original model calls and times are unchanged."""
    if saved["evidence"] != evidence():
        raise ValueError("Replay requires the same benchmark passages in the same order.")
    rows = []
    for original in saved["rows"]:
        row = pdf_evidence.recover_roles(original["question"], saved["evidence"], original)
        if row is not original:
            row["citation"] = "Recovered excerpt · Auto-cited"
            row["previous_mode"] = original["mode"]
        rows.append(row)
    return dict(evidence=saved["evidence"], rows=rows, replay=True)


def counts(rows):
    result = {}
    for row in rows:
        key = "recovered_excerpt" if row.get("recovery_reason") else row["mode"]
        result.setdefault(row["model"], Counter())[key] += 1
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay", type=Path, help="Recheck an existing role report without model calls")
    args = parser.parse_args()
    if args.replay and args.replay.resolve() == args.output.resolve():
        parser.error("Use a separate output file for replay.")
    report = replay(json.loads(args.replay.read_text(encoding="utf-8"))) if args.replay else run()
    report["counts"] = counts(report["rows"])
    print(json.dumps(report["counts"], indent=2))
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if any(r["mode"] in ("offline", "unavailable") for r in report["rows"]):
        raise SystemExit("Incomplete run. Check Ollama and the installed models.")
