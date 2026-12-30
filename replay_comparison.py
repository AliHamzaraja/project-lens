"""Replay trusted local PDF comparison exports without reading the document library."""
import argparse
import csv
import json
import os
from pathlib import Path
from unittest.mock import patch


def replay(row, trace=False):
    import app
    model = row["model"]
    if model not in {"qwen2.5:7b", "llama3.2:3b"}:
        raise ValueError("Unexpected model in CSV")
    hits = json.loads(row["sources_json"])
    question = row["question"]
    if not hits:
        return dict(model=model, question=question, mode="skipped")
    call = app.ollama
    replies = []

    def capture(endpoint, **kwargs):
        result = call(endpoint, **kwargs)
        if trace and endpoint == "chat":
            replies.append(result["message"]["content"])
        return result

    with patch.object(app, "ollama", capture):
        result = app.run_model(question, hits, model, row.get("table_citation_mode") == "auto")
    if trace and (result.get("retry") or result["mode"] == "abstained"):
        result["raw_attempts"] = replies
    result.update(question=question, pages=[h["title"] for h in hits],
                  previous_mode=row["mode"], previous_answer=row["answer"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--trace", action="store_true", help="Include raw replies on retries and declines")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    for key in ("DOCUMENT_DIR", "CHROMA_DIR", "EMBED_MODEL"):
        os.environ.pop(key, None)
    os.environ["OLLAMA_URL"] = "http://127.0.0.1:11434"
    csv.field_size_limit(2000000)
    with args.csv.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        parser.error("Empty comparison export")
    if args.output.exists():
        parser.error("Choose a fresh output path to preserve previous runs")
    results = []
    for i, row in enumerate(rows, 1):
        result = replay(row, args.trace)
        print(i, result["model"], result["mode"], result.get("reason", ""), flush=True)
        results.append(result)
    with open(args.output, "x", encoding="utf-8", opener=lambda path, flags: os.open(path, flags, 0o600)) as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
