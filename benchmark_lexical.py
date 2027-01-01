"""Compare PDF keyword scorers on the same cases without chat generation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def compare(before, after):
    changes = []
    for a, b in zip(before["rows"], after["rows"], strict=True):
        if any(a[key] != b[key] for key in ("selection", "question", "gold")):
            raise ValueError("Mismatched benchmark cases")
        if a["ranked"] == b["ranked"]:
            continue
        delta = b.get("rr", 0) - a.get("rr", 0)
        changes.append(dict(question=a["question"], selection=a["selection"], gold=a["gold"],
                            tfidf=a["ranked"][:3], bm25=b["ranked"][:3],
                            rr_delta=round(delta, 4)))
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="hard", choices=["original", "hard"])
    parser.add_argument("--embedding", help="Ollama embedding model for both runs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    env = dict(os.environ, LENS_RANK="coverage", LENS_CHUNKS="sentence")
    env.pop("EMBED_MODEL", None)
    env.pop("CHROMA_DIR", None)
    env.pop("DOCUMENT_DIR", None)
    if args.embedding:
        env["EMBED_MODEL"] = args.embedding
    runs = {}
    with TemporaryDirectory() as folder:
        for mode in ("tfidf", "bm25"):
            path = Path(folder) / (mode + ".json")
            print(mode, flush=True)
            subprocess.run([sys.executable, "benchmark.py", "--suite", args.suite,
                            "--output", str(path)], check=True, cwd=Path(__file__).resolve().parent,
                           env=dict(env, LENS_LEXICAL=mode))
            runs[mode] = json.loads(path.read_text())
    changes = compare(runs["tfidf"], runs["bm25"])
    args.output.write_text(json.dumps(dict(runs=runs, changes=changes), indent=2) + "\n")
    for row in changes:
        if row["rr_delta"]:
            print(row["question"], row["tfidf"], "->", row["bm25"], "gold", row["gold"])
    print("BM25 improved", sum(c["rr_delta"] > 0 for c in changes),
          "and worsened", sum(c["rr_delta"] < 0 for c in changes),
          "first relevant ranks at 3.")


if __name__ == "__main__":
    main()
