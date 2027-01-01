"""Check deterministic quality floors. No Ollama or latency thresholds."""
import json
from pathlib import Path
import sys


def check(lexical, memory):
    for method, floor in (("tfidf", 0.8646), ("bm25", 0.8542)):
        values = lexical["runs"][method]["summary"]
        if not (values["answerable"] == 32 and values["unsupported"] == 8
                and values["Recall@3"] == 1 and values["MRR@3"] >= floor):
            raise ValueError(f"Review {method} hard-suite results: {values}")
    if memory["total"] < 38 or memory["passed"] != memory["total"]:
        raise ValueError(f"Memory benchmark regression: {memory}")
    print("PASS retrieval and memory quality floors")


if __name__ == "__main__":
    check(json.loads(Path(sys.argv[1]).read_text()),
          json.loads(Path(sys.argv[2]).read_text())["summary"])
