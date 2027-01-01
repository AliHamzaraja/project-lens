"""Compare coverage, matched-pool cross-encoding and production cross-encoding."""
import argparse
import json
import os
from math import ceil, log2
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch

import benchmark

MODES = ("coverage", "cross3", "cross10")


def ndcg(row):
    gold = set(row["gold"])
    discounts = [1 / log2(i + 2) for i in range(3)]
    ideal = sum(discounts[:len(gold)])
    return sum(d for d, label in zip(discounts, row["ranked"]) if label in gold) / ideal


def changes(before, after):
    result = []
    for i, (a, b) in enumerate(zip(before, after, strict=True), 1):
        if any(a[k] != b[k] for k in ("question", "selection", "gold")):
            raise ValueError(f"Case {i} differs across runs")
        left, right = a["ranked"][:3], b["ranked"][:3]
        if left == right:
            continue
        gold = set(a["gold"])
        result.append(dict(case=i, question=a["question"], gold=a["gold"],
                           before=left, after=right, lost=sorted((gold & set(left)) - set(right)),
                           gained=sorted((gold & set(right)) - set(left)),
                           rr_delta=round(b.get("rr", 0) - a.get("rr", 0), 4)))
    return result


def evaluate(mode, suite):
    import pdf_rank
    original = pdf_rank.order

    def matched(question, groups):
        return original(question, [group[:3] for group in groups])

    rank_mode = "cross" if mode in ("cross3", "cross10") else mode
    with patch.object(pdf_rank, "MODE", rank_mode), \
         patch.object(pdf_rank, "order", matched if mode == "cross3" else original):
        return benchmark.run(3, [], suite=suite)


def run(suite, rounds, modes=MODES):
    runs = {key: [] for key in modes}
    for i in range(rounds):
        start = i % len(modes)
        for mode in modes[start:] + modes[:start]:
            print(f"Round {i+1}/{rounds}  {mode}", flush=True)
            runs[mode].append(evaluate(mode, suite))
    summaries = {}
    for key, reports in runs.items():
        first = reports[0]
        for other in reports[1:]:
            if changes(first["rows"], other["rows"]):
                raise ValueError(f"Top three changed between {key} repeats")
        times = sorted(r["search_ms"] for report in reports for r in report["rows"])
        summaries[key] = dict(first["summary"], median_search_ms=round(median(times), 3),
                              p95_search_ms=times[ceil(.95 * len(times)) - 1])
        summaries[key]["nDCG@3"] = round(mean(ndcg(r) for r in first["rows"] if r["gold"]), 4)
    pairs = {}
    first_mode, second_mode, third_mode = modes
    for a, b in ((first_mode, second_mode), (second_mode, third_mode), (first_mode, third_mode)):
        pairs[a + "_to_" + b] = changes(runs[a][0]["rows"], runs[b][0]["rows"])
    return dict(summary=summaries, changes=pairs, runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.getenv("RERANK_MODEL"), help="Local cross-encoder directory")
    parser.add_argument("--embedding", default="embeddinggemma")
    parser.add_argument("--suite", choices=benchmark.SUITES, default="hard")
    parser.add_argument("--evidence", action="store_true",
                        help="Compare coverage, cross3 and evidence with three candidates per PDF")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1 or not args.embedding.strip():
        parser.error("Provide positive rounds and a nonempty embedding name")
    if not args.model or not Path(args.model).expanduser().is_dir():
        parser.error("Set RERANK_MODEL or pass --model with the local cross-encoder folder")
    model = Path(args.model).expanduser().resolve()
    os.environ.update(EMBED_MODEL=args.embedding, RERANK_MODEL=str(model), LENS_LEXICAL="tfidf",
                      LENS_FUSION="weighted", LENS_CHUNKS="sentence", LENS_RANK="coverage")
    for name in ("DOCUMENT_DIR", "CHROMA_DIR"):
        os.environ.pop(name, None)
    import pdf_rank
    try:
        pdf_rank.encoder().predict([("Which project?", "Project Lens")], show_progress_bar=False)
    except ImportError as exc:
        parser.error(f"Check sentence-transformers in this environment: {exc}")
    except Exception as exc:
        parser.error(f"Unable to warm up the local cross-encoder: {exc}")
    modes = ("coverage", "cross3", "evidence") if args.evidence else MODES
    report = run(args.suite, args.rounds, modes)
    report["config"] = dict(suite=args.suite, modes=modes, rounds=args.rounds, model=model.name,
                            embedding=args.embedding, lexical="tfidf", fusion="weighted",
                            chunks="sentence", k=3)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))
    for pair, rows in report["changes"].items():
        print(pair, "RR improved", sum(r["rr_delta"] > 0 for r in rows),
              "worsened", sum(r["rr_delta"] < 0 for r in rows))
        for row in rows:
            if row["lost"] or row["gained"] or row["rr_delta"]:
                print(f'Q{row["case"]}', row["question"], row["before"], "->", row["after"], "lost", row["lost"], "gained", row["gained"])


if __name__ == "__main__":
    main()
