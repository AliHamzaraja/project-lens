"""Paired live evaluation of Project Lens Compare on the frozen unseen suite."""
import argparse
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import re
from unittest.mock import patch

import benchmark

RANKS = ("coverage", "evidence")
MODELS = ("qwen2.5:7b", "llama3.2:3b")


def retrieve(data):
    import app
    import pdf_rank
    from test_pdf import fixture

    docs = {key: app.build_pdf(fixture(*pages), key + ".pdf")
            for key, pages in data["pages"].items()}
    rows = []
    with patch.object(app, "active_pdf", side_effect=docs.__getitem__), patch.object(app, "saved_library") as lib:
        lib.return_value.listing.return_value = [
            dict(document_id=k, name=d.name) for k, d in docs.items()]
        for i, (selection, question, targets, patterns) in enumerate(data["cases"], 1):
            names = selection.split()
            doc = docs[names[0]] if len(names) == 1 else app.PdfGroup("~".join(names))
            for rank in RANKS:
                with patch.object(pdf_rank, "MODE", rank):
                    hits = deepcopy(doc.search(question))
                labels = [h.get("document_id", names[0]) + str(h["page"]) for h in hits]
                rows.append(dict(case=i, rank=rank, selection=selection, question=question,
                                 gold=targets.split(), patterns=patterns, ranked=labels,
                                 hits=hits, results={}))
    return rows


def excerpt_ok(answer, hits, labels, targets, patterns):
    # Handle both filename-prefixed excerpts and bare role recovery quotes.
    required = dict(zip(targets, patterns, strict=True))
    seen = set()
    for line in answer.split("\n\n"):
        match = re.fullmatch(r'(?:(.+?) — )?“(.+?)” \[(\d+)\]', line, re.S)
        if not match or not 1 <= int(match[3]) <= len(hits):
            return False
        i = int(match[3]) - 1
        name, quote, _ = match.groups()
        page = labels[i]
        if name and name != hits[i].get("filename"):
            return False
        if page not in required or quote not in hits[i]["text"]:
            return False
        if not re.search(r"\b(?:" + required[page] + r")\b", quote, re.I):
            return False
        seen.add(page)
    return bool(required) and seen == set(required)


def score(row, result):
    gold, labels = row["gold"], row["ranked"]
    audit = benchmark.audit(result, row["hits"], row["patterns"], set(gold), labels, gold)
    mode = result["mode"]
    if mode in ("offline", "unavailable"):
        raise RuntimeError("Model unavailable. Check Ollama and the model tags.")
    if mode == "skipped":
        verdict = "no_hits"
    elif mode == "abstained":
        verdict = "abstained"
    elif not gold:
        verdict = "unsupported_output"
    elif mode == "generated" and audit["expected_terms"] and audit["citation_check"]:
        verdict = "generated_match"
    elif mode == "extractive" and audit["excerpt_match"] and len(gold) == 1:
        # benchmark.audit checks the page, citation, literal PDF quote and terms.
        verdict = "excerpt_match"
    elif mode == "extractive" and excerpt_ok(result["answer"], row["hits"], labels, gold, row["patterns"]):
        verdict = "excerpt_match"
        audit.update(excerpt_match=True, attribution="verified_by_page")
    else:
        verdict = "review"
    refs = [int(n) for group in re.findall(r"\[([0-9, ]+)\]", result["answer"])
            for n in re.findall(r"\d+", group)]
    return dict(audit, verdict=verdict, cited_pages=[labels[n-1] if 1 <= n <= len(labels)
                else None for n in refs], seconds=result.get("seconds"),
                recovery_reason=result.get("recovery_reason"))


def matched(result):
    return result["verdict"] in ("generated_match", "excerpt_match")


def summarize(rows):
    metrics, pairs = {}, {}
    for model in MODELS:
        groups = {}
        for rank in RANKS:
            group = {r["case"]: r for r in rows if r["rank"] == rank}
            groups[rank] = group
            positive = [r["results"][model] for r in group.values() if r["gold"]]
            negative = [r["results"][model] for r in group.values() if not r["gold"]]
            metrics.setdefault(model, {})[rank] = dict(
                answerable=len(positive), combined_matches=sum(map(matched, positive)),
                answerable_outcomes=dict(Counter(x["verdict"] for x in positive)),
                citation_status=dict(Counter(x["citation_status"] for x in positive)),
                multi_doc_attribution=dict(Counter(r["results"][model]["attribution"]
                    for r in group.values() if len(r["gold"]) > 1)),
                unsupported=len(negative),
                unsupported_outcomes=dict(Counter(x["verdict"] for x in negative)))
        gains, losses, changed = [], [], []
        for i, left in groups["coverage"].items():
            right = groups["evidence"][i]
            a, b = (r["results"][model] for r in (left, right))
            if matched(a) != matched(b):
                (gains if matched(b) else losses).append(i)
            if a["verdict"] != b["verdict"] or a["answer"] != b["answer"]:
                changed.append(i)
        pairs[model] = dict(gained_matches=gains, lost_matches=losses, changed_outputs=changed)
    return dict(summary=metrics, coverage_to_evidence=pairs)


def evaluate(rows, runner):
    # Group by model to limit Ollama reloads. Alternate rank order by question.
    for model in MODELS:
        for row in sorted(rows, key=lambda r: (r["case"], RANKS.index(r["rank"]) ^ (r["case"] % 2))):
            hits = deepcopy(row["hits"])
            result = runner(row["question"], hits, model) if hits else dict(mode="skipped", answer="")
            print(model, row["case"], row["rank"], result["mode"], flush=True)
            row["results"][model] = score(row, result)
    return summarize(rows)


def rescore(report):
    """Rebuild one-passage fixture pages and audit saved answers without generation."""
    data = benchmark.load_suite("unseen")
    rows = report["rows"]
    if report["config"]["suite"] != "unseen":
        raise ValueError("Expected the unseen suite")
    remaining = {(i, rank) for i in range(1, len(data["cases"]) + 1) for rank in RANKS}
    updated = deepcopy(rows)
    for row in updated:
        key = row["case"], row["rank"]
        if key not in remaining or set(row["results"]) != set(MODELS):
            raise ValueError("Unexpected or duplicate result")
        remaining.remove(key)
        case = data["cases"][row["case"] - 1]
        if [row["selection"], row["question"], " ".join(row["gold"]), row["patterns"]] != case:
            raise ValueError("Saved case differs from the current suite")
        lookup = {name + str(i): dict(page=i, text=text, filename=name + ".pdf")
                  for name in row["selection"].split()
                  for i, text in enumerate(data["pages"][name], 1)}
        source = dict(row, hits=[lookup[label] for label in row["ranked"]])
        row["results"] = {model: score(source, result) for model, result in row["results"].items()}
    if remaining:
        raise ValueError("Incomplete benchmark")
    return dict(config=dict(report["config"], rescored=True), rows=updated, **summarize(updated))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.getenv("RERANK_MODEL"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rescore", type=Path, help="Audit saved responses offline")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path to preserve prior runs.")
    if args.rescore:
        os.environ.pop("EMBED_MODEL", None)
        os.environ.pop("DOCUMENT_DIR", None)
        os.environ.pop("CHROMA_DIR", None)
        report = rescore(json.loads(args.rescore.read_text(encoding="utf-8")))
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(report, out, indent=2, ensure_ascii=False)
            out.write("\n")
        print(json.dumps(report["summary"], indent=2))
        return
    if not args.model or not Path(args.model).expanduser().is_dir():
        parser.error("Set RERANK_MODEL or pass --model with the local MiniLM folder.")
    model = Path(args.model).expanduser().resolve()
    for key in ("DOCUMENT_DIR", "CHROMA_DIR"):
        os.environ.pop(key, None)
    settings = dict(EMBED_MODEL="embeddinggemma", LENS_CHUNKS="sentence", LENS_FUSION="weighted",
                    LENS_LEXICAL="tfidf", LENS_RANK="coverage")
    os.environ.update(settings, RERANK_MODEL=str(model))
    import app
    for tag in MODELS:
        app.ollama("show", model=tag)
    rows = retrieve(benchmark.load_suite("unseen"))
    report = evaluate(rows, app.run_model)
    print(json.dumps(report, indent=2))
    for row in rows:
        row.pop("hits")
    settings.pop("LENS_RANK")
    report.update(config=dict(suite="unseen", ranks=RANKS, models=MODELS, reranker=model.name,
                              context="all returned hits", **settings), rows=rows)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, ensure_ascii=False)
        out.write("\n")


if __name__ == "__main__":
    main()
