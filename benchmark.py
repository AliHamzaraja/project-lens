"""Run in a separate process. The benchmark never opens the user's library."""
import argparse
import json
import os
import re
from pathlib import Path
from statistics import mean
from unittest.mock import patch

CASES = Path(__file__).with_name("benchmark_cases.json")


def metrics(ranked, gold, k):
    top = ranked[:k]
    found = set(top) & gold
    return {"recall": len(found) / len(gold), "precision": len(found) / k,
            "rr": next((1 / i for i, page in enumerate(top, 1) if page in gold), 0)}


def audit(result, hits, expected, gold, labels):
    import app
    answer = result["answer"]
    refs = [int(n) for group in re.findall(r"\[([0-9, ]+)\]", answer)
            for n in re.findall(r"\d+", group)]
    valid = bool(refs) and all(1 <= n <= len(hits) for n in refs)
    cited = {labels[n-1] for n in refs} if valid else set()
    texts = [hits[n-1]["text"] for n in refs] if valid else []
    generated = result["mode"] == "generated"
    # Match only excerpt content, never the page number or source label.
    plain = re.sub(r"\[[0-9, ]+\]", "", answer)
    excerpt = False
    if result["mode"] == "extractive":
        found = re.fullmatch(r'PDF excerpt \[(\d+)\] \(page (\d+)\) — “(.+)”', answer, re.S)
        if found and valid and len(refs) == 1:
            hit = hits[refs[0]-1]
            plain = found[3]
            excerpt = (int(found[2]) == hit["page"] and
                       re.search(r"(?<!\w)" + re.escape(plain) + r"(?!\w)", hit["text"]) is not None)
        elif valid and result.get("reason") == "recovered_excerpt":
            lines = answer.split("\n\n")
            parts = []
            for line, ref in zip(lines, refs):
                hit = hits[ref-1]
                prefix = hit.get("filename", "") + " — “"
                suffix = f"” [{ref}]"
                if not line.startswith(prefix) or not line.endswith(suffix):
                    break
                quote = line[len(prefix):-len(suffix)]
                if not quote or quote not in hit["text"]:
                    break
                parts.append(quote)
            excerpt = len(parts) == len(lines) == len(refs)
            plain = " ".join(parts)
    match = bool(expected) and all(re.search(r"\b(?:" + pattern + r")\b", plain, re.I)
                                   for pattern in expected)
    return dict(mode=result["mode"], answer=answer,
                expected_terms=bool(gold and generated and match),
                citation_check=bool(gold and generated and gold == cited and
                                    app.supported_details(answer, texts)),
                excerpt_match=bool(gold and excerpt and match and gold == cited),
                reason=result.get("reason"), retry_reason=result.get("retry_reason"),
                attempts=result.get("attempts"), declined=result["mode"] == "abstained")


def rescore(report):
    """Replay this suite's single-passage pages without running a model."""
    from pdf_search import split_page
    data = json.loads(CASES.read_text())
    lookup = {name + str(i): dict(page=i, text=text, filename=name + ".pdf")
              for name, pages in data["pages"].items() for i, text in enumerate(pages, 1)}
    if any(list(split_page(h["text"])) != [h["text"]] for h in lookup.values()):
        raise ValueError("Replay needs exactly one passage per page")
    models = [m for m, v in report["summary"].items() if isinstance(v, dict)]
    for row, case in zip(report["rows"], data["cases"], strict=True):
        selection, question, targets, expected = case
        if (question != row["question"] or sorted(targets.split()) != row["gold"]
                or sorted(selection.split()) != sorted(row["selection"].split())):
            raise ValueError("Report does not match the benchmark cases")
        labels = row["ranked"]
        hits = [lookup[label] for label in labels]
        for model in models:
            row[model] = audit(row[model], hits, expected, set(row["gold"]), labels)
    updated = summarize(report["rows"], models, report["config"]["k"])
    updated["config"] = report["config"]
    return updated


def run(k, models, reverse=False):
    import app
    from test_pdf import fixture
    data = json.loads(CASES.read_text())
    docs = {name: app.build_pdf(fixture(*pages), name + ".pdf")
            for name, pages in data["pages"].items()}
    rows = []
    # Give the production group search fixed identities for reproducible ordering.
    with patch.object(app, "active_pdf", side_effect=docs.__getitem__), patch.object(app, "saved_library") as library:
        library.return_value.listing.return_value = [
            dict(document_id=name, name=doc.name) for name, doc in docs.items()]
        for selection, question, targets, expected in data["cases"]:
            names = selection.split()
            if reverse:
                names.reverse()
            gold = set(targets.split())
            doc = docs[names[0]] if len(names) == 1 else app.PdfGroup("~".join(names))
            hits = doc.search(question)
            labels = [h.get("document_id", names[0]) + str(h["page"]) for h in hits]
            ranked = list(dict.fromkeys(labels))
            row = dict(selection=" ".join(names), question=question, gold=sorted(gold), ranked=ranked)
            if gold:
                row.update(metrics(ranked, gold, k))
            for model in models:
                result = app.generate(question, hits, model) if hits else dict(mode="skipped", answer="")
                row[model] = audit(result, hits, expected, gold, labels)
            rows.append(row)
    return summarize(rows, models, k)


def summarize(rows, models, k):
    positive = [r for r in rows if r["gold"]]
    negative = [r for r in rows if not r["gold"]]
    summary = {f"{key}@{k}": round(mean(r[field] for r in positive), 4)
               for key, field in [("Recall","recall"), ("Precision","precision"), ("MRR","rr")]}
    summary.update(answerable=len(positive), unsupported=len(negative),
                   no_hits_on_unsupported=sum(not r["ranked"] for r in negative))
    for model in models:
        summary[model] = {key: sum(r[model][key] for r in positive)
                          for key in ("expected_terms", "citation_check")}
        scores = summary[model]
        scores["generated_both"] = sum(r[model]["expected_terms"] and r[model]["citation_check"]
                                       for r in positive)
        scores["excerpt_matches"] = sum(r[model]["excerpt_match"] for r in positive)
        scores["combined_matches"] = scores["generated_both"] + scores["excerpt_matches"]
        scores["answerable_abstentions"] = sum(r[model]["declined"] for r in positive)
        scores["unsupported_skips"] = sum(r[model]["mode"] == "skipped" for r in negative)
        summary[model]["unsupported_skipped_or_declined"] = sum(
            r[model]["mode"] in ("skipped","abstained") for r in negative)
    return {"summary": summary, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, choices=range(1, 7), default=3)
    parser.add_argument("--models", action="store_true", help="Run both Ollama models")
    parser.add_argument("--reverse", action="store_true", help="Reverse PDF order to check rank bias")
    parser.add_argument("--rescore", type=Path, help="Recheck a saved report without Ollama")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    for key in ("DOCUMENT_DIR", "CHROMA_DIR"):
        os.environ.pop(key, None)
    if args.rescore:
        if args.output and args.output.resolve() == args.rescore.resolve():
            parser.error("Choose a different output file to preserve the original")
        os.environ.pop("EMBED_MODEL", None)
        report = rescore(json.loads(args.rescore.read_text()))
    else:
        report = run(args.k, ["qwen2.5:7b", "llama3.2:3b"] if args.models else [], args.reverse)
        report["config"] = {key: os.getenv(key) for key in
                            ("EMBED_MODEL", "LENS_RANK", "LENS_CHUNKS", "RERANK_MODEL")}
        report["config"].update(k=args.k, reverse=args.reverse, LENS_RANK=os.getenv("LENS_RANK", "coverage"),
                                LENS_CHUNKS=os.getenv("LENS_CHUNKS", "fixed"))
    print(json.dumps(report["summary"], indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
