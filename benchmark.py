"""Run in a separate process. The benchmark never opens the user's library."""
import argparse
import json
import os
import re
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from unittest.mock import patch

CASES = Path(__file__).with_name("benchmark_cases.json")


SUITES = {"original": CASES, "hard": CASES.with_name("benchmark_hard.json")}
SUITES["unseen"] = CASES.with_name("benchmark_unseen.json")


def load_suite(suite):
    data = json.loads(SUITES[suite].read_text())
    pages = {name + str(i): name for name, texts in data["pages"].items()
             for i in range(1, len(texts) + 1)}
    seen = set()
    for selection, question, targets, expected in data["cases"]:
        names, gold = selection.split(), targets.split()
        if (not names or not set(names) <= data["pages"].keys()
                or any(pages.get(label) not in names for label in gold)
                or len(set(gold)) != len(gold) or bool(gold) != bool(expected)
                or (selection, question) in seen):
            raise ValueError(f"Invalid case: {question}")
        seen.add((selection, question))
        if len(gold) > 1 and len(expected) != len(gold):
            raise ValueError("Supply one answer pattern per page in target order")
        for label, pattern in zip(gold, expected):
            name = pages[label]
            page = data["pages"][name][int(label[len(name):])-1]
            if not re.search(r"\b(?:" + pattern + r")\b", page, re.I):
                raise ValueError(f"Answer pattern missing from {label} for {question}")
    return data


def metrics(ranked, gold, k):
    top = ranked[:k]
    found = set(top) & gold
    return {"recall": len(found) / len(gold), "precision": len(found) / k,
            "rr": next((1 / i for i, page in enumerate(top, 1) if page in gold), 0)}


def attribution(answer, targets, patterns, labels):
    """Each required page has one expected pattern in target order, independent of hit order."""
    if len(targets) < 2:
        return "single"
    if len(targets) != len(patterns):
        return "review"
    names = [re.sub(r"\d+$", "", page) for page in targets]
    if len(set(names)) != len(names):
        return "review"
    seen = set()
    for clause in re.split(r"\n+|(?<=[.!?;])\s+|,?\s+(?:while|whereas|and)\s+", answer, flags=re.I):
        owners = [i for i, name in enumerate(names)
                  if re.search(r"\b" + re.escape(name) + r"\b", clause, re.I)]
        if len(owners) != 1:
            continue
        i = owners[0]
        local = [int(n) for group in re.findall(r"\[([0-9, ]+)\]", clause)
                 for n in re.findall(r"\d+", group)]
        text = re.sub(r"\[[0-9, ]+\]", "", clause)
        found = {j for j, pattern in enumerate(patterns)
                 if re.search(r"\b(?:" + pattern + r")\b", text, re.I)}
        if found and re.search(r"\b(?:ruled out|rejected|denied|not|never)\b", text, re.I):
            return "review"
        if found and i not in found:
            return "fact_conflict"
        if found == {i}:
            local_pages = {labels[n-1] for n in local if 1 <= n <= len(labels)}
            if local and targets[i] not in local_pages:
                return "citation_conflict"
            if local_pages - set(targets):
                return "review"
            seen.add(i)
    return "matched" if len(seen) == len(targets) else "review"


def audit(result, hits, expected, gold, labels, targets=None):
    import app
    answer = result["answer"]
    refs = [int(n) for group in re.findall(r"\[([0-9, ]+)\]", answer)
            for n in re.findall(r"\d+", group)]
    valid = bool(refs) and all(1 <= n <= len(hits) for n in refs)
    cited = {labels[n-1] for n in refs} if valid else set()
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
        elif valid and result.get("reason") in {"recovered_excerpt", "cause_excerpts"}:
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
    association = (attribution(answer, targets, expected, labels)
                   if targets and match and (generated or excerpt) else "unchecked")
    linked = association in {"matched", "single", "unchecked"}
    if not gold:
        status = "unsupported"
    elif not refs:
        status = "uncited"
    elif not valid:
        status = "invalid"
    elif not gold <= cited:
        status = "missing"
    else:
        status = "extra" if cited - gold else "exact"
    # Extra pages cannot supply missing numbers or quotes for a required page.
    required_texts = [h["text"] for h, label in zip(hits, labels) if label in gold]
    supported = bool(gold and generated and gold <= cited and
                     app.supported_details(answer, required_texts))
    return dict(mode=result["mode"], answer=answer,
                attribution=association, citation_status=status,
                extra_pages=sorted(cited - gold) if gold else [],
                supported_with_extra=bool(status == "extra" and supported and match and linked),
                expected_terms=bool(gold and generated and match),
                citation_check=bool(supported and gold == cited and linked),
                excerpt_match=bool(gold and excerpt and match and gold == cited and linked),
                reason=result.get("reason"), retry_reason=result.get("retry_reason"),
                attempts=result.get("attempts"), declined=result["mode"] == "abstained")


def rescore(report):
    """Replay this suite's single-passage pages without running a model."""
    from pdf_search import split_page
    data = load_suite(report["config"].get("suite", "original"))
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
            row[model] = audit(row[model], hits, expected, set(row["gold"]), labels, targets.split())
    updated = summarize(report["rows"], models, report["config"]["k"])
    updated["config"] = report["config"]
    return updated


def run(k, models, reverse=False, suite="original"):
    import app
    from test_pdf import fixture
    data = load_suite(suite)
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
            start = perf_counter()
            hits = doc.search(question)
            elapsed = (perf_counter() - start) * 1000
            labels = [h.get("document_id", names[0]) + str(h["page"]) for h in hits]
            ranked = list(dict.fromkeys(labels))
            row = dict(selection=" ".join(names), question=question, gold=sorted(gold), ranked=ranked,
                       search_ms=round(elapsed, 3))
            if gold:
                row.update(metrics(ranked, gold, k))
            for model in models:
                result = app.generate(question, hits, model) if hits else dict(mode="skipped", answer="")
                row[model] = audit(result, hits, expected, gold, labels, targets.split())
            rows.append(row)
    return summarize(rows, models, k)


def summarize(rows, models, k):
    positive = [r for r in rows if r["gold"]]
    negative = [r for r in rows if not r["gold"]]
    summary = {f"{key}@{k}": round(mean(r[field] for r in positive), 4)
               for key, field in [("Recall","recall"), ("Precision","precision"), ("MRR","rr")]}
    summary.update(answerable=len(positive), unsupported=len(negative),
                   no_hits_on_unsupported=sum(not r["ranked"] for r in negative))
    summary["relevant_first"] = sum(bool(r["ranked"] and r["ranked"][0] in r["gold"])
                                    for r in positive)
    summary[f"all_pages@{k}"] = sum(set(r["gold"]) <= set(r["ranked"][:k]) for r in positive)
    if all("search_ms" in row for row in rows):
        summary["median_search_ms"] = round(median(row["search_ms"] for row in rows), 3)
    for model in models:
        summary[model] = {key: sum(r[model][key] for r in positive)
                          for key in ("expected_terms", "citation_check")}
        scores = summary[model]
        scores["generated_both"] = sum(r[model]["expected_terms"] and r[model]["citation_check"]
                                       for r in positive)
        scores["excerpt_matches"] = sum(r[model]["excerpt_match"] for r in positive)
        scores["combined_matches"] = scores["generated_both"] + scores["excerpt_matches"]
        scores["extra_citation_matches"] = sum(r[model]["supported_with_extra"] for r in positive)
        scores["attribution_conflicts"] = sum(r[model]["attribution"].endswith("_conflict")
                                              for r in positive)
        scores["attribution_review"] = sum(r[model]["attribution"] == "review" for r in positive)
        scores["answerable_abstentions"] = sum(r[model]["declined"] for r in positive)
        scores["unsupported_skips"] = sum(r[model]["mode"] == "skipped" for r in negative)
        summary[model]["unsupported_skipped_or_declined"] = sum(
            r[model]["mode"] in ("skipped","abstained") for r in negative)
    return {"summary": summary, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=SUITES, default="original")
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
        report = run(args.k, ["qwen2.5:7b", "llama3.2:3b"] if args.models else [], args.reverse, args.suite)
        import pdf_search
        report["config"] = {key: os.getenv(key) for key in
                            ("EMBED_MODEL", "LENS_RANK", "LENS_CHUNKS", "RERANK_MODEL")}
        report["config"].update(suite=args.suite, k=args.k, reverse=args.reverse, LENS_RANK=os.getenv("LENS_RANK", "coverage"),
                                LENS_CHUNKS=os.getenv("LENS_CHUNKS", "sentence"),
                                LENS_LEXICAL=pdf_search.lexical_mode(),
                                LENS_FUSION=pdf_search.fusion_mode())
        if pdf_search.fusion_mode() == "rrf" and os.getenv("EMBED_MODEL"):
            report["config"]["rrf_k"] = pdf_search.RRF_K
    print(json.dumps(report["summary"], indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
