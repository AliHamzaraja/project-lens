"""Group retrieval and conservative checks using only the selected passages."""
import re
from datetime import datetime
import pdf_math
import pdf_tables


def cross_document(q):
    return bool(re.search(
        r"\b(?:both|neither|across|versus|vs|contrast|compare|comparison|similarities|differences|"
        r"(?:each|every|all|either) (?:of the )?(?:projects?|reports?|documents?|pdfs?|files?|studies))\b",
        q, re.I))


def expansion(question):
    """Keep the original semantic query. Add lexical variants only for relevant concepts."""
    q = question.casefold()
    variants = []
    if re.search(r"\b(?:delay\w*|postpon\w*|late)\b", q):
        variants.append("delay delayed delays postponed postponement")
    if re.search(r"\b(?:pending|undecided|deferred|decisions?|proposals?)\b", q):
        variants.append("pending proposal deferred decision undecided approved")
    if re.search(r"\b(?:start\w*|begin\w*|began|launch\w*|operations?)\b", q):
        variants.append("started start first began recording launch activated")
    if re.search(r"\b(?:establish\w*|conclusions?|determine\w*|inconclusive)\b", q):
        variants.append("establish established determine determined conclusion")
    if re.search(r"\b(?:duplicates?|deduplicat\w*|cleanup)\b", q):
        variants.append("duplicates cleanup deduplication")
    return " ".join(variants)


def clean_count(question, hit):
    # Only pick a post-cleanup row when the passage explicitly ties it to deduplication.
    q = question.lower()
    if not (re.search(r"\bhow many\b", q) and
            re.search(r"\b(?:after|following)\b.*\b(?:duplicates?|deduplication)\b", q)
            and re.search(r"\bduplicate\w*\b", hit["text"], re.I)):
        return None
    if re.search(r"\b(?:accepted|rejected|excluded|total|combined|before|each|both|more|fewer)\b", q):
        return None
    # Keep subject qualifiers so an unrelated table cannot answer a new topic.
    subjects = pdf_tables.terms(q) - set(
        "how many did do were are there remained remain after following removing removal "
        "of the duplicate deduplication from in at for".split())
    if not subjects or not subjects <= pdf_tables.terms(hit["text"]):
        return None
    candidates = []
    for grid in hit.get("tables", []):
        title, *cols = grid["header"]
        for row, *values in grid["rows"]:
            if not re.search(r"\b(?:after cleanup|after deduplication|deduplicated)\b", row, re.I):
                continue
            for col, value in zip(cols, values):
                if pdf_tables.terms(col) <= pdf_tables.terms(q) and pdf_tables.COUNT.fullmatch(value):
                    candidates.append(dict(kind="cell", column=col, row=row, quote=value,
                                           label=f"{title} · {row} · {col}"))
    return candidates[0] if len(candidates) == 1 else None


def rank(question, hits):
    # Promote an unambiguous grid match, never choose between competing files.
    for h in hits:
        focus = clean_count(question, h)
        if focus:
            h["focus"] = focus
    cells = [h for h in hits if h.get("focus", {}).get("kind") == "cell"]
    if len(cells) == 1 and not cross_document(question):
        hits.remove(cells[0])
        hits.insert(0, cells[0])
    else:
        for h in cells:
            h.pop("focus")
    return hits


def arithmetic(q, hits):
    if cross_document(q) or (re.search(r"\band\b", q, re.I) and
                             not re.search(r"\b(total|combined|difference)\b", q, re.I)):
        return None
    # Paired counts must be in one passage in exactly one document.
    keys = {h["document_id"] for h in hits if pdf_math.calculate(q, [h])}
    return pdf_math.calculate(q, hits) if len(keys) == 1 else None


DATE = r"(?:January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2}, \d{4}"


def timeline(text, tables):
    """Pair explicit full dates only within one passage, with an actual-start cue."""
    plans = re.findall(r"\b(?:planned|scheduled) to (?:start|activate|begin|launch)\b[^.]{0,110}?("+DATE+r")", text, re.I)
    if len(plans) != 1 or re.search(r"\b(?:never|not) (?:actually )?(?:started|launched|planned|scheduled)", text, re.I):
        return []
    planned = datetime.strptime(plans[0], "%B %d, %Y").date()
    rows = [(t["header"][1:], r[1:]) for t in tables for r in t["rows"]
            if re.fullmatch(r"first (?:recording|operation|service)|actual start", r[0], re.I)]
    if len(rows) == 1:
        cols, values = rows[0]
        if len(cols) != len(values) or len(set(re.findall(r"\b\d{4}\b", text))) != 1:
            return []
        actual = [(c, datetime.strptime(v+", "+str(planned.year), "%B %d, %Y").date())
                  for c, v in zip(cols, values)]
    elif not rows:
        found = re.findall(r"\b(?:first [^.]{1,65}? (?:carried [a-z]+|ran|operated)|actually started|began operations|launched) on ("+DATE+r")", text, re.I)
        if len(found) != 1:
            return []
        actual = [("Start", datetime.strptime(found[0], "%B %d, %Y").date())]
    else:
        return []
    return [(label, planned, d) for label, d in actual] if all(d >= planned for _, d in actual) else []


def schedule(q, hits):
    if not cross_document(q) or any(h.get("incomplete_group") for h in hits):
        return None
    delay = re.search(r"\bdays?\b", q, re.I) and re.search(r"delay|postpon", q, re.I)
    if re.search(r"\b(?:approval|publication|public|decision|review|completion|deadline|finish|end|budget)\b", q, re.I):
        return None
    if not delay and not (re.search(r"\bwhen\b", q, re.I) and
                          re.search(r"\b(?:begin|start|launch)\b", q, re.I) and
                          not re.search(r"planned|scheduled|public|publish", q, re.I)):
        return None
    result, seen = [], set()
    for i, h in enumerate(hits, 1):
        try:
            dates = timeline(h["text"], h.get("tables", []))
        except ValueError:
            return None
        if not dates:
            continue
        if h["document_id"] in seen:
            return None
        seen.add(h["document_id"])
        for label, start, end in dates:
            days = (end-start).days
            value = str(days) if delay else end.isoformat()
            desc = f"{start} → {end} ({days} days)" if delay else str(end)
            result.append(dict(source=i, label=label, value=value, description=desc))
    if len(seen) < 2 or len(seen) != len({h["document_id"] for h in hits}):
        return None
    return dict(fields=result, unit="days" if delay else "YYYY-MM-DD",
                answer=" · ".join(f"{hits[r['source']-1]['filename']} / {r['label']} {r['description']} [{r['source']}]" for r in result))


def opening_check(question, hits):
    """Only check a named opening with a unique, explicit plan and actual start."""
    match = re.fullmatch(
        r"did (.+?) (?:open|begin operations|start operations|launch|start) "
        r"on (?:time|(?:its |the )?(?:originally )?(?:planned|scheduled) date)[?.!]*",
        question.strip(), re.I)
    if not match or any(h.get("incomplete_group") for h in hits):
        return None
    name = match[1]
    if not re.fullmatch(r"[\w &'-]+", name):
        return None
    matches = []
    for i, h in enumerate(hits, 1):
        text = " ".join(h["text"].split())
        if not re.search(r"\b"+re.escape(name)+r"\s+(?:planned|scheduled) to (?:start|begin|launch)\b", text, re.I):
            continue
        try:
            pairs = timeline(text, h.get("tables", []))
        except ValueError:
            return None
        if len(pairs) != 1 or pairs[0][0] != "Start":
            return None
        _, plan, actual = pairs[0]
        # Require the actual start to refer to the same entity or its short name.
        subject = "(?:"+re.escape(name)+"|the "+re.escape(name.split()[-1])+")"
        if not re.search(r"(?:^|[.!?] )"+subject+r" (?:began operations|actually started|launched) on "+DATE, text, re.I):
            return None
        days = (actual-plan).days
        def pretty(d):
            return f"{d:%B} {d.day}, {d.year}"
        answer = (f"Yes. {name} began operations on {pretty(actual)}, as planned." if not days else
                  f"No. {name} began operations on {pretty(actual)}, {days} "
                  f"{'day' if days == 1 else 'days'} after the planned start of {pretty(plan)}.")
        matches.append(dict(source=i, kind="opening", planned=str(plan), actual=str(actual),
                            verdict="no" if days else "yes", answer=f"{answer} [{i}]"))
    return matches[0] if len(matches) == 1 else None
