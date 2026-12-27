"""Conservative arithmetic for paired, labelled PDF counts. No expression evaluation."""
from decimal import Decimal, ROUND_HALF_UP
import json
import re

_UNIT = r"(?P<unit>[a-z][a-z-]*)"
_LABEL = r"[a-z][a-z0-9-]*"
_A, _B = rf"(?P<a>{_LABEL})", rf"(?P<b>{_LABEL})"
_PATTERNS = (
    ("direction", rf"how many (?P<direction>more|fewer) {_UNIT} (?:(?:were recorded|were logged|occurred|were there) )?(?:in|for|at) {_A} than (?:(?:in|for|at) )?{_B}"),
    ("total", rf"(?:how many|what was the total number of) {_UNIT} (?:(?:were recorded|were logged|occurred|were there) )?(?:in|for|at) {_A} and {_B}(?: combined| in total)?"),
    ("difference", rf"what (?:was|is) the difference in {_UNIT} between {_A} and {_B}"),
    ("percent", rf"what was the (?:percentage|percent) change in {_UNIT} from {_A} to {_B}"),
)
_NUMBER = r"(?:[0-9]{1,3}(?:,[0-9]{3}){1,5}|[0-9]{1,15})"


def calculate(question, hits):
    if not hits or "page" not in hits[0] or hits[0].get("focus"):
        return None
    q = " ".join(question.lower().split()).rstrip("?.")
    for op, pattern in _PATTERNS:
        match = re.fullmatch(pattern, q)
        if match:
            break
    else:
        return None
    unit, a, b = match.group("unit", "a", "b")
    if a == b:
        return None
    # Require the same unit and two distinct labels in one coordinated statement.
    # Never pair unrelated numbers from separate sections or from the question.
    label = rf"({re.escape(a)}|{re.escape(b)})"
    pair = re.compile(
        rf"(?<![\w.,$%+/-])({_NUMBER}) {re.escape(unit)} (?:in|at|for) {label},? "
        rf"(?:and|versus|vs\.?) ({_NUMBER}) (?:{re.escape(unit)} )?(?:in|at|for) {label}"
        rf"(?=[.!?;](?:\s|$)|$)", re.I)
    candidates = {}
    for i, hit in enumerate(hits, 1):
        text = " ".join(hit["text"].split())
        for m in pair.finditer(text):
            prefix = re.split(r"[.!?;] ", text[:m.start()])[-1]
            if re.search(r"\b(?:not|about|around|roughly|nearly|approximately|estimated|expected|forecast|projected|planned|over|under|least|than)\b", prefix, re.I):
                continue
            x, first, y, second = m.groups()
            if first.lower() == second.lower():
                continue
            values = {first.lower(): int(x.replace(",", "")), second.lower(): int(y.replace(",", ""))}
            candidates.setdefault((values[a], values[b]), (i, m.group()))
    if len(candidates) != 1:
        return None
    (left, right), (source, quote) = candidates.popitem()
    a, b = a.title(), b.title()
    if op == "percent":
        if not left:
            return None
        change = (Decimal(right-left)*100/left).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        value = format(change or Decimal(0), "f").rstrip("0").rstrip(".") or "0"
        result = value + "%"
        formula = f"({right:,} − {left:,}) ÷ {left:,} × 100"
        caption = f"Percentage change in {unit} from {a} to {b}"
    elif op == "total":
        result = str(left + right)
        formula = f"{left:,} + {right:,}"
        caption = f"Total {unit} across {a} and {b}"
    else:
        if op == "direction" and left != right:
            if (left > right) != (match["direction"] == "more"):
                return None
        result = str(abs(left-right))
        formula = f"{max(left,right):,} − {min(left,right):,}"
        caption = f"Difference in {unit} between {a} and {b}"
    return dict(source=source, result=result, quote=quote,
                answer=f"{caption}: {formula} = {result} [{source}].")


def check_response(raw, calc, count, automatic=False):
    """Validate a structured model response without evaluating model text."""
    def unique(pairs):
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError("Duplicate JSON field")
        return data

    try:
        data = json.loads(raw, parse_float=Decimal, object_pairs_hook=unique)
    except (ValueError, TypeError, RecursionError, ArithmeticError):
        return "invalid_format"
    fields = {"result"} if automatic else {"source", "result"}
    if not isinstance(data, dict) or set(data) != fields:
        return "invalid_format"
    result = data["result"]
    if automatic and result is None:
        return "model_abstained"
    source = calc["source"] if automatic else data["source"]
    if type(source) is not int or not 0 <= source <= count:
        return "invalid_source_id"
    if source == 0:
        return "invalid_source_id" if automatic else "model_abstained"
    if source != calc["source"]:
        return "citation_mismatch"
    if type(result) not in (int, Decimal):
        return "invalid_format"
    if result != Decimal(calc["result"].rstrip("%")):
        return "wrong_number"
    return None
