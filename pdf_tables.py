"""Read simple horizontal tables from positioned PDF text, keeping raw evidence."""
import json
import re

COUNT = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)")
VALUE = re.compile(r"(?:[-+$£€]?\d[\d,.]*%?|[A-Za-z]{3,12} \d{1,2}(?:, \d{4})?)")


def read_page(page):
    """Capture cell origins in page coordinates during the normal extraction pass."""
    parts = []

    def visit(text, cm, tm, font, size):
        if len(parts) > 5000 or not text.strip():
            return
        if cm[1] or cm[2] or tm[1] or tm[2] or "\n" in text.strip():
            parts.append(None)
            return
        x = cm[0]*tm[4] + cm[4]
        y = cm[3]*tm[5] + cm[5]
        parts.append((x, y, " ".join(text.split())))

    raw = page.extract_text(visitor_text=visit) or ""
    if len(parts) > 5000 or None in parts:
        return raw, []
    return raw, detect(parts)


def detect(parts):
    lines = []
    for x, y, text in sorted(parts, key=lambda p: -p[1]):
        if not lines or lines[-1][0] - y > 2:
            lines.append((y, []))
        lines[-1][1].append((x, text))
    for _, line in lines:
        line.sort()
    tables = []
    consumed = 0
    for i, (top, header) in enumerate(lines):
        if i < consumed or not 3 <= len(header) <= 10:
            continue
        names = [name for _, name in header]
        if (len(set(n.casefold() for n in names)) != len(names)
                or not all(len(n) <= 48 and n[0].isalpha() for n in names)
                or any(b[0]-a[0] < 20 for a,b in zip(header,header[1:]))):
            continue
        rows = []
        prev = top
        for y, line in lines[i+1:]:
            if prev-y > 50 or len(line) != len(header):
                break
            if any(abs(a[0]-b[0]) > 5 for a,b in zip(header,line)):
                break
            label, *values = [v for _,v in line]
            if not label[0].isalpha() or len(label)>64 or not all(VALUE.fullmatch(v) for v in values):
                break
            rows.append([label, *values])
            prev = y
        if len(rows) >= 2 and len({r[0].casefold() for r in rows}) == len(rows):
            consumed = i + 1 + len(rows)
            tables.append({"header":names, "rows":rows})
    return tables


def locate(tables, chunks):
    """Only bind a row to a passage containing the original cell sequence."""
    found = {}
    by_page = {}
    for idx, (number, body) in enumerate(chunks):
        by_page.setdefault(number, []).append((idx, " " + body + " "))
    for page, grids in tables.items():
        for grid in grids:
            for idx, body in by_page.get(page, []):
                rows = [r for r in grid["rows"] if " " + " ".join(r) + " " in body]
                if rows:
                    found.setdefault(idx, []).append(dict(header=grid["header"], rows=rows))
    return found


def context(hit):
    lines = []
    for table in hit.get("tables", []):
        title, *cols = table["header"]
        for row, *values in table["rows"]:
            pairs = "; ".join(f"{col} = {v}" for col,v in zip(cols,values))
            lines.append(f"{title} | {row} | {pairs}")
    return "\n".join(lines)


def terms(s):
    return {w[:-1] if len(w)>3 and not w.endswith(("us","ss")) and w.endswith("s") else w
            for w in re.findall(r"\w+", s.casefold())}


def cell_focus(question, indexed):
    """Require an unambiguous count query. Leave calculations to the existing path."""
    q = question.casefold().strip(" ?.").split()
    if q[:2] != ["how", "many"]:
        return {}
    words = terms(" ".join(q[2:])) - set("were are was remain remained did in at for the of on there".split())
    if not words or words & set("more fewer than total combined difference each both per".split()):
        return {}
    matches = {}
    for idx, tables in indexed.items():
        for table in tables:
            title, *cols = table["header"]
            for row, *values in table["rows"]:
                for col, value in zip(cols,values):
                    if not COUNT.fullmatch(value) or not terms(col) <= words:
                        continue
                    rest = words - terms(col)
                    if not rest & terms(row) or rest - terms(row) - terms(title):
                        continue
                    label = f"{title} · {row} · {col}"
                    matches[idx, label, value] = {"label":label, "quote":value,
                        "kind":"cell", "column":col, "row":row}
    if len({(label, value) for _,label,value in matches}) != 1:
        return {}
    return {i: focus for (i,_,_),focus in matches.items()}


def check_cell(raw, hits, automatic=False):
    """Check type, citation and cell separately. Return only the model's own value."""
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate field")
        return obj

    try:
        data = json.loads(raw, object_pairs_hook=unique)
    except (ValueError, TypeError, RecursionError):
        return "invalid_format", None
    fields = {"answer"} if automatic else {"answer", "source"}
    if not isinstance(data, dict) or set(data) != fields:
        return "invalid_format", None
    value = data["answer"]
    # Search promotes the unique matched cell to the first hit. Its citation
    # is a passage index, independent of the PDF page number.
    if automatic and type(value) is int and value == -1:
        return "model_abstained", None
    focus = hits[0]["focus"]
    if automatic:
        # Recheck the row, column and cell against the grid before crediting a source.
        source = next((i for i, hit in enumerate(hits, 1)
                       if hit.get("focus") == focus and any(
                           row[0] == focus["row"] and col == focus["column"]
                           and cell == focus["quote"]
                           for table in hit.get("tables", [])
                           for row in table["rows"]
                           for col, cell in zip(table["header"][1:], row[1:]))), None)
        if source is None:
            return "wrong_table_source", None
    else:
        source = data["source"]
    if type(value) is not int or value < 0 or type(source) is not int:
        return "invalid_format", None
    if not 0 <= source <= len(hits):
        return "invalid_source_id", None
    if source == 0:
        return ("model_abstained" if value == 0 else "invalid_source_id"), None
    if hits[source-1].get("focus") != focus:
        return "wrong_table_source", None
    if value != int(focus["quote"].replace(",", "")):
        return "wrong_cell_value", None
    return None, f"{value} [{source}]"
