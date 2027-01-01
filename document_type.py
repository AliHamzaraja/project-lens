"""Local English document labels. Only the extracted text contributes."""
import re

# A heading or identifier plus independent supporting cues.
RULES = {
    "Invoice": (r"invoice", r"amount due|balance due|total due", r"due date|payment is due|payment due",
                r"bill to|invoice date|payment terms"),
    "Receipt": (r"receipt", r"amount paid|paid in full|payment received|cash tendered",
                r"transaction (?:id|number|no)|change due|card ending", r"subtotal|sales tax|thank you for your purchase"),
    "Order": (r"(?:purchase|equipment|sales|work) order|order (?:confirmation|number|no|#?\s*\d+)",
              r"ordered|quantity|qty", r"ship to|shipping address|delivery date", r"unit price|supplier|vendor"),
    "Report": (r"report|audit findings", r"executive summary|findings|recommendations",
               r"methodology|conclusions?|decision record|risk assessment", r"opening schedule|reporting period|observations"),
    "Contract": (r"contract|agreement", r"effective date|entered into", r"parties|governing law",
                 r"termination|signatures?|obligations"),
}


def classify(chunks):
    head = " ".join(text for _, text in chunks[:4]).lower()[:3000]
    scores = {}
    for label, (anchor, *signals) in RULES.items():
        match = re.search(r"\b(?:" + anchor + r")\b", head)
        if not match:
            continue
        support = sum(bool(re.search(r"\b(?:" + pattern + r")\b", head)) for pattern in signals)
        if support:
            scores[label] = support + int(match.start() < 100)
    if scores:
        best = max(scores.values())
        winners = [label for label, score in scores.items() if score == best]
        if len(winners) == 1:
            return winners[0]
    return "Other"
