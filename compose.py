"""compose: write text from VERIFIED facts with a code gate, so a cheap model cannot invent, corrupt or misattribute a fact. One model call; a failed gate costs one more call with the reason.
records = list of lists of strings: each inner list is the tokens that BELONG TOGETHER (one tool result / log line / row). required = strings that must appear. allowed = all text the writer may take numbers from.
Gate (pure code, no model): (1) every required string appears (case-insensitive; a money value also matches without the $ or the comma); (2) every number/id/money token in the text appears EXACTLY in allowed
(catches a corrupted digit or an invented value); (3) binding: an id and an amount that belong to DIFFERENT records may not sit in the same clause (no , ; : or conjunction between, within 5 words) - the invented-link error."""
import re

ID = re.compile(r"\b[A-Z]{2,5}-\d+\b|\bTRK\d+X\d+\b")
MONEY = re.compile(r"\$\d[\d,]*(?:\.\d+)?")
NUM = re.compile(r"\d[\d,]*\.?\d*")
CONJ = {"and", "while", "then", "but", "whereas", "after", "before", "followed", "also", "whereby"}


def _norm(s): return s.replace(",", "").rstrip(".").lower()


def present(v, t):
    t = t.lower()
    return any(c.lower() in t for c in {v, v.replace("$", ""), v.replace(",", ""), v.replace("$", "").replace(",", "")})


def gate(text, required, records, allowed, window=5):
    """Returns a list of problem strings; empty = pass."""
    bad, t = [], text.strip()
    for v in required:
        if not present(v, t): bad.append(f"missing required value {v!r}")
    allow = {_norm(x) for x in NUM.findall(allowed)} | {_norm(x) for x in ID.findall(allowed)} | set(map(str, range(0, 11)))
    for tok in set(ID.findall(t)) | set(MONEY.findall(t)) | set(NUM.findall(t)):
        if _norm(tok) not in allow and _norm(tok.lstrip("$")) not in allow: bad.append(f"value {tok!r} is not in the facts")
    where = {}
    for ri, rec in enumerate(records):
        for tok in rec:
            for m in ID.finditer(tok): where.setdefault(m.group(), set()).add(ri)
            for m in MONEY.finditer(tok): where.setdefault(m.group(), set()).add(ri)
    spans = [(m.start(), m.end(), m.group(), "id") for m in ID.finditer(t)] + [(m.start(), m.end(), m.group(), "money") for m in MONEY.finditer(t)]
    spans.sort()
    for i, a in enumerate(spans):
        for b in spans[i + 1:]:
            if a[3] == b[3]: continue
            between = t[a[1]:b[0]]
            if re.search(r"[,;:.!?]", between) or len(between.split()) > window or any(w.strip(",;:.").lower() in CONJ for w in between.split()): continue
            ra, rb = where.get(a[2], set()), where.get(b[2], set())
            if ra and rb and not (ra & rb): bad.append(f"{a[2]} and {b[2]} are from different records but are linked in one clause")
    return bad


def compose(prompt, required, records, allowed, call, tag="c", tries=3):
    """call(prompt, tag, cap) -> text. Returns {text, ok, tries, problems}."""
    p, problems = prompt, []
    for k in range(tries):
        text = call(p, f"{tag}{k}", 3000).strip()
        problems = gate(text, required, records, allowed)
        if not problems: return {"text": text, "ok": True, "tries": k + 1, "problems": []}
        p = prompt + "\nYour previous text was rejected: " + "; ".join(problems[:3]) + ". Rewrite it using only the facts, copying every number and id exactly, and do not link an invoice id to an amount unless the log line does."
    return {"text": text, "ok": False, "tries": tries, "problems": problems}


def demo():
    recs = [["INV-1541", "paid"], ["$4,547.18"], ["Elena (Kyoto)"]]
    allowed = "update invoice INV-1541 -> paid; calc subtotal -> $4,547.18; get Elena (Kyoto)"
    ok = "Invoice INV-1541 was set to paid, and a subtotal of $4,547.18 was calculated. Elena (Kyoto) was retrieved."
    assert gate(ok, ["INV-1541", "$4,547.18"], recs, allowed) == []
    assert gate("The subtotal for invoice INV-1541 was calculated at $4,547.18.", ["INV-1541"], recs, allowed)           # invented link
    assert gate("Invoice INV-1541 was paid and the subtotal was $4,547.19.", ["INV-1541"], recs, allowed)                # corrupted digit
    assert gate("Invoice INV-1541 was set to paid.", ["$4,547.18"], recs, allowed)                                       # missing
    print("ok")


if __name__ == "__main__":
    demo()
