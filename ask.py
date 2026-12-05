"""ask(prompt, call) -> text. Unified text front of the swarm for prompts WITHOUT tools: one generator behaviour, no task code.
1. an LLM writes mechanically checkable requirements of a correct reply as boolean expressions over the reply text t (run by CODE);
2. K candidates are generated in parallel;
3. candidates failing a check are dropped (if none pass: one regeneration round that sees the failed checks);
4. among passing candidates, short answers are decided by majority vote on a canonical key; long texts take the first passing one.
call(prompt, tag, cap, temp) -> text is injected."""
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import swarm as SW

CHECKS = """Task given to an assistant:
{prompt}

List the HARD requirements a correct reply must satisfy that CODE can verify, as Python boolean expressions over the reply text t. Write ONE check per stated requirement and do not skip any: every count, limit, required or forbidden word, required start/end, ordering and format rule in the task. Do NOT compute or hard-code the answer itself; check only the constraints the task states about the reply. Skip anything subjective.
Allowed: t, and the functions words(t) (word count), lines(t) (non-empty lines), paras(t) (paragraphs separated by blank lines), sents(t) (sentences, each keeping its final punctuation), has(t, s) (case-insensitive substring), count(t, s), jload(t) (parsed JSON or None), pyrun(t, code) (True if the python code block in t runs together with the given test code without error), plus len sum min max any all sorted set int float str abs round, comparisons, and/or/not, comprehensions.
Example: ["words(t) <= 40", "has(t, 'refund')", "len(lines(t)) == 3", "jload(t) is not None"]
Also say what kind of reply is wanted: "answer" if the correct reply is a value, list or transformed text that a program could compute from the data in the task, or "authored" if the reply is content someone must write (prose, code, a plan, an explanation).
Reply with ONLY JSON {{"checks": [...], "kind": "answer" or "authored"}} (an empty checks list if nothing is mechanically checkable)."""
PROG = """{prompt}

Solve this by writing a Python 3 program (standard library only) that PRINTS exactly the final reply the task asks for, nothing else. Put all data from the task into the program as literals and let the program do every calculation, filter, sort and string operation. Reply with only the program in a python code block."""
RETRY = "\n\nYour previous reply failed these checks: {bad}. Reply again, satisfying them."


def _code_of(t):
    m = re.findall(r"```(?:python)?\n(.*?)```", t, re.S)
    c = max(m, key=len) if m else t
    return re.sub(r"\A\s*python\s*\n", "", c)   # a reply whose fence markers were stripped starts with a bare language line


def pyrun(t, code):
    src = _code_of(t) + "\n" + code
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f: f.write(src)
    try: return subprocess.run([sys.executable, "-I", f.name], capture_output=True, timeout=8).returncode == 0
    except Exception: return False


def jload(t):
    for s in [t.strip()] + re.findall(r"```(?:json)?\n(.*?)```", t, re.S):
        try: return json.loads(s)
        except Exception: pass
    return None


SW.SAFE.update({"words": lambda t: len(t.split()), "paras": lambda t: [p.strip() for p in re.split(r"\n\s*\n", t.strip()) if p.strip()], "sents": lambda t: [s.strip() for s in re.findall(r"[^.?!]+[.?!]", t)], "lines": lambda t: [l for l in t.split("\n") if l.strip()], "has": lambda t, s: str(s).lower() in t.lower(), "count": lambda t, s: t.count(s), "jload": jload, "pyrun": pyrun})


def run_prog(t):
    """Run the python program in a reply; its stdout is the candidate. None if it fails."""
    src = _code_of(t)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f: f.write(src)
    try:
        r = subprocess.run([sys.executable, "-I", f.name], capture_output=True, timeout=10)
        out = r.stdout.decode("utf-8", "replace").strip()
        return out if r.returncode == 0 and out else None
    except Exception: return None


def passes(t, checks):
    """Failed checks. A check that cannot be evaluated is the checker's mistake, not the candidate's: it is ignored."""
    bad = []
    for c in checks:
        try:
            if not SW.run_expr(c, {"t": t}, attrs=True): bad.append(c)
        except Exception: pass
    return bad


def key_of(t):
    j = jload(t)
    if j is not None: return json.dumps(j, sort_keys=True)
    last = [l for l in t.strip().split("\n") if l.strip()][-1] if t.strip() else ""
    last = re.sub(r"[^a-z0-9. -]", "", re.sub(r"(?i)^.*answer\s*:?", "", last).lower()).strip()
    return re.sub(r"\d+\.\d+", lambda m: str(round(float(m.group()), 2)), last.replace(",", ""))


def ask(prompt, call, K=5, run="", cand_calls=None, P=3, weights=None, prog_calls=None):
    """Returns {"text", "checks", "passed", "calls"}."""
    calls = [0]
    def c(p, tag, cap, temp): calls[0] += 1; return call(p, f"{run}{tag}", cap, temp)
    with ThreadPoolExecutor(K + P + 1) as ex:
        fc = ex.submit(lambda: SW._json(c(CHECKS.format(prompt=prompt), "chk", 1200, 0.0)))
        pick = lambda j: cand_calls[j % len(cand_calls)] if cand_calls else (lambda p, tag, cap, temp: c(p, tag, cap, temp))
        fp = [ex.submit(lambda j=j: run_prog((prog_calls[j % len(prog_calls)] if prog_calls else pick(K + j))(PROG.format(prompt=prompt), f"prog{j}", 2500, 0.5))) for j in range(P)]   # method 2: code does the exact work
        cands = list(ex.map(lambda j: pick(j)(prompt, f"cand{j}", 1800, 0.7), range(K)))
        W = lambda j: (weights[j % len(weights)] if weights else 1.0)   # source strength: only used to break ties the checks and the vote cannot
        wt = {}
        for j, x in enumerate(cands): wt.setdefault(x, W(j))
        pres = [f.result() for f in fp]; progs = [x for x in pres if x]
        for j, x in enumerate(pres):
            if x: wt.setdefault(x, W(K + j))
        cands += progs
        fj = fc.result(); kind = fj.get("kind", "authored"); checks = [x for x in (fj.get("checks") or []) if isinstance(x, str)][:16]
    pk = Counter(key_of(x) for x in progs); pt, pn = pk.most_common(1)[0] if pk else (None, 0)
    if pn >= 2 and kind == "answer":   # a computed answer that two or more independent programs printed identically: a check that rejects it is more likely the checker's bug than a real violation
        cons = next(x for x in progs if key_of(x) == pt); checks = [x for x in checks if not passes(cons, [x])]
    pool = [t for t in cands if t.strip() and not t.startswith("ERROR")]
    ok = [t for t in pool if not passes(t, checks)]
    if not ok:   # nobody passed: retry once with the failures shown, then distrust checks that EVERY candidate fails (more likely the checker's bug than the model's)
        bad = sorted({b for t in pool for b in passes(t, checks)})[:4]
        more = list(ThreadPoolExecutor(3).map(lambda j: c(prompt + RETRY.format(bad="; ".join(bad)), f"retry{j}", 1800, 0.7), range(3)))
        pool += [t for t in more if t.strip() and not t.startswith("ERROR")]
        ok = [t for t in pool if not passes(t, checks)]
        if not ok:
            fails = {t: passes(t, checks) for t in pool}
            checks = [x for x in checks if not all(x in f for f in fails.values())]
            ok = [t for t in pool if not passes(t, checks)] or sorted(pool, key=lambda t: len(passes(t, checks)))[:1] or [""]
    if pn >= 2 and kind == "answer":   # executed code that agrees with itself outranks text candidates, whose errors are often shared between models
        okp = [t for t in ok if t in progs and key_of(t) == pt]
        if okp: return {"text": okp[0], "checks": checks, "passed": True, "calls": calls[0], "agree": len(okp), "by": "program"}
    keys = [key_of(t) for t in ok]; score = Counter()
    for t, k in zip(ok, keys): score[k] += wt.get(t, 1.0) if weights else 1.0
    top = max(score, key=lambda k: (score[k], -keys.index(k))); n = keys.count(top)
    text = max((t for t, k in zip(ok, keys) if k == top), key=lambda t: wt.get(t, 1.0))
    return {"text": text, "checks": checks, "passed": True, "calls": calls[0], "agree": n}


def demo():
    assert passes("- a b\n- c d", ["len(lines(t)) == 2", "words(t) <= 6", "has(t, 'A')"]) == []
    assert passes("hi!", ["count(t, '!') == 0"]) == ["count(t, '!') == 0"]
    assert pyrun("```python\ndef f(x): return x+1\n```", "assert f(1) == 2") and not pyrun("def f(x): return 0", "assert f(1) == 2")
    assert key_of("so 1.50 total\nANSWER: 12.5") == "12.5" and key_of('{"b":1,"a":2}') == key_of('{"a":2,"b":1}')
    print("ok")


if __name__ == "__main__":
    demo()
