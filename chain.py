"""Generic chain of dependent steps: a model reads the shared rules ONCE and writes state()/violations() code; code builds each step's state line and checks each reply.
Tested scope: <= 15 steps (see STATE.md)."""
import json, os, re
import autostate as A, llm

MAX_TESTED = 15
GEN2 = """Several agents act one after another on a shared task. Below is the text every agent is given (shared rules plus each agent's own assignment).

{head}
Each agent replies with a JSON dict: {schema}. Write Python (standard library only) defining exactly two functions:

def state(hist, k):
    # hist = list of the replies of agents 0..k-1 (dicts as above); k = 0-based index of the agent about to act.
    # Return ONE short plain-text line with the facts agent k needs that follow from the shared rules and hist
    # (what is used, what is still available, what must still be reserved for others) and, explicitly, which replies would be legal next. Compute everything; do not tell the agent to compute.

def violations(hist):
    # hist = replies of agents 0..len(hist)-1. Return a list of short strings, one per shared rule or per-agent requirement that is already broken
    # (empty list if all is fine). Hard-code the numbers and assignments from the text above.

Reply with only the code in one python block."""
FIX2 = """

A previous version of your code was tried with real agents and they kept breaking the rules. Examples of the line state() gave an agent, and the violations that followed:
{ex}
Write improved functions: state() must make the binding constraints explicit for THIS agent."""


def _code(txt):
    m = re.findall("\x60\x60\x60(?:python)?\\n(.*?)\x60\x60\x60", txt, re.S)
    return re.sub(r"^\s*python\s*\n", "", m[0] if m else txt)


def build(coder, head, schema, tag, extra=""):
    for i in range(3):
        code = _code(coder(GEN2.format(head=head, schema=schema) + extra, f"{tag}gen{i}", 3000, 0.3))
        if isinstance(A.run(code, "state", [[], 0]), str) and isinstance(A.run(code, "violations", [[]]), list): return code
    return None


def play(call, code, head, steps, schema, tag, retries):
    hist, seen, nret = [], [], 0
    for k, step in enumerate(steps):
        last = ("Last agents:\n" + "\n".join(f"agent {j+1}: {json.dumps(h)}" for j, h in list(enumerate(hist))[-3:]) + "\n") if hist else ""
        st = A.run(code, "state", [hist, k]) or ""
        p = f"{head}\n{last}State: {st}\nYou are agent {k+1}. {step} Reply with ONLY JSON: {schema}"
        ask = lambda q, tg: llm.first_json(call(q, f"{tag}k{k}{tg}", 1500, 0.3)) or {}
        h = ask(p, "")
        for i in range(retries):
            v = A.run(code, "violations", [hist + [h]]) or []
            if not v: break
            if i == 0: seen.append(f"state line: {st} | agent {k+1} replied {json.dumps(h)} -> {'; '.join(map(str, v))[:150]}")
            nret += 1; h = ask(p + f"\nYour previous reply {json.dumps(h)} broke: {'; '.join(map(str, v))[:300]}. Reply again with a corrected JSON.", "r" if i == 0 else f"r{i}")
        hist.append(h)
    return hist, nret, seen


def run_chain(rules, steps, schema, models, tag="", retries=1, rounds=2):
    """models: {"call": agent model, "coder": model that writes the state/check code}. Returns replies, remaining violations (from the generated checker) and what was used."""
    head = rules + " Agents and their assignments: " + "; ".join(f"agent {i+1}: {s}" for i, s in enumerate(steps))
    coder = models.get("coder") or models["call"]; call = models["call"]
    code = build(coder, head, schema, tag)
    if code is None: return {"replies": [], "violations": ["no usable checker code"], "retries": 0, "scope_ok": len(steps) <= MAX_TESTED}
    hist, nret, seen = play(call, code, head, steps, schema, tag, retries); v = A.run(code, "violations", [hist]) or []
    if v and rounds > 1 and seen:
        c2 = build(coder, head, schema, tag + "fx", FIX2.format(ex="\n".join(seen[:4])))
        if c2:
            h2, n2, _ = play(call, c2, head, steps, schema, tag + "R2", retries); v2 = A.run(c2, "violations", [h2]) or []; nret += n2
            if len(v2) < len(v): hist, v = h2, v2
    return {"replies": hist, "violations": v, "retries": nret, "scope_ok": len(steps) <= MAX_TESTED}
