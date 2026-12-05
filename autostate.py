"""Auto-built shared state + code verification: a model reads the task's rules ONCE and writes two small Python functions; code (not the model) then computes the state each agent sees and checks each agent's output."""
import json, os, re, subprocess, sys, tempfile
import testbed as T, llm
import exp_context2 as X
import random
FAM = os.environ.get("FAM", "a")
RULES_B = "Team rules: agents act in order and every agent's units must be strictly greater than the previous agent's units; any two consecutive agents' units must add up to an even number; no name may start with a vowel (A, E, I, O, U); all {n} names must be different words (ignore upper/lower case)."


def make_b(n, seed, N):
    rng, out = random.Random(seed), []
    while len(out) < n:
        rs = []
        for k in range(N):
            lo = 3 * k + rng.randint(0, 2) + 3; rs.append((lo, lo + rng.randint(3, 8)))
        ok = {u for u in range(rs[0][0], rs[0][1] + 1)}
        for k in range(1, N):
            ok = {u for u in range(rs[k][0], rs[k][1] + 1) if any(p < u and (p + u) % 2 == 0 for p in ok)}
            if not ok: break
        if ok: out.append({"id": len(out), "roles": rs, "budget": 0})
    return out


def score_b(t, hist, N):
    lo_hi = all(t["roles"][k][0] <= h["units"] <= t["roles"][k][1] for k, h in enumerate(hist))
    order = all(hist[k]["units"] > hist[k-1]["units"] and (hist[k]["units"] + hist[k-1]["units"]) % 2 == 0 for k in range(1, N))
    names = len({h["name"].lower() for h in hist}) == N and all(h["name"][:1].lower() not in "aeiou" for h in hist)
    return lo_hi, order, names


def head_of(t, N):
    r = (X.RULES.format(n=N, b=t["budget"]) if FAM == "a" else RULES_B.format(n=N))
    return r + " Roster of needs (agent: lo-hi): " + ", ".join(f"{j+1}: {a}-{b}" for j, (a, b) in enumerate(t["roles"])) + "."

GEN = """Several agents act one after another on a shared task. Below is the text every agent is given (shared rules, roster, plus the line each agent receives about itself).

{head}
Each agent replies with a JSON dict {{"units": int, "name": str, "why": str}}. Write Python (standard library only) defining exactly two functions:

def state(hist, k):
    # hist = list of the replies of agents 0..k-1 (dicts as above); k = 0-based index of the agent about to act.
    # Return ONE short plain-text line with the facts agent k needs that follow from the shared rules and hist
    # (what is already used, what is still available, what must still be reserved for others). Compute everything; do not tell the agent to compute.

def violations(hist):
    # hist = replies of agents 0..len(hist)-1. Return a list of short strings, one per shared rule or per-agent requirement that is already broken
    # (empty list if all is fine). Hard-code the numbers and roster from the text above.

Reply with only the code in one python block."""


def run(code, fn, args):
    h = "import json,sys\n" + code + "\nprint(json.dumps(" + fn + "(*json.loads(sys.stdin.read()))))"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f: f.write(h)
    try: r = subprocess.run([sys.executable, "-I", f.name], input=json.dumps(args), capture_output=True, text=True, timeout=8)
    except subprocess.TimeoutExpired: return None   # generated code looped: treated like a crash (no state / no verdict)
    return json.loads(r.stdout) if r.returncode == 0 else None


def build(head, tag, fam="deepseek"):
    for i in range(3):
        txt = T.call(fam, GEN.format(head=head), f"{tag}gen{i}", 0.3, 3000)
        m = re.findall(r"```(?:python)?\n(.*?)```", txt, re.S); code = re.sub(r"^\s*python\s*\n", "", m[0] if m else txt)
        try:
            fake = [{"units": 5, "name": "Alpha", "why": "x"}, {"units": 6, "name": "Bravo", "why": "y"}]
            if isinstance(run(code, "state", [fake, 2]), str) and isinstance(run(code, "violations", [fake]), list) and run(code, "state", [[], 0]) is not None: return code
        except Exception: pass
    return None


FIX = """

A previous version of your code was tried with real agents and they kept breaking the rules. Examples of the line state() gave an agent, and the rule violations that followed:
{ex}
Write improved functions. state() must make the binding constraints explicit for THIS agent: compute and state exactly which replies would be legal next (not just what has been used), taking every shared rule into account."""


def build_fix(head, tag, ex, fam="deepseek"):
    for i in range(3):
        txt = T.call(fam, GEN.format(head=head) + FIX.format(ex=ex), f"{tag}fix{i}", 0.3, 3000)
        m = re.findall("\x60\x60\x60(?:python)?\\n(.*?)\x60\x60\x60", txt, re.S); code = re.sub(r"^\s*python\s*\n", "", m[0] if m else txt)
        try:
            fake = [{"units": 5, "name": "Alpha", "why": "x"}, {"units": 6, "name": "Bravo", "why": "y"}]
            if isinstance(run(code, "state", [fake, 2]), str) and isinstance(run(code, "violations", [fake]), list) and run(code, "state", [[], 0]) is not None: return code
        except Exception: pass
    return None


def episode(t, N, model, tag, verify):
    head = head_of(t, N)
    code = build(head, tag)
    if code is None: return {"ok": False, "range": False, "budget": False, "letters": False, "tok": 0, "retries": 0, "nocode": True}
    hist, toks, retries, seen = play(t, N, model, tag, verify, code, head)
    nv = len(run(code, "violations", [hist]) or [])
    if nv and int(os.environ.get("ROUNDS", "1")) > 1 and seen:
        code2 = build_fix(head, tag, "\n".join(seen[:4]))
        if code2:
            h2, t2, r2, _ = play(t, N, model, tag + "R2", verify, code2, head); nv2 = len(run(code2, "violations", [h2]) or [])
            retries += r2; toks += t2
            if nv2 < nv: hist, code = h2, code2
    return score(t, N, hist, code, toks, retries)


def play(t, N, model, tag, verify, code, head):
    hist, toks, retries, seen = [], 0, 0, []
    for k in range(N):
        lo, hi = t["roles"][k]
        base = f"You are agent {k+1}. Your need is between {lo} and {hi} units. Reply with ONLY JSON: {{\"units\": int, \"name\": word, \"why\": one sentence}}."
        last = "Last agents:\n" + "\n".join(f"agent {j+1}: {json.dumps(h)}" for j, h in list(enumerate(hist))[-3:]) + "\n" if hist else ""
        st = run(code, "state", [hist, k]) or ""
        p = head + "\n" + last + "State: " + str(st) + "\n" + base; toks += len(p) // 4
        def ask(p, tg):
            d = llm.first_json(T.call(model, p, f"{tag}k{k}{tg}", 0.3, 1500)) or {}
            u = d.get("units"); return {"units": u if isinstance(u, int) else 0, "name": str(d.get("name") or "?"), "why": str(d.get("why", ""))[:200]}
        h = ask(p, "")
        if verify:
            for i in range(int(os.environ.get("MAXRETRY", "1"))):
                v = run(code, "violations", [hist + [h]]) or []
                if not v: break
                if i == 0: seen.append(f"state line: {st} | agent {k+1} replied {json.dumps(h)} -> {'; '.join(map(str, v))[:150]}")
                retries += 1; h = ask(p + f"\nYour previous reply {json.dumps(h)} broke: {'; '.join(map(str, v))[:300]}. Reply again with a corrected JSON.", "r" if i == 0 else f"r{i}")
        hist.append(h)
    return hist, toks, retries, seen


def score(t, N, hist, code, toks, retries):
    if FAM == "a":
        lo_hi = all(t["roles"][k][0] <= h["units"] <= t["roles"][k][1] for k, h in enumerate(hist)); budget = sum(h["units"] for h in hist) <= t["budget"]; letters = len({h["name"][0].upper() for h in hist}) == N
    else: lo_hi, budget, letters = score_b(t, hist, N)
    ok = lo_hi and budget and letters; flagged = bool(run(code, "violations", [hist]))
    return {"ok": ok, "range": lo_hi, "budget": budget, "letters": letters, "tok": toks / N, "retries": retries, "nocode": False, "flag_ok": ok and flagged, "miss": (not ok) and not flagged}


if __name__ == "__main__":
    N, model, nep, tag, verify = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5] == "1"
    ts = (X.make if FAM == "a" else make_b)(nep, int(os.environ.get("SEEDBASE", "8000" if FAM == "a" else "9000")) + N, N); s0 = T.spent()
    r = T.pmap(lambda t: episode(t, N, model, tag, verify), ts, 10); T.save(); k = sum(x["ok"] for x in r)
    print(f"FAM={FAM} N={N} {model} auto verify={verify} slack={os.environ.get('SLACK','15')} success {T.rate(k, nep)} range {sum(x['range'] for x in r)} budget {sum(x['budget'] for x in r)} letters {sum(x['letters'] for x in r)} tok/agent {round(sum(x['tok'] for x in r)/nep)} retries/ep {sum(x['retries'] for x in r)/nep:.1f} nocode {sum(x['nocode'] for x in r)} verifier-false-alarms {sum(x.get('flag_ok', 0) for x in r)} verifier-misses {sum(x.get('miss', 0) for x in r)} usd {round(T.spent()-s0,3)}")
