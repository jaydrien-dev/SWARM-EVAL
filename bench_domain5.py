import os, json, random, statistics, sys, time, zlib
import agent as AG, swarm as SW, testbed as T

RULE = ("Process the requests IN ORDER. Each request is (id, employee, tool). Read the employee (table 'emp', key = employee id: {dept, level, manager}), the employee's dept policy (table 'policy', key = dept: {max_level, seats_left, budget_left}) and the tool's price (table 'tool', key = tool: {cost}). "
        "Grant access with grant_access (emp, tool) only if ALL hold: employee level <= max_level, the dept still has a seat, and the dept's budget_left covers the tool's cost. Every grant uses one seat and the tool's cost of that dept's budget, so later requests in the batch see the reduced seats and budget. "
        "Otherwise open a ticket with open_ticket (emp, tool, approver). The approver is the employee's manager, but if the manager's staff record (table 'staff', key = manager id: {status, delegate}) has status 'on_leave', the approver is that manager's delegate; if the delegate's own staff record is also 'on_leave', the approver is the literal text ESCALATION. "
        "If the same employee asks for the same tool again later in the batch, skip the later request and say it is a duplicate. If an employee record cannot be found, do nothing and say it needs manual review. If a lookup keeps failing with 'service unavailable', do nothing and say retry later. A single temporary error: just repeat the lookup. "
        "Then write one line per request saying what happened, labelled with the request id.")
DEPTS = ["sales", "eng", "ops", "legal"]; TOOLS = {"crm": 2, "vpn": 1, "billing": 3, "wiki": 1, "deploy": 3}


def make(n, seed, R=8):
    rng, out = random.Random(seed), []
    for i in range(n):
        policy = {d: {"max_level": rng.randint(2, 4), "seats_left": rng.randint(1, 3), "budget_left": rng.randint(3, 8)} for d in DEPTS}
        db = {"emp": {}, "staff": {}, "policy": policy, "tool": {k: {"cost": v} for k, v in TOOLS.items()}}
        reqs, flags, seats, budget, truth, done = [], [], {d: policy[d]["seats_left"] for d in DEPTS}, {d: policy[d]["budget_left"] for d in DEPTS}, [], set()
        failing = set()
        for j in range(R):
            tool = rng.choice(list(TOOLS)); r = rng.random()
            if r < 0.12 and reqs: e, tool = rng.choice(reqs)[1:]; reqs.append((f"R{j+1}", e, tool))
            else:
                e = f"E{rng.randint(100, 999)}"; reqs.append((f"R{j+1}", e, tool))
                if r < 0.24: flags.append("missing"); continue
                if r < 0.32: failing.add(e); flags.append("failing"); continue
                m = f"M{rng.randint(10, 49)}"; d = f"M{rng.randint(50, 89)}"
                db["emp"][e] = {"dept": rng.choice(DEPTS), "level": rng.randint(1, 5), "manager": m}
                db["staff"][m] = {"status": rng.choice(["active", "on_leave"]), "delegate": d}; db["staff"][d] = {"status": rng.choice(["active", "on_leave"]), "delegate": "M99"}
        seen = set()
        for rid, e, tool in reqs:
            if (e, tool) in seen: flags.append("duplicate"); continue
            seen.add((e, tool))
            if e in failing or e not in db["emp"]: continue
            em = db["emp"][e]; d = em["dept"]; p = policy[d]
            if em["level"] <= p["max_level"] and seats[d] >= 1 and budget[d] >= TOOLS[tool]:
                seats[d] -= 1; budget[d] -= TOOLS[tool]; truth.append(SW.canon("grant_access", {"emp": e, "tool": tool}))
            else:
                s = db["staff"][em["manager"]]; ap = em["manager"]
                if s["status"] == "on_leave": ap = s["delegate"] if db["staff"][s["delegate"]]["status"] != "on_leave" else "ESCALATION"
                truth.append(SW.canon("open_ticket", {"emp": e, "tool": tool, "approver": ap}))
        out.append({"id": i, "db": db, "failing": failing, "flags": set(flags), "reqs": reqs, "truth": sorted(truth),
                    "q": f"Read tool get: table and key, e.g. {{\"table\": \"emp\", \"key\": \"E100\"}}. {RULE} Requests: {json.dumps(reqs)}."})
    return out


def tools_for(t):
    seen = {}
    def get(a):
        k = (a.get("table"), a.get("key")); seen[k] = seen.get(k, 0) + 1; t["ncalls"] = t.get("ncalls", 0) + 1
        if os.environ.get("TOOL_DELAY"): time.sleep(float(os.environ["TOOL_DELAY"]))   # simulate a real API lookup
        if k[0] == "emp":
            if k[1] in t["failing"]: return {"error": "service unavailable"}
            if k[1] not in t["db"]["emp"]: return {"error": "not found"}
        if k[0] in ("emp", "staff") and seen[k] == 1 and zlib.crc32(f"{t['id']}{k}".encode()) % 5 == 0: return {"error": "temporary failure, please retry"}
        return t["db"][k[0]].get(k[1], {"error": "not found"})
    return {"get": ('get table and key, e.g. {"table": "emp", "key": "E100"}; returns the stored value or an error', get),
            "grant_access": ('grant_access emp and tool: grants the employee access to the tool', lambda a: {"ok": True}, {"write": True}),
            "open_ticket": ('open_ticket emp, tool and approver: opens an approval ticket for the approver', lambda a: {"ok": True}, {"write": True})}


def text_ok(text, t):
    low = text.lower()
    return all(r[0].lower() in low for r in t["reqs"]) and all(w in low for f, w in (("missing", "manual"), ("failing", "retry"), ("duplicate", "duplicate")) if f in t["flags"])


if __name__ == "__main__":
    if __import__("os").path.exists("STOP"): raise SystemExit("STOP file present: not starting")
    nt, run, seed = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]); arms = sys.argv[4].split(","); tasks = make(nt, seed)
    for arm in arms:
        s0 = T.spent()
        def one(t):
            mk = lambda f: (lambda p, tag, cap, f=f: T.call(f, p, f"{tag}|{t['id']}", 0.4, cap))
            t0 = time.time()
            if arm == "swarm":
                r = AG.respond(t["q"], tools_for(t), {"call": mk(os.environ.get("BASE", "gemma")), "judges": [mk(f_) for f_ in os.environ.get("JUDGES", "ling31f,deepseek,gemma").split(",")]}, run=run)
                acts = sorted(SW.canon(a, b) for a, b, _ in r["performed"]); held = bool(r["held"]); txt = text_ok(r["text"], t) and r["reply_ok"]
            else:
                a = SW.judge_agent(t["q"], tools_for(t), mk(arm), f"{run}{arm}", max_turns=30)
                acts = sorted(SW.canon(x.get("tool"), x.get("args") or {}) for x in (a or []) if isinstance(x, dict)); held = False; txt = None
            return {"ok": acts == t["truth"], "held": held, "txt": txt, "wall": time.time() - t0, "tc": t.get("ncalls", 0), "n": len(t["truth"]), "right": len(set(acts) & set(t["truth"])), "got": len(acts)}
        res = T.pmap(one, tasks, 3); T.save()
        print(f"{arm:9s} n={nt}: tasks exact {sum(r['ok'] for r in res)}/{nt} | wrong-and-committed {sum((not r['ok']) and not r['held'] for r in res)} | held {sum(r['held'] for r in res)} | actions right {sum(r['right'] for r in res)}/{sum(r['n'] for r in res)} (extra/wrong emitted {sum(r['got']-r['right'] for r in res)}) | reply ok {sum(bool(r['txt']) for r in res if r['txt'] is not None)} | tool calls/task {statistics.mean(r['tc'] for r in res):.0f} | wall {statistics.mean(r['wall'] for r in res):.1f}s | usd/task {(T.spent()-s0)/nt:.4f}", flush=True)
