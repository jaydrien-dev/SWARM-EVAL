import os, json, random, re, statistics, sys, time, zlib
import agent as AG, swarm as SW, testbed as T

RULE = ("For each request (id, employee, tool): look up the employee (table 'emp', key = employee id), which gives {dept, level, manager}, and the policy of the employee's dept (table 'policy', key = dept), which gives {max_level, seats_left}. "
        "If the employee's level is at most max_level AND seats_left is at least 1, grant access with grant_access (emp, tool). Otherwise open a ticket for approval with open_ticket (emp, tool, approver), where approver is the employee's manager, EXCEPT that if the manager's staff record (table 'staff', key = manager id, gives {status, delegate}) shows status 'on_leave', the approver is that manager's delegate. "
        "If the employee record cannot be found (the lookup says not found), do nothing for that request and say it needs manual review. A lookup may occasionally fail with a temporary error; just repeat it. "
        "Each request is independent of the others. Then write one line per request saying what happened, labelled with the request id.")
DEPTS = ["sales", "eng", "ops", "legal"]; TOOLS = ["crm", "vpn", "billing", "wiki", "deploy"]


def make(n, seed):
    rng, out = random.Random(seed), []
    for i in range(n):
        db = {"emp": {}, "staff": {}, "policy": {d: {"max_level": rng.randint(1, 4), "seats_left": rng.randint(0, 3)} for d in DEPTS}}
        reqs, truth, missing = [], [], []
        for j in range(4):
            e = f"E{rng.randint(100, 999)}"; tool = rng.choice(TOOLS); reqs.append((f"R{j+1}", e, tool))
            if rng.random() < 0.2: missing.append(f"R{j+1}"); continue
            m = f"M{rng.randint(10, 99)}"; db["emp"][e] = {"dept": rng.choice(DEPTS), "level": rng.randint(1, 5), "manager": m}
            db["staff"][m] = {"status": rng.choice(["active", "active", "on_leave"]), "delegate": f"M{rng.randint(10, 99)}"}
            em, p = db["emp"][e], db["policy"][db["emp"][e]["dept"]]
            if em["level"] <= p["max_level"] and p["seats_left"] >= 1: truth.append(SW.canon("grant_access", {"emp": e, "tool": tool}))
            else:
                s = db["staff"][m]; truth.append(SW.canon("open_ticket", {"emp": e, "tool": tool, "approver": s["delegate"] if s["status"] == "on_leave" else m}))
        out.append({"id": i, "db": db, "q": f"Read tool get: table and key, e.g. {{\"table\": \"emp\", \"key\": \"E100\"}}. {RULE} Requests: {json.dumps(reqs)}.", "truth": sorted(truth), "reqs": reqs, "missing": missing})
    return out


def tools_for(t):
    seen = {}
    def get(a):
        k = (a.get("table"), a.get("key")); seen[k] = seen.get(k, 0) + 1; t["ncalls"] = t.get("ncalls", 0) + 1
        if os.environ.get("TOOL_DELAY"): time.sleep(float(os.environ["TOOL_DELAY"]))   # simulate a real API lookup
        if k[0] == "emp" and k[1] not in t["db"]["emp"]: return {"error": "not found"}
        if k[0] in ("emp", "staff") and seen[k] == 1 and zlib.crc32(f"{t['id']}{k}".encode()) % 4 == 0: return {"error": "temporary failure, please retry"}
        return t["db"][k[0]][k[1]]
    return {"get": ('get table and key, e.g. {"table": "emp", "key": "E100"}; returns the stored value or an error', get),
            "grant_access": ('grant_access emp and tool: grants the employee access to the tool', lambda a: {"ok": True}, {"write": True}),
            "open_ticket": ('open_ticket emp, tool and approver: opens an approval ticket for the approver', lambda a: {"ok": True}, {"write": True})}


def text_ok(text, t): return all(r[0].lower() in text.lower() for r in t["reqs"]) and (not t["missing"] or "manual" in text.lower())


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
                a = SW.judge_agent(t["q"], tools_for(t), mk(arm), f"{run}{arm}")   # one agent with the same tools, no swarm
                acts = sorted(SW.canon(x.get("tool"), x.get("args") or {}) for x in (a or []) if isinstance(x, dict)); held = False; txt = None
            return {"ok": acts == t["truth"], "held": held, "txt": txt, "wall": time.time() - t0, "tc": t.get("ncalls", 0)}
        res = T.pmap(one, tasks, 4); T.save()
        wrong = sum((not r["ok"]) and not r["held"] for r in res)
        print(f"{arm:9s} n={nt}: actions exact {sum(r['ok'] for r in res)}/{nt} | wrong-and-committed {wrong} | held {sum(r['held'] for r in res)} | reply ok {sum(bool(r['txt']) for r in res if r['txt'] is not None)} | tool calls/task {statistics.mean(r['tc'] for r in res):.0f} | wall {statistics.mean(r['wall'] for r in res):.1f}s | usd/task {(T.spent()-s0)/nt:.4f}", flush=True)
