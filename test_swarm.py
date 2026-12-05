import json
import re

import bench_ops2 as O
import bench_swarm as B
import swarm as SW
import swarm as _sw; _sw.REVIEW_ON = False; _sw.JUDGE_ON = False


def good_plan(prompt, bug=False):
    oid = re.search(r"order (O\d+)", prompt).group(1); free = re.search(r"free if after_discount >= (\d+)", prompt).group(1)
    price = "prise" if bug else "price"
    return {"steps": [
        {"id": "s1", "tool": "get", "args": {"table": "orders", "key": oid}},
        {"id": "s2", "tool": "get", "args": {"table": "customers", "key": "=s1['cust']"}},
        {"id": "s3", "map": "s1['items']", "tool": "get", "args": {"table": "catalog", "key": "=x[0]"}},
        {"id": "s4", "map": "s3", "tool": "get", "args": {"table": "bulk", "key": "=x['cat']"}},
        {"id": "s5", "tool": "get", "args": {"table": "discounts", "key": "=s2['tier']"}},
        {"id": "s6", "tool": "get", "args": {"table": "tax", "key": "=s2['region']"}},
        {"id": "s7", "tool": "get", "args": {"table": "shipping", "key": "=s2['region']"}},
        {"id": "s8", "expr": f"[c['{price}'] * i[1] * (1 - b['pct'] / 100) if i[1] >= b['min'] else c['price'] * i[1] for i, c, b in zip(s1['items'], s3, s4)]"},
        {"id": "s9", "expr": "sum(s8) - sum(l for l, c in zip(s8, s3) if c['cat'] != 'clearance') * s5 / 100"},
        {"id": "s10", "expr": f"round(s9 + s9 * s6 / 100 + (0 if s9 >= {free} else s7), 2)"}]}


def fake(first_bug):
    def call(p, tag, cap):
        if "You write an execution plan" in p: return json.dumps(good_plan(p, bug=first_bug and "failed when run" not in p))
        return "{}"
    return call


if __name__ == "__main__":
    for seed in (6001, 6002):
        tasks = O.make(20, seed)
        for bug in (False, True):
            ok = reps = 0
            for t in tasks:
                o = SW.swarm(t["q"], B.tools_for(t), fake(bug), run="t")
                ok += o["ok"] and abs(float(o["text"]) - t["truth"]) < 0.01; reps += o["calls"]
            print(f"seed {seed} first_plan_buggy={bug}: correct {ok}/20, planner calls/task {reps / 20:.1f}")
    t = O.make(1, 6002)[0]
    k = SW.swarm_k(t["q"], B.tools_for(t), fake(False), K=3)
    print("swarm_k committed", k["committed"], k["text"], "truth", t["truth"])
