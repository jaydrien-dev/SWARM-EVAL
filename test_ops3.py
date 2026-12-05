import json, re
import bench_ops3 as O
import swarm as SW
import swarm as _sw; _sw.REVIEW_ON = False; _sw.JUDGE_ON = False


def plan(prompt):
    tids = json.loads(re.search(r"tickets: (\[.*?\])\.", prompt).group(1))
    amt = ("[round((sum(P[k]['price'] * q for k, q in o['items']) if t['reason'] == 'duplicate charge' else sum(P[k]['price'] * q for k, q in o['items'] if k in t['items'] and o['delivered_days_ago'] <= (14 if P[k]['cat'] == 'clearance' else 30)) * (1 if (t['reason'] in ('defective', 'duplicate charge') or c['tier'] == 'gold') else 0.9)), 2) for t, o, c in zip(s1, s2, s3)]").replace("P[", "s6[")
    return {"steps": [
        {"id": "s1", "map": json.dumps(tids), "tool": "get", "args": {"table": "tickets", "key": "=x"}},
        {"id": "s2", "map": "s1", "tool": "get", "args": {"table": "orders", "key": "=x['order']"}},
        {"id": "s3", "map": "s2", "tool": "get", "args": {"table": "customers", "key": "=x['cust']"}},
        {"id": "s4", "expr": "sorted(set(k for o in s2 for k, q in o['items']))"},
        {"id": "s5", "map": "s4", "tool": "get", "args": {"table": "catalog", "key": "=x"}},
        {"id": "s6", "expr": "{k: v for k, v in zip(s4, s5)}"},
        {"id": "s7", "expr": amt},
        {"id": "s8", "map": "s1", "when": "s7[i] > 0 and s7[i] <= 500", "tool": "issue_refund", "args": {"order": "=x['order']", "amount": "=s7[i]"}},
        {"id": "s9", "map": "s1", "when": "s7[i] > 500", "tool": "escalate", "args": {"ticket": "=" + json.dumps(tids) + "[i]", "reason": "manager approval"}},
        {"id": "s10", "map": "s1", "when": "s7[i] > 0 and s7[i] <= 500", "tool": "close_ticket", "args": {"ticket": "=" + json.dumps(tids) + "[i]", "status": "refunded"}},
        {"id": "s11", "map": "s1", "when": "s7[i] == 0", "tool": "close_ticket", "args": {"ticket": "=" + json.dumps(tids) + "[i]", "status": "rejected"}}]}


if __name__ == "__main__":
    for seed in (8001, 8002):
        ok = 0; ts = O.make(20, seed)
        for t in ts:
            o = SW.swarm_k(t["q"], O.tools_for(t), lambda p, tag, cap: json.dumps(plan(p)) if "You write an execution plan" in p else "{}", K=3)
            ok += sorted(SW.canon(n, a) for n, a, _ in o["performed"]) == t["truth"]
        print(f"seed {seed}: scripted-plan exact actions {ok}/20")
