import json, os, sys
import swarm as SW, testbed as T, bench_domain4 as B

if __name__ == "__main__":
    if __import__("os").path.exists("STOP"): raise SystemExit("STOP file present: not starting")
    nt, fams, seed = int(sys.argv[1]), sys.argv[2].split(","), int(sys.argv[3]); tasks = B.make(nt, seed); got = {}
    for fam in fams:
        s0 = T.spent()
        def one(t):
            mk = lambda p, tag, cap: T.call(fam, p, f"jp{fam}|{t['id']}{tag}", 0.4, cap)
            a = SW.judge_agent(t["q"], B.tools_for(t), mk, "jp")
            return sorted(SW.canon(x.get("tool"), x.get("args") or {}) for x in (a or []) if isinstance(x, dict))
        got[fam] = T.pmap(one, tasks, 4); T.save()
        print(f"{fam:9s} judge alone: exact {sum(g == t['truth'] for g, t in zip(got[fam], tasks))}/{nt}  usd/task {(T.spent()-s0)/nt:.4f}", flush=True)
    print("same WRONG answer on the same task (error correlation), pairs:")
    for i, a in enumerate(fams):
        for b in fams[i+1:]:
            both = sum(x == y and x != t["truth"] for x, y, t in zip(got[a], got[b], tasks)); anyw = sum((x != t["truth"]) or (y != t["truth"]) for x, y, t in zip(got[a], got[b], tasks))
            print(f"  {a}+{b}: identical wrong {both}, either wrong {anyw}")
