"""Runs the preregistered jobs ONE AT A TIME (never two benchmark processes), checks the OpenRouter balance before each, appends results to PLAN_RESULTS.md. Usage: python run_plan.py [--dry] [name ...]"""
import json, os, subprocess, sys, time, urllib.request
import llm
llm.load_env()
JUDGES_B = os.environ.get("JUDGES_B", "")   # set after the judge pilot, e.g. deepseek,gemma,luna
JOBS = [  # name, env, command, estimated usd
    ("pilot_judges", {}, "python bench_judges.py 20 deepseek,gemma,luna,ling31f,qwen 9904", 0.15),
    ("s1_audit_on_d4", {}, "python bench_domain4.py 20 rvon2 9903 swarm", 0.30),
    ("s1_audit_off_d4", {"REVIEW_OFF": "1"}, "python bench_domain4.py 20 rvoff2 9903 swarm", 0.25),
    ("s1_audit_on_d5", {}, "python bench_domain5.py 10 rvon5 9953 swarm", 0.45),
    ("s1_audit_off_d5", {"REVIEW_OFF": "1"}, "python bench_domain5.py 10 rvoff5 9953 swarm", 0.40),
    ("s2_judges_A_default", {}, "python bench_domain4.py 20 jdA 9905 swarm", 0.30),
    ("s2_judges_B_diverse", {"JUDGES": JUDGES_B or "ling31f,deepseek,gemma"}, "python bench_domain4.py 20 jdB 9905 swarm", 0.30),
    ("s3_reads_off_delay1", {"TOOL_DELAY": "1"}, "python bench_domain4.py 12 shoff 9906 swarm", 0.20),
    ("s3_reads_on_delay1", {"TOOL_DELAY": "1", "SHARE_READS": "1"}, "python bench_domain4.py 12 shon 9906 swarm", 0.18),
    ("s3b_reads_off", {"TOOL_DELAY": "1"}, "python bench_domain4.py 12 shoff2 9907 swarm", 0.25),
    ("s3b_reads_on", {"TOOL_DELAY": "1", "SHARE_READS": "1"}, "python bench_domain4.py 12 shon2 9907 swarm", 0.22),
    ("s4_sequential", {"TOOL_DELAY": "1"}, "python bench_domain5.py 8 pgoff 9954 swarm", 0.40),
    ("s4_parallel_groups", {"TOOL_DELAY": "1", "PARALLEL_GROUPS": "1"}, "python bench_domain5.py 8 pgon 9954 swarm", 0.40),
]
def balance():
    r = urllib.request.Request("https://openrouter.ai/api/v1/credits", headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]})
    d = json.load(urllib.request.urlopen(r, timeout=20))["data"]; return d["total_credits"] - d["total_usage"]
if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]; jobs = [j for j in JOBS if not args or j[0] in args]
    if "--dry" in sys.argv:
        for n, e, c, u in jobs: print(f"{n:22s} ~${u:.2f}  {e} {c}")
        print("total ~$%.2f" % sum(j[3] for j in jobs)); sys.exit()
    for n, e, c, u in jobs:
        b = balance()
        if b < u + 0.15: open("PLAN_RESULTS.md", "a").write(f"\nSTOPPED before {n}: balance {b:.2f} < needed {u + 0.15:.2f}\n"); print("stopped before", n, "balance", round(b, 2)); break
        t0 = time.time(); r = subprocess.run(c, shell=True, env={**os.environ, **e}, capture_output=True, text=True)
        out = "\n".join(l for l in (r.stdout + r.stderr).splitlines() if "Warning" not in l)[-1500:]
        open("PLAN_RESULTS.md", "a").write(f"\n### {n} ({time.time()-t0:.0f}s, env {e})\n{out}\n"); print("done", n)
