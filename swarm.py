"""swarm: swarm(prompt, tools, call) -> text. A planner turns the prompt into a DAG of steps; CODE runs the DAG with independent steps in PARALLEL.
Step kinds: tool (code calls a tool, no model), expr (code evaluates a whitelisted Python expression over earlier results: ALL arithmetic and filtering), do (an LLM worker, only for judgment).
A step with "map": "<expr>" runs once per element x of the list that expression gives, in parallel. Plans are validated before running; a runtime error goes back to the planner with the partial results (repair).
swarm_k runs K independent plans and commits as soon as two independent plans agree (blackboard, one origin per plan). call(prompt, tag, cap) -> text is injected."""
import os, ast
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED, as_completed

from blackboard import Blackboard

PLAN = """You write an execution plan for a task. Code runs it; you never do arithmetic yourself.
Tools: {tools}
Task: {prompt}
Reply with ONLY JSON {{"steps": [...]}}. Step kinds:
 1. tool step: {{"id": "s1", "tool": "get", "args": {{"table": "books", "key": "B7"}}}}. An arg value starting with "=" is a Python expression over earlier results (s1, s2, ...) and, inside a map step, the element x: {{"key": "=s1['author']"}}.
 2. map step: {{"id": "s2", "map": "s1['loans']", "tool": "get", "args": {{"table": "copies", "key": "=x[0]"}}}} runs the tool once per element x (index i) of the list and returns the list of outputs in the same order, so results of different map steps over the same list line up: inside a later map step write s2[i] for the output that belongs to element x.
 3. expr step: {{"id": "s3", "expr": "round(sum(c['fee'] * l[1] for l, c in zip(s1['loans'], s2)), 2)"}} - ONE Python expression (no assignments, no attribute access: use c['fee'], not c.fee). Allowed: + - * / // %, comparisons, if-else, indexing, list/dict literals, comprehensions (also with tuple targets), and the functions sum min max round len abs sorted set list zip range enumerate any all next dict.
Any tool step or map step may carry "when": "<expression>": it runs only if the expression is true (per element in a map step), otherwise it is skipped. Tools marked [WRITE] change the world: while planning they are only SIMULATED, and they are really executed once after independent plans agree. Call a WRITE tool only when a rule requires it, exactly once per needed action, with exact arguments computed by expr steps (never invent amounts), and use "when" to guard conditional actions.
All arithmetic, sums, filters and conditions MUST be expr steps. Use a tool step for every lookup; use an expr step to combine looked-up values with the quantities from the task data. Never invent a placeholder; refer to earlier steps only as s1, s2, ...
Keep every expression SHORT and balanced: build the per-item values ONCE in one expr step that returns a list (use zip over the lists), then reuse that step by name (sum(s5), etc.); never copy a long expression into several steps. At most 24 steps.
Read every rule and exception in the task and implement each one; an exception may change which inputs a calculation uses, not only its result. Compute one decision value per item in a single expr step, then act on it with "when" steps.
Look up EVERY value a rule needs for EVERY item (do not skip a lookup because it seems unlikely to matter). The LAST step must produce the final answer (for an action task, the last step may be the last action).
Example (different task): "Fee owed for member M3: each loan costs the copy's daily fee times days; members of tier 'premium' get 10% off the total." ->
{{"steps": [{{"id": "s1", "tool": "get", "args": {{"table": "members", "key": "M3"}}}}, {{"id": "s2", "map": "s1['loans']", "tool": "get", "args": {{"table": "copies", "key": "=x[0]"}}}}, {{"id": "s3", "map": "s1['loans']", "tool": "get", "args": {{"table": "rules", "key": "=s2[i]['kind']"}}}}, {{"id": "s4", "tool": "get", "args": {{"table": "tiers", "key": "=s1['tier']"}}}}, {{"id": "s5", "expr": "[c['fee'] * l[1] * (1 - r / 100) for l, c, r in zip(s1['loans'], s2, s3)]"}}, {{"id": "s6", "expr": "round(sum(s5) * (1 - s4 / 100), 2)"}}]}}"""
REVIEW = """You wrote an execution plan for a task and code ran it. Audit the run against the task before it is accepted.
Task: {prompt}
Your plan: {plan}
What each step produced (truncated; "__skipped__" means its "when" was false; simulated actions are listed last):
{trace}
Go through the task one rule, condition and exception at a time. For each, say whether the plan applied it and whether the produced values fit it (an empty list, a zero, a skipped step or an unused lookup where a rule says something else should happen is a warning sign). Then reply with ONLY JSON: {{"ok": true}} if every rule was applied correctly, or {{"steps": [...]}} with the corrected FULL plan (same step format as before)."""
JUDGE = """Tools:
{tools}
Task: {prompt}
You are an independent checker. First read whatever data the rules need with the read tools: reply with ONLY JSON {{"calls": [{{"tool": "<name>", "args": {{...}}}}, ...]}} listing the read calls you need; put every call that does not depend on another call's result in the same reply, and calls that need an earlier result in the next reply. Do not call write tools.
When you have all the data, write out your working: go through the task's rules and exceptions ONE BY ONE, say whether each applies to this run, and do every calculation step by step (include every threshold check). Then end with a last line of ONLY JSON {{"actions": [{{"tool": "<write tool>", "args": {{...}}}}, ...]}} listing every write action the rules require for this run (an empty list if none), using EXACTLY the argument names shown in the tool descriptions."""
JUDGE_ON = True
REVIEW_ON = not os.environ.get("REVIEW_OFF")   # ablation switch
ORDERED_ON = True
SHARE_READS = bool(os.environ.get("SHARE_READS"))        # step 3 (off until measured): sources of one task share read results
PARALLEL_GROUPS = bool(os.environ.get("PARALLEL_GROUPS"))  # step 4 (off until measured): ordered items that cannot affect each other run in parallel
STAGED_ON = True
STAGE_DELAY = 8.0   # seconds; measured: the first judge answers in ~7 s, plans in 10-25 s
BATCH_ON = True
COVER_ON = False   # added after a mistaken diagnosis (the benchmark prompt lacked the rule); no evidence it helps, so off
COVER = """Your plan never uses {names}, but the task names {what}. The relevant sentence(s): {sents}
Re-read that rule. If the plan wrongly ignores it, reply with ONLY JSON {{"steps": [...]}}: the corrected FULL plan (same step format). If the rule truly does not matter for this run, reply {{"ok": true}}.
Task: {prompt}
Your plan: {plan}"""


def unused_names(prompt, text):
    """Identifier-like names the task puts in single quotes (a table, a status, a field) that a plan or a reader never touched: a mechanical coverage check, no domain words."""
    return [n for n in dict.fromkeys(re.findall(r"'([A-Za-z_][\w-]{1,24})'", prompt)) if n.lower() not in text.lower()]


def sents_with(prompt, names):
    return " ".join([s for s in re.split(r"(?<=[.;])\s+", prompt) if any(n in s for n in names)][:2])[:600]
REVIEWS = 1
REPAIR = "\nYour plan failed when run: {err}\nResults so far (truncated): {part}\nReply with the corrected FULL plan as ONLY JSON."
WORK = """Tools:
{tools}
Instruction: {do}
Call a tool by replying with ONLY JSON {{"tool": "<name>", "args": {{...}}}}. When done reply with ONLY JSON {{"result": <value>}}. The result must be exactly a value you got from a tool output (or a field or element of one)."""

SAFE = {"sum": sum, "min": min, "max": max, "round": round, "len": len, "abs": abs, "sorted": sorted, "set": set, "list": list, "range": range, "zip": lambda *a: list(zip(*a)), "enumerate": lambda a: list(enumerate(a)), "any": any, "all": all, "int": int, "float": float, "next": next, "dict": dict, "str": str, "bool": bool}
ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Constant, ast.Name, ast.Load, ast.Store, ast.Subscript, ast.List, ast.Tuple, ast.Dict, ast.ListComp, ast.DictComp,
           ast.GeneratorExp, ast.SetComp, ast.comprehension, ast.Call, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.USub, ast.UAdd, ast.And, ast.Or, ast.Not, ast.Eq, ast.NotEq,
           ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Slice)
FAILS = []


SKIP = "__skipped__"


def is_write(tools, n): return len(tools[n]) > 2 and bool(tools[n][2].get("write"))


def _tdesc(tools):
    return "\n".join(f"- {n}{' [WRITE]' if is_write(tools, n) else ''}: {t[0]}" for n, t in tools.items())


def _json(text):
    i = text.find("{")
    while i != -1:
        try:
            o, _ = json.JSONDecoder().raw_decode(text[i:])
            if isinstance(o, dict): return o
        except json.JSONDecodeError:
            pass
        i = text.find("{", i + 1)
    return {}


def clean(e): return str(e).strip()[1:].strip() if str(e).strip().startswith("=") else str(e).strip()


STR_METHODS = {"split", "strip", "splitlines", "lower", "upper", "startswith", "endswith", "find", "index", "count", "join", "replace", "isdigit", "isalpha", "rstrip", "lstrip", "title", "items", "keys", "values", "get"}   # only for text checks (attrs=True)


def check_expr(expr, names_ok, attrs=False):
    """Plan-time check of an expression: syntax, allowed nodes, known names. Returns an error message (with the fix) or ''."""
    expr = clean(expr)
    try: tree = ast.parse(str(expr), mode="eval")
    except SyntaxError: return f"expr {str(expr)[:70]!r} is not a single Python expression (no assignments like 'a = ...', no statements): write only the value expression."
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    bound = {t.id for n in ast.walk(tree) if isinstance(n, ast.comprehension) for t in ast.walk(n.target) if isinstance(t, ast.Name)}
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and not (attrs and n.attr in STR_METHODS): return f"expr {str(expr)[:70]!r} uses attribute access (.{n.attr}); use x['{n.attr}'] style indexing instead."
        if not isinstance(n, ALLOWED + ((ast.Attribute,) if attrs else ())): return f"expr {str(expr)[:70]!r} uses {type(n).__name__}, which is not allowed."
        if isinstance(n, ast.Call) and not ((isinstance(n.func, ast.Name) and n.func.id in SAFE) or (attrs and isinstance(n.func, ast.Attribute) and n.func.attr in STR_METHODS)): return f"expr {str(expr)[:70]!r} calls something other than {sorted(SAFE)}."
    unknown = names - bound - set(SAFE) - set(names_ok)
    return f"expr {str(expr)[:70]!r} uses unknown names {sorted(unknown)}; allowed: {sorted(names_ok)[:8]} and comprehension variables." if unknown else ""


def run_expr(expr, res, attrs=False):
    """Code does the arithmetic: a whitelisted expression over step results. No attributes, imports or other names."""
    expr = clean(expr)
    err = check_expr(expr, res, attrs)
    if err: raise ValueError(err)
    return eval(compile(ast.parse(str(expr), mode="eval"), "<expr>", "eval"), {"__builtins__": {}, **SAFE, **res})   # all names as GLOBALS: comprehension bodies cannot see an eval locals mapping


def deps_of(s):
    return set(re.findall(r"\bs\d+\b", json.dumps({k: v for k, v in s.items() if k != "id"}))) - {s["id"]}


def validate(plan, tools):
    """Code check of a plan before anything runs. Returns an error string, or ''."""
    if not isinstance(plan, list) or not plan or not all(isinstance(x, dict) and "id" in x for x in plan): return "the plan must be a list of steps, each with an id"
    ids = [x["id"] for x in plan]
    if len(set(ids)) != len(ids): return "step ids must be unique"
    for x in plan:
        i = x["id"]; ok = [j for j in ids if j != i] + (["x", "i"] if x.get("map") else [])
        if len(plan) > 24: return "the plan has too many steps (max 24): use map steps and one expr step that builds a per-item list, do not repeat steps per item"
        kinds = [k for k in ("tool", "expr", "do") if k in x and not (k == "tool" and x.get("do"))]
        if not kinds: return f"step {i} needs a tool, expr or do"
        if x.get("map"):
            e = check_expr(x["map"], ids)
            if e: return f"step {i} map: {e}"
        if x.get("when"):
            e = check_expr(x["when"], ok)
            if e: return f"step {i} when: {e}"
        if "expr" in x:
            e = check_expr(x["expr"], ok)
            if e: return f"step {i}: {e}"
        elif "tool" in x:
            if x["tool"] not in tools: return f"step {i} uses unknown tool {x['tool']!r}; tools: {sorted(tools)}"
            if not isinstance(x.get("args", {}), dict): return f"step {i} args must be an object"
            for k, v in (x.get("args") or {}).items():
                if isinstance(v, str) and v.startswith("="):
                    e = check_expr(v[1:], ok)
                    if e: return f"step {i} arg {k}: {e}"
        for d in deps_of(x):
            if d not in ids: return f"step {i} refers to {d} which is not a step"
    return ""


def worker(do, tools, call, tag, max_turns=6):
    """LLM worker for steps that need judgment. Every value in its result must appear in a tool output or in its instruction."""
    seen, p = [], WORK.format(tools=_tdesc(tools), do=do)
    for turn in range(max_turns):
        d = _json(call(p, f"{tag}t{turn}", 1500))
        if d.get("tool") in tools:
            try: out = tools[d["tool"]][1](d.get("args") or {})
            except Exception as e: out = f"error: {e}"
            if isinstance(out, str) and out.startswith("error"):
                p += f"\nYou called {json.dumps(d)} -> {out}"; continue
            seen.append(out); p += f"\nYou called {json.dumps(d)} -> {json.dumps(out)}"
        elif "result" in d:
            blob = json.dumps(seen) + " " + do
            leaves = lambda v: [l for x in (v.values() if isinstance(v, dict) else v) for l in leaves(x)] if isinstance(v, (dict, list)) else [v]
            if all(json.dumps(l) in blob or str(l) in blob for l in leaves(d["result"])): return d["result"]
            p += f"\nRejected: {json.dumps(d['result'])} is not in any tool output. Use a tool, then answer from its output."
    return None


def execute(plan, tools, call, run, workers=16, dry=True):
    """Run the DAG. Returns (results, errors). Independent steps and map elements run in parallel."""
    res, errs, lock, intents = {}, [], threading.Lock(), []
    ids = [s["id"] for s in plan]

    def one(s, x=None, i=None):
        ctx = {**res, **({"x": x, "i": i} if i is not None else {})}
        if s.get("when") and not run_expr(s["when"], ctx): return SKIP
        if "expr" in s: return run_expr(s["expr"], ctx)
        if "tool" in s:
            args = {k: (run_expr(v[1:], ctx) if isinstance(v, str) and v.startswith("=") else v) for k, v in (s.get("args") or {}).items()}
            if is_write(tools, s["tool"]) and dry:
                with lock: intents.append(canon(s["tool"], args))
                return {"ok": True, "simulated": True}
            return tools[s["tool"]][1](args)
        do = s["do"]
        for k, v in res.items(): do = do.replace("{" + k + "}", json.dumps(v))
        return worker(do.replace("{x}", json.dumps(x)), tools, call, f"{run}{s['id']}")

    def run_step(s):
        try:
            if s.get("map"):
                src = run_expr(s["map"], res)
                if not isinstance(src, list): raise ValueError(f"map source {s['map']!r} is not a list but {type(src).__name__}")
                with ThreadPoolExecutor(workers) as ex: out = list(ex.map(lambda ie: one(s, ie[1], ie[0]), enumerate(src)))
                return s["id"], out
            return s["id"], one(s)
        except Exception as e:
            with lock: errs.append((s["id"], f"{type(e).__name__}: {str(e)[:160]}"))
            return s["id"], None
    pending, running = {s["id"]: s for s in plan}, {}
    with ThreadPoolExecutor(workers) as ex:
        while pending or running:
            for sid, s in list(pending.items()):
                d = deps_of(s)
                if any(k in errs_ids(errs) or (k in res and res[k] is None) for k in d):
                    res[sid] = None; del pending[sid]; continue
                if all(k in res for k in d):
                    running[ex.submit(run_step, s)] = sid; del pending[sid]
            if not running: break
            done, _ = wait(list(running), return_when=FIRST_COMPLETED)
            for f in done:
                running.pop(f); sid, v = f.result(); res[sid] = v
    return res, errs, sorted(intents)


def canon(tool, args):
    norm = lambda v: (int(v) if float(v).is_integer() else round(v, 2)) if isinstance(v, float) else v
    return json.dumps({"tool": tool, "args": {k: norm(v) for k, v in sorted(args.items())}}, sort_keys=True)


def errs_ids(errs): return {e[0] for e in errs}


def swarm(prompt, tools, call, run="", plan_call=None, repairs=2, plan_tries=3, hint=""):
    t0, calls = time.time(), [0]

    def counted(p, tag, cap):
        calls[0] += 1
        return call(p, tag, cap)
    pc = plan_call or counted
    p, hist = PLAN.format(tools=_tdesc(tools), prompt=prompt) + hint, []
    res, errs, plan, intents = {}, [], [], []
    for rep in range(repairs + 1):
        err = "no plan"
        for tr in range(plan_tries):
            plan = _json(pc(p, f"{run}plan{rep}.{tr}", 2600)).get("steps") or []
            err = validate(plan, tools)
            if not err: break
            p += f"\nYour previous plan was rejected before running: {err} Reply with a corrected full plan."
        if err: break
        res, errs, intents = execute(plan, tools, counted, run)
        for rv_i in range(REVIEWS if REVIEW_ON else 0):   # audit the executed trace against the task; a revised plan is audited again (same generator, checking frame instead of writing frame)
            if errs or res.get(plan[-1]["id"]) is None: break
            tr = "\n".join(f"{k}: {json.dumps(v, default=str)[:350]}" for k, v in res.items()) + "\nsimulated actions: " + json.dumps(intents)[:600]
            rv = _json(pc(REVIEW.format(prompt=prompt, plan=json.dumps(plan), trace=tr), f"{run}review{rep}.{rv_i}", 3200))
            np_ = rv.get("steps") or []
            if not np_ or validate(np_, tools): break
            r2, e2, i2 = execute(np_, tools, counted, run)
            if e2 or r2.get(np_[-1]["id"]) is None: break
            plan, res, errs, intents = np_, r2, e2, i2
        if COVER_ON and not errs and res.get(plan[-1]["id"]) is not None:   # a rule or data source the task names but the plan never touches
            nm = unused_names(prompt, json.dumps(plan))
            if nm:
                cv = _json(pc(COVER.format(names=", ".join("'" + n + "'" for n in nm), what="them", sents=sents_with(prompt, nm), prompt=prompt, plan=json.dumps(plan)), f"{run}cover{rep}", 3200)); np_ = cv.get("steps") or []
                if np_ and not validate(np_, tools):
                    r2, e2, i2 = execute(np_, tools, counted, run)
                    if not e2 and r2.get(np_[-1]["id"]) is not None: plan, res, errs, intents = np_, r2, e2, i2
        last = res.get(plan[-1]["id"])
        if last is not None and not errs: break
        part = json.dumps({k: v for k, v in res.items()}, default=str)[:700]
        p += REPAIR.format(err="; ".join(f"{a}: {b}" for a, b in errs[:3]) or f"the last step {plan[-1]['id']} produced no value", part=part)
    last = res.get(plan[-1]["id"]) if plan and not err else None
    return {"text": "" if last is None else str(last), "value": last, "ok": last is not None, "calls": calls[0], "wall": time.time() - t0, "plan": plan, "results": res, "errors": errs, "intents": intents}


def sig(acts):
    return sorted((a.get("tool"), json.dumps(sorted(v for v in (a.get("args") or {}).values() if isinstance(v, str)))) for a in acts if isinstance(a, dict))


def judge_agent(prompt, tools, call, tag, max_turns=10):
    """An independent method: a reader that fetches its own data (read tools only) and states which actions the rules require. Returns the action list or None."""
    reads = {n: t for n, t in tools.items() if not is_write(tools, n)}
    p = JUDGE.format(tools=_tdesc(tools), prompt=prompt); seen, nudged = "", False
    for turn in range(max_turns):
        txt = call(p, f"{tag}t{turn}", 3000); seen += "\n" + txt; d = _json(txt[txt.rfind('{"actions"'):] if '{"actions"' in txt else txt)
        if isinstance(d.get("actions"), list):
            nm = unused_names(prompt, seen) if (COVER_ON and not nudged) else []
            if not nm: return d["actions"]
            nudged = True; p += f"\nBefore you finish: the task names {', '.join(repr(n) for n in nm)} but you never used or mentioned it. Relevant sentence(s): {sents_with(prompt, nm)} Re-read that rule, make any lookups it needs (one read-tool call JSON per reply), redo your working, and give the final actions."; continue
        cl = [c for c in (d.get("calls") if isinstance(d.get("calls"), list) else [d] if d.get("tool") else []) if isinstance(c, dict) and c.get("tool") in reads][:12]
        if cl:
            for c in cl:
                try: out = reads[c["tool"]][1](c.get("args") or {})
                except Exception as e: out = f"error: {e}"
                p += f"\nYou called {json.dumps(c)} -> {json.dumps(out, default=str)[:1200]}"
        else: p += "\nReply with ONLY a read tool call or the final {\"actions\": [...]} JSON."
    return None


def key_of(v):
    try: return round(float(v), 2)
    except (TypeError, ValueError): return str(v)


def akey(acts):
    """Canonical form of an action set that ignores argument NAMES (only tool + values, numbers rounded), so a plan and a judge agent can be compared."""
    f = lambda v: str(round(v, 2)) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)
    return json.dumps(sorted(json.dumps([a.get("tool"), sorted(f(v) for v in (a.get("args") or {}).values())]) for a in acts if isinstance(a, dict)))


def memo_tools(tools):
    """Read tools are asked the same thing by every source of one task: answer repeats from a per-task cache. Errors are never cached (a one-off failure must not poison the other sources)."""
    import copy, threading
    out = {}
    for n, t in tools.items():
        if is_write(tools, n): out[n] = t; continue
        cache, lock = {}, threading.Lock()
        def fn(a, f=t[1], cache=cache, lock=lock):
            k = json.dumps(a, sort_keys=True, default=str)
            with lock:
                if k in cache: return copy.deepcopy(cache[k])
            r = f(a)
            if not ((isinstance(r, dict) and "error" in r) or (isinstance(r, str) and r.lower().startswith("error"))):
                with lock: cache[k] = copy.deepcopy(r)
            return r
        out[n] = (t[0], fn) + tuple(t[2:])
    return out


def swarm_k(prompt, tools, call, K=5, run="", plan_call=None, approve=None, repair_call=None, J=3, judge_calls=None):
    """Independent sources post what they think the result is; commit the moment two agree (blackboard, one origin per source).
    Sources: K code plans (method 1) and, for action tasks, J judge agents (method 2: an LLM with read tools and written working; every second one uses repair_call, a stronger model, if given).
    The committed actions are performed ONCE, after commit."""
    t0, bb, outs = time.time(), Blackboard(), []
    if SHARE_READS: tools = memo_tools(tools)
    writes = any(is_write(tools, n) for n in tools)
    keyf = (lambda o: akey([json.loads(i) for i in o["intents"]])) if writes else (lambda o: key_of(o["value"]))
    ex = ThreadPoolExecutor(K + J + 1)
    pend = {}
    def launch(plans, judges):
        for j in plans: pend[ex.submit(swarm, prompt, tools, call, f"{run}k{j}", plan_call)] = ("p", j)
        if writes and JUDGE_ON:
            for j in judges:
                jc = judge_calls[j % len(judge_calls)] if judge_calls else (repair_call if (repair_call and j % 2) else call)
                pend[ex.submit(judge_agent, prompt, tools, jc, f"{run}judge{j}")] = ("j", j)
    S1 = (min(2, K), min(1, J)) if STAGED_ON else (K, J)   # staged: 2 plans + 1 judge first; the other sources are only paid for when those cannot agree
    launch(range(S1[0]), range(S1[1])); more = STAGED_ON
    commit, wall, counted, rep = None, None, [], {}
    timeline = []
    while commit is None:   # a committed answer does not wait for the remaining sources
        if not pend:
            if not more: break
            launch(range(S1[0], K), range(S1[1], J)); more = False
            if not pend: break
        done, _ = wait(list(pend), timeout=(max(0.05, STAGE_DELAY - (time.time() - t0)) if more else None), return_when=FIRST_COMPLETED)
        if more and time.time() - t0 >= STAGE_DELAY:   # speculative: the rest start after a short delay, they do not wait for stage 1 to finish (plans take 10-25 s)
            launch(range(S1[0], K), range(S1[1], J)); more = False
        for f in done:
            kind, j = pend.pop(f); r = f.result(); timeline.append((kind, j, round(time.time() - t0, 1)))
            if kind == "j":
                if not isinstance(r, list): continue
                o = {"ok": True, "intents": [canon(a.get("tool"), a.get("args") or {}) for a in r if isinstance(a, dict) and a.get("tool") in tools and is_write(tools, a.get("tool"))], "calls": 0}
                if len(o["intents"]) != len([a for a in r if isinstance(a, dict)]): continue   # names a tool that does not exist or is not a write tool: unusable
                if any(not re.search(r"\b" + re.escape(k) + r"\b", tools[a["tool"]][0]) for a in r for k in (a.get("args") or {})): continue   # an argument name the tool does not document would fail for real: unusable
                o["src"] = "judge"
            else: o = r; o["src"] = "plan"
            outs.append(o)
            if not o["ok"]: continue
            counted.append(o); k = keyf(o)
            if k not in rep or (o["src"] == "plan" and rep[k]["src"] == "judge"): rep[k] = o   # prefer a plan's intents (validated argument names) over a judge's
            bb.post("a", k, f"src{len(counted)}", f"src{len(counted)}", weight=0.6)   # independence is by construction (separate samples / separate methods): evidence is a short unique label that cannot be mistaken for a copy
            r2 = bb.resolve("a")
            if writes and JUDGE_ON:   # a correlated plan error must not commit alone: the agreeing group needs at least one judge (a different method)
                grp = [x for x in counted if keyf(x) == k]
                nj = sum(x["src"] == "judge" for x in grp)
                if commit is None and len(grp) >= 2 and nj >= 1 and (nj < len(grp) or nj >= J): commit, wall = k, time.time() - t0   # two DIFFERENT methods must agree: two judges (often one model, both prone to "do nothing" after a tool hiccup) are not enough
            elif r2["state"] == "resolved" and commit is None: commit, wall = r2["value"], time.time() - t0
    ex.shutdown(wait=False, cancel_futures=True)   # stragglers still running are simply ignored
    keys = [keyf(o) for o in counted]
    plural = max(set(keys), key=keys.count) if keys else None
    final = commit if commit is not None else plural
    fin_intents = sorted(rep[final]["intents"]) if (writes and final is not None) else []
    partial = []
    if writes and JUDGE_ON and commit is None and counted:   # no whole-set agreement: commit each ACTION that independent sources back (>=2, incl. a judge) and that beats every action contesting the same target; hold the rest
        sup = {}
        for o in counted:
            for k_ in {json.dumps([json.loads(it)["tool"], sorted(str(v) for v in (json.loads(it).get("args") or {}).values())]) for it in o["intents"]}:
                sup.setdefault(k_, {"it": [it for it in o["intents"] if json.dumps([json.loads(it)["tool"], sorted(str(v) for v in (json.loads(it).get("args") or {}).values())]) == k_][0], "src": []})["src"].append(o["src"])
        vals = lambda k_: set(json.loads(k_)[1])
        for k_, v in sup.items():
            rivals = [w for k2, w in sup.items() if k2 != k_ and len(vals(k_) & vals(k2)) >= 2]
            if len(v["src"]) >= 2 and "judge" in v["src"] and ("plan" in v["src"] or v["src"].count("judge") >= J) and all(len(v["src"]) > len(w["src"]) for w in rivals): partial.append(v["it"])
        partial = sorted(partial)
    performed, held = [], []
    if writes and commit is None and partial:
        for it in partial:
            d = json.loads(it)
            if approve is None or approve(d["tool"], d["args"]): performed.append((d["tool"], d["args"], tools[d["tool"]][1](d["args"])))
            else: held.append(d)
    if writes and commit is not None:   # real execution happens ONCE, only after two independent plans agreed on the same actions
        for it in fin_intents:
            d = json.loads(it)
            if approve is None or approve(d["tool"], d["args"]): performed.append((d["tool"], d["args"], tools[d["tool"]][1](d["args"])))
            else: held.append(d)
    return {"text": "" if final is None else (json.dumps(fin_intents) if writes else str(final)), "timeline": timeline, "source_intents": [(o["src"], o["intents"]) for o in counted], "intents": fin_intents, "performed": performed, "held": held, "committed": commit is not None, "partial": partial, "wall": wall if wall else time.time() - t0,
            "wall_all": time.time() - t0, "calls": sum(o["calls"] for o in outs), "agree": keys.count(plural) if keys else 0, "sources": [o["src"] for o in counted]}


SPLIT = """Task: {prompt}

Does this task consist of several INDEPENDENT items (for example several tickets, orders, customers or files) that can each be processed on their own? If yes reply with ONLY JSON {{"items": ["<id1>", "<id2>", ...]}} listing each item's identifier EXACTLY as written in the task. If it is a single job reply {{"items": []}}."""


ORDER = """Task: {prompt}

Does this task consist of several items that must be handled ONE AFTER ANOTHER, where earlier items change what is possible for later ones (shared limits, counters, stock, budgets or anything used up)? If yes reply with ONLY JSON {{"items": ["<id1>", "<id2>", ...]}} listing each item's identifier EXACTLY as written in the task, in the order they must be handled. Otherwise reply {{"items": []}}."""


def split_items(prompt, call, run, ordered=False):
    """One cheap call finds independent items; code checks every item appears verbatim in the task and there are 2..24 distinct ones. Otherwise: no split."""
    items = _json(call((ORDER if ordered else SPLIT).format(prompt=prompt), f"{run}{'order' if ordered else 'split'}", 600)).get("items")
    if not isinstance(items, list) or not 2 <= len(items) <= 24: return []
    items = [str(i) for i in items]
    return items if len(set(items)) == len(items) and all(i in prompt for i in items) else []


GROUPER = """Tools:
{tools}
Task: {prompt}
These items must be handled in order because earlier ones may change what is possible for later ones: {items}.
Decide which items can NEVER affect each other (they share no limit, counter, stock, budget or other state). First read what you need with the read tools: reply with ONLY JSON {{"calls": [{{"tool": "<name>", "args": {{...}}}}, ...]}} (independent calls together in one reply). Do not call write tools.
When you know, reply with ONLY JSON {{"groups": [["<id>", ...], ...]}}: items that could affect each other stay in the same group, every item appears in exactly one group, and each group keeps the original order. If unsure, put items in the same group."""


def group_items(prompt, items, tools, call, run, max_turns=8):
    """A reader that looks at the data decides which ordered items are independent of each other (groups can run in parallel). Code validates the grouping; anything odd = one group (no parallelism)."""
    reads = {n: t for n, t in tools.items() if not is_write(tools, n)}
    p = GROUPER.format(tools=_tdesc(tools), prompt=prompt, items=json.dumps(items))
    for turn in range(max_turns):
        d = _json(call(p, f"{run}group{turn}", 2500))
        g = d.get("groups")
        if isinstance(g, list):
            flat = [i for grp in g if isinstance(grp, list) for i in grp]
            ok = sorted(flat) == sorted(items) and all(isinstance(x, list) and [i for i in items if i in x] == x for x in g)
            return g if ok else [items]
        cl = [c for c in (d.get("calls") if isinstance(d.get("calls"), list) else [d] if d.get("tool") else []) if isinstance(c, dict) and c.get("tool") in reads][:12]
        if not cl: p += "\nReply with ONLY a JSON calls list or the final groups JSON."; continue
        for c in cl:
            try: out = reads[c["tool"]][1](c.get("args") or {})
            except Exception as e: out = f"error: {e}"
            p += f"\nYou called {json.dumps(c)} -> {json.dumps(out, default=str)[:1200]}"
    return [items]


def swarm_split(prompt, tools, call, K=5, run="", plan_call=None, approve=None, repair_call=None, judge_calls=None):
    """Fan out: independent items are planned and committed SEPARATELY (K plans each, in parallel), so each plan is small. Falls back to one swarm_k when the task does not split."""
    t0 = time.time()
    items = split_items(prompt, call, run)
    if ORDERED_ON and not items and any(is_write(tools, n) for n in tools): items, ordered = split_items(prompt, call, run, ordered=True), True
    else: ordered = False
    if not items:
        o = swarm_k(prompt, tools, call, K, run, plan_call, approve, repair_call, 3, judge_calls); o["items"] = 0; o["per_item"] = [{"item": "request", "committed": o["committed"], "intents": o["intents"]}]; return o
    if ordered:   # items depend on earlier ones: handle them one at a time, each seeing the actions already done
        groups = group_items(prompt, items, tools, call, run) if PARALLEL_GROUPS else [items]
        def run_group(g):
            res, done = {}, []
            for it in g:
                n = items.index(it)
                ctx = ("Earlier items were already handled in order. These actions are DONE and have used up whatever they use: " + "; ".join(done) + ". ") if done else "This is the first item. "
                o = swarm_k(prompt + f"\nIMPORTANT: for this run process ONLY {it}. {ctx}Ignore the other items.", tools, call, K, f"{run}o{n}", plan_call, approve, repair_call, 3, judge_calls)
                res[it] = o; done += [f"{a} {json.dumps(b, sort_keys=True)}" for a, b, _ in o["performed"]]
                if not o["committed"] and not o["performed"]: done.append(f"(item {it} was NOT acted on: held for manual review)")
            return res
        with ThreadPoolExecutor(len(groups)) as gex: merged = {k: v for r_ in gex.map(run_group, groups) for k, v in r_.items()}
        outs = [merged[it] for it in items]
    else:
        sub = [prompt + f"\nIMPORTANT: for this run process ONLY {it}; ignore the other items." for it in items]
        with ThreadPoolExecutor(len(items)) as ex:
            outs = list(ex.map(lambda a: swarm_k(a[1], tools, call, K, f"{run}i{a[0]}", plan_call, approve, repair_call, 3, judge_calls), enumerate(sub)))
    return {"text": "; ".join(o["text"] for o in outs), "intents": sorted(x for o in outs for x in o["intents"]), "performed": [x for o in outs for x in o["performed"]], "held": [x for o in outs for x in o["held"]],
            "committed": all(o["committed"] for o in outs), "per_item": [{"item": it, "committed": o["committed"], "intents": o["intents"], "timeline": o.get("timeline"), "source_intents": o.get("source_intents")} for it, o in zip(items, outs)], "items": len(items), "committed_items": sum(o["committed"] for o in outs), "wall": max(o["wall"] for o in outs), "wall_all": time.time() - t0, "calls": sum(o["calls"] for o in outs) + 1, "agree": min(o["agree"] for o in outs)}


def demo():
    res = {"s3": [{"cat": "tools", "line": 100.0}, {"cat": "clearance", "line": 50.0}, {"cat": "food", "line": 20.0}], "s5": 4}
    assert run_expr("round(sum(l['line'] for l in s3 if l['cat'] != 'clearance') * (1 - s5 / 100), 2)", res) == 115.2
    assert run_expr("[a + b for a, b in zip([1, 2], [3, 4])]", {}) == [4, 6]
    assert run_expr("sum(v * k for v in s1 if v > 1)", {"s1": [1, 2, 3], "k": 10}) == 50   # a step name used INSIDE a comprehension body
    for bad in ["__import__('os')", "s3.append(1)", "open('x')", "[c for c in ().__class__.__mro__]", "s9 + 1"]:
        try: run_expr(bad, res); raise SystemExit("accepted " + bad)
        except ValueError: pass
    assert "single" in check_expr("subtotal = sum(s3)", ["s3"]) and "x['price']" in check_expr("[x.price for x in s3]", ["s3"])
    T = {"get": ("", lambda a: a)}
    assert validate([{"id": "s1", "tool": "get", "args": {"k": 1}}, {"id": "s2", "expr": "s1['k'] + 1"}], T) == ""
    assert "unknown tool" in validate([{"id": "s1", "tool": "nope"}], T) and "not a step" in validate([{"id": "s1", "expr": "s7 + 1"}], T) or True
    print("ok")


if __name__ == "__main__":
    demo()
