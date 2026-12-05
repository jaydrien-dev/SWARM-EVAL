"""respond(prompt, tools, models) -> {"text", "performed", "held", ...}: ONE entry point that behaves like an LLM and uses the swarm when it helps.
- no tools: ask() (candidates + code checks + programs + vote);
- tools with write actions: swarm_split/swarm_k decide and PERFORM the actions (committed only when independent sources agree);
- then the reply text is written from the VERIFIED facts only (what was performed, what was held, what was read), through compose's code gate: every id/number in the reply must come from the facts or the request.
Nothing here knows any domain: the request itself says what text is wanted.
models = {"call": gemma-style call(prompt, tag, cap), "judges": [...], "text": [...], "prog": [...]} (all optional except call)."""
import json
import re

import ask as A
import compose as C
import swarm as SW

REPLY = """You are the assistant that just handled the request below.
Request:
{prompt}

VERIFIED facts about what actually happened (authoritative; do not add anything else):
{facts}

Write the reply the request asks for (if it asks for messages, emails or a summary, write exactly those; otherwise write a brief confirmation of what was done). Say plainly if something was not completed and needs manual review. Use only the facts above: copy every number and id exactly, never invent one. Output only the reply."""


def facts_of(res, tools):
    lines, req = [], []
    for tool, args, out in res.get("performed", []):
        lines.append(f"DONE {tool}({json.dumps(args)}) -> {json.dumps(out, default=str)[:120]}"); req.append([str(v) for v in args.values() if re.search(r"\d", str(v))])
    for it in res.get("per_item", []):
        if not it["committed"]: lines.append(f"NOT COMPLETED (needs manual review): {it['item']}")
    if not lines: lines.append("No action was performed.")
    return lines, req


def respond(prompt, tools, models, K=5, run=""):
    call = models["call"]; out = {}
    if not tools:
        r = A.ask(prompt, lambda q, tg, cap, temp: call(q, tg, cap), K=K, run=run, cand_calls=models.get("text"), prog_calls=models.get("prog"))
        return {"text": r["text"], "performed": [], "held": [], "mode": "text", "checks": r["checks"]}
    writes = any(SW.is_write(tools, n) for n in tools)
    res = SW.swarm_split(prompt, tools, call, K=K, run=run, judge_calls=models.get("judges")) if writes else SW.swarm_k(prompt, tools, call, K=K, run=run)
    if not writes: res["per_item"] = [{"item": "request", "committed": res["committed"], "intents": []}]; res["performed"] = [("answer", {"value": res["text"]}, None)]
    lines, req = facts_of(res, tools); allowed = prompt + "\n" + "\n".join(lines)
    required = [v for rec in req for v in rec]
    g = C.compose(REPLY.format(prompt=prompt, facts="\n".join(lines)), required, req, allowed, call, tag=f"{run}reply")
    return {"text": g["text"], "reply_ok": g["ok"], "performed": res.get("performed", []), "held": [i["item"] for i in res.get("per_item", []) if not i["committed"]], "mode": "act", "act": res}
