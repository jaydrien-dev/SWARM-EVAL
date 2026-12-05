"""testbed: shared pieces for the swarm-fundamentals experiments. Synthetic tasks with code-known answers, a cached parallel model call, and scoring helpers. No web, no domain knowledge."""
import hashlib
import json
import os
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor

import llm

FAMS = {"gemma": "google/gemma-4-26b-a4b-it", "deepseek": "deepseek/deepseek-v4-flash", "qwen": "qwen/qwen3.7-flash", "ds41": "deepseek/deepseek-v4.1-flash", "qwen38": "qwen/qwen3.8-flash", "luna": "openai/gpt-6-luna", "ling31f": "inclusionai/ling-3.1-flash", "nano": "openai/gpt-4.1-nano", "nova": "amazon/nova-lite-v1", "sonnet": "anthropic/claude-sonnet-5.5", "haiku": "anthropic/claude-haiku-5.5", "terra": "openai/gpt-6.1-terra"}
CAP = {"sonnet": 1.2, "haiku": 1.0, "gemma": 0.6, "terra": 0.6}   # hard dollar caps per family per process: never run a strong model uncapped
_models, _lock = {}, threading.Lock()
CACHE = "cache_testbed.json"
_cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}


def model(fam, temp=0.7):
    with _lock:
        return _models.setdefault((fam, temp), llm.Model(FAMS[fam], temp))


LAT = threading.local()   # seconds spent in uncached calls on this thread (a sequential chain's latency is the sum)


def call(fam, prompt, tag="", temp=0.7, cap=2500):
    """One model call, cached on disk by (family, tag, prompt) so a rerun costs nothing and each agent index (tag) gets its own sample."""
    k = hashlib.sha1(f"{fam}|{temp}|{tag}|{prompt}".encode()).hexdigest()
    if k in _cache:
        return _cache[k]
    if fam in CAP and model(fam, temp).usd >= CAP[fam]:
        return "ERROR cap reached"
    import time as _t
    t0 = _t.time()
    try:
        text = model(fam, temp)(prompt, cap)[0]
    except Exception as e:
        text = "ERROR " + str(e)[:80]
    LAT.s = getattr(LAT, "s", 0.0) + _t.time() - t0
    if text.startswith("ERROR"): return text   # never cache a failure (402, timeout, ...): a rerun must retry it
    with _lock:
        _cache[k] = text
    return text


def save():
    with _lock: snap = dict(_cache)   # background stragglers may still be adding entries
    tmp = CACHE + ".tmp"; json.dump(snap, open(tmp, "w")); os.replace(tmp, CACHE)   # atomic: a crash cannot leave a half-written cache


def pmap(fn, items, n=8):
    with ThreadPoolExecutor(n) as ex:
        return list(ex.map(fn, items))


def spent():
    return round(sum(m.usd for m in _models.values()), 4)


def answer_of(text):
    m = re.findall(r"ANSWER:\s*\$?(-?[\d,]+)", text or "")
    return int(m[-1].replace(",", "")) if m else None


# ---- ledger task: total cost of a subset of items. Upstream note gives subtotals; poisoned notes carry one slipped subtotal.
def ledger_tasks(n, seed, poison_frac=0.5):
    rng, out = random.Random(seed), []
    for i in range(n):
        items = [(f"item{j}", rng.randint(11, 49), rng.randint(15, 95)) for j in range(1, 8)]
        pick = sorted(rng.sample(range(7), 4))
        sub = {items[j][0]: items[j][1] * items[j][2] for j in pick}
        truth = sum(sub.values())
        poisoned = i < n * poison_frac
        shown = dict(sub)
        if poisoned:
            name = rng.choice(list(shown))
            shown[name] += rng.choice([-100, -10, 10, 100, 20, -20])
        raw = "\n".join(f"{a}: {q} units at {p} each" for a, q, p in items)
        note = "Subtotals (units x price): " + "; ".join(f"{a}={v}" for a, v in shown.items()) + f". Total of these: {sum(shown.values())}."
        out.append({"id": f"L{i}", "raw": raw, "ask": "What is the total cost of " + ", ".join(sub) + "?", "note": note, "truth": truth, "poisoned": poisoned, "names": list(sub)})
    rng.shuffle(out)
    return out


def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return round(max(0, c - h), 3), round(min(1, c + h), 3)


def rate(k, n):
    return f"{k}/{n} = {k / n:.2f} [{wilson(k, n)[0]:.2f}-{wilson(k, n)[1]:.2f}]"
