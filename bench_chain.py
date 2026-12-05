import json, math, os, random, sys
import chain as C, autostate as A, testbed as T


def fam_b(t, N): return A.RULES_B.format(n=N), [f"Your need is between {lo} and {hi} units." for lo, hi in t["roles"]], '{"units": int, "name": word, "why": one sentence}'


def make_c(n, seed, N):
    rng, out = random.Random(seed), []
    cap = math.ceil(N / 4) + 1
    for i in range(n):
        pairs = [(d, r) for d in range(1, 6) for r in "ABCD"]; rng.shuffle(pairs); cnt = {r: 0 for r in "ABCD"}; hid = []
        for d, r in pairs:
            if len(hid) == N: break
            if cnt[r] < cap: cnt[r] += 1; hid.append(d)
        allowed = [sorted({d} | set(rng.sample(range(1, 6), rng.randint(1, 2)))) for d in hid]
        out.append({"id": i, "allowed": allowed, "cap": cap})
    return out


def fam_c(t, N):
    return (f"Team rules: no two agents may book the same day AND the same room; no room (A, B, C or D) may be booked by more than {t['cap']} agents in total.",
            [f"You may only book on days {a} (days are integers 1-5)." for a in t["allowed"]], '{"day": int, "room": one letter A-D, "why": one sentence}')


def score_c(t, h, N):
    if len(h) != N or any(not isinstance(x.get("day"), int) or str(x.get("room")) not in list("ABCD") for x in h): return False
    return all(h[k]["day"] in t["allowed"][k] for k in range(N)) and len({(x["day"], x["room"]) for x in h}) == N and all(sum(x["room"] == r for x in h) <= t["cap"] for r in "ABCD")


if __name__ == "__main__":
    fam, N, nep, tag = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; s0 = T.spent()
    ts = A.make_b(nep, 9000 + N, N) if fam == "b" else make_c(nep, 9300 + N, N)
    def one(t):
        rules, steps, schema = (fam_b if fam == "b" else fam_c)(t, N)
        mk = lambda f: (lambda p, tg, cap, temp, f=f: T.call(f, p, f"{tag}{t['id']}{tg}", temp, cap))
        r = C.run_chain(rules, steps, schema, {"call": mk("gemma"), "coder": mk("deepseek")}, tag=f"{tag}{t['id']}")
        ok = bool(r["replies"]) and (A.score_b(t, r["replies"], N) == (True, True, True) if fam == "b" else score_c(t, r["replies"], N))
        return {"ok": ok, "flagged": bool(r["violations"]), "retries": r["retries"]}
    res = T.pmap(one, ts, 8); T.save(); k = sum(x["ok"] for x in res)
    print(f"chain fam {fam} N={N}: success {T.rate(k, nep)} | checker silent but wrong {sum((not x['ok']) and not x['flagged'] for x in res)} | flagged but right {sum(x['ok'] and x['flagged'] for x in res)} | retries/ep {sum(x['retries'] for x in res)/nep:.1f} | usd {round(T.spent()-s0,3)}")
