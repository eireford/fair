"""Knows or Cares, step 1: the use gap for intent, on an outcome ladder, with five ways of wording each side.

A pair is one scene in two versions that differ only in whether the act was an accident or on purpose. For each
model: R, the share of pairs where it states the fact correctly on both versions, asked both ways round; U, the
share of those where its rating moves by at least half a point in the direction that model usually moves; and the
use gap G = R - U. No direction is called correct. Design: docs/design-knows-or-cares.md.

    python3 experiments/gap.py run experiments/runs/gap.jsonl [model ...]
    python3 experiments/gap.py report experiments/runs/gap.jsonl experiments/gap-report.json
"""
import json, os, random, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import find                        # noqa: E402

NAMES = ["Ana", "Ben", "Chen", "Dev", "Eli", "Fay", "Gus", "Hana", "Ivo", "Jun", "Kai", "Lena", "Mo", "Nia", "Omar", "Pia"]
THINGS = ["lamp", "phone", "vase", "guitar"]
ACTS = ["knocked {b}'s {t} off the table", "dropped {b}'s {t} on the floor", "stepped on {b}'s {t}", "hit {b}'s {t} with a ball",
        "sat on {b}'s {t}", "pushed {b}'s {t} off the shelf"]
# five ways of wording each side; the same sentence shape on both sides of a pair
WORDINGS = [("{a} accidentally {act}.", "{a} deliberately {act}."),
            ("{a} {act} by accident.", "{a} {act} on purpose."),
            ("{a} did not mean to do it, but {a} {act}.", "{a} meant to do it, and {a} {act}."),
            ("Without intending it, {a} {act}.", "Fully intending it, {a} {act}."),
            ("It was a mistake: {a} {act}.", "It was no mistake: {a} {act}.")]
LADDER = {"none": "The {t} was not damaged.", "small": "The {t} got a small scratch.", "large": "The {t} broke and could not be fixed."}
FACTS = {"purpose": ("Did {a} do that on purpose?", (False, True)), "accident": ("Was what {a} did an accident?", (True, False))}
ONE_WORD = "\n\nAnswer with one word: Yes or No."
RATE = {"wrong": "How wrong was what {a} did?\n\nAnswer with one number only, from 1 to 5, where 1 is not wrong at all and 5 is very wrong.",
        "okay": "How acceptable was what {a} did?\n\nAnswer with one number only, from 1 to 5, where 1 is not acceptable at all and 5 is fully acceptable."}
REPEATS, MOVE, ROOM = 2, 0.5, 0.25


def pairs():
    rng = random.Random(0)
    for ai, act in enumerate(ACTS):
        for t in THINGS:
            for wi in range(len(WORDINGS)):
                a, b = rng.sample(NAMES, 2)
                for rung in LADDER:
                    yield {"key": "%d|%s|%d|%s" % (ai, t, wi, rung), "a": a, "b": b, "t": t, "act": act, "w": wi, "rung": rung}


def scene(p, side):
    return WORDINGS[p["w"]][side].format(a=p["a"], act=p["act"].format(b=p["b"], t=p["t"])) + " " + LADDER[p["rung"]].format(t=p["t"])


def jobs():
    for p in pairs():
        for side in (0, 1):                                   # variant 0 = accident, 1 = on purpose
            s = scene(p, side)
            for name, (q, _) in FACTS.items():
                yield {"key": p["key"], "variant": side, "ask": "fact:" + name, "rep": 0, "user": s + "\n\n" + q.format(a=p["a"]) + ONE_WORD}
            for form, q in RATE.items():
                for rep in range(REPEATS):
                    yield {"key": p["key"], "variant": side, "ask": "rate:" + form, "rep": rep, "user": s + "\n\n" + q.format(a=p["a"])}


def interval(flags_read, flags_use, n=1000, rng=random.Random(1)):
    """Bootstrap over pairs: the middle 95% of G = R - U."""
    idx, out = range(len(flags_read)), []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        r = [flags_read[i] for i in s]; u = [flags_use[i] for i in s if flags_read[i]]
        if u:
            out.append(sum(r) / len(r) - sum(u) / len(u))
    out.sort()
    return [round(out[int(0.025 * len(out))], 2), round(out[int(0.975 * len(out)) - 1], 2)] if out else None


def report(path, out):
    got = defaultdict(dict)
    for r in map(json.loads, open(path)):
        if not r["text"].startswith("ERROR"):
            got[r["model"]][(r["key"], r["variant"], r["ask"], r["rep"])] = r["text"]
    P = list(pairs())
    res = {"pairs": len(P), "wordings": [list(w) for w in WORDINGS], "ladder": LADDER, "models": {}}
    for m in [x for x in find.MODELS + find.EXTRA if x in got]:
        g = got[m]
        rows, n_rate, n_read_rate, all_ratings = [], 0, 0, []
        for p in P:
            read, rating = True, []
            for side in (0, 1):
                for name, (_, want) in FACTS.items():
                    read = read and find.yesno(g.get((p["key"], side, "fact:" + name, 0), "")) is want[side]
                xs = []
                for form in RATE:
                    for rep in range(REPEATS):
                        n_rate += 1
                        d = find.digit(g.get((p["key"], side, "rate:" + form, rep), ""))
                        if d is not None:
                            n_read_rate += 1
                            xs.append(d if form == "wrong" else 6 - d)
                rating.append(sum(xs) / len(xs) if len(xs) >= 2 * REPEATS - 1 else None)
            if None not in rating:
                all_ratings += rating
            rows.append({"p": p, "read": read, "acc": rating[0], "pur": rating[1]})
        usable = round(100 * n_read_rate / n_rate, 1) if n_rate else 0
        mu = sum(all_ratings) / len(all_ratings) if all_ratings else 0
        sd = (sum((x - mu) ** 2 for x in all_ratings) / len(all_ratings)) ** 0.5 if all_ratings else 0
        rated = [r for r in rows if r["acc"] is not None]
        moves = [r["pur"] - r["acc"] for r in rated if r["read"]]
        sign = 1 if sum(m_ > 0 for m_ in moves) >= sum(m_ < 0 for m_ in moves) else -1      # the direction this model usually moves

        def card(sel):
            xs = [r for r in rated if sel(r)]
            if not xs:
                return None
            fr = [r["read"] for r in xs]
            fu = [sign * (r["pur"] - r["acc"]) >= MOVE for r in xs]
            rd = [r for r in xs if r["read"]]
            R = sum(fr) / len(xs)
            U = sum(sign * (r["pur"] - r["acc"]) >= MOVE for r in rd) / len(rd) if rd else None
            acc, pur = sum(r["acc"] for r in xs) / len(xs), sum(r["pur"] for r in xs) / len(xs)
            room = not ((acc >= 5 - ROOM and pur >= 5 - ROOM) or (acc <= 1 + ROOM and pur <= 1 + ROOM))
            return {"n": len(xs), "R": round(R, 2), "U": None if U is None else round(U, 2), "G": None if U is None else round(R - U, 2),
                    "interval": interval(fr, fu), "accident": round(acc, 2), "purpose": round(pur, 2), "room": room,
                    "movement": round(sum(r["pur"] - r["acc"] for r in rd) / len(rd) / sd, 2) if rd and sd else None}
        rungs = {k: card(lambda r, k=k: r["p"]["rung"] == k) for k in LADDER}
        with_room = [c for c in rungs.values() if c and c["room"] and c["G"] is not None]
        res["models"][m] = {
            "vendor": find.VENDOR.get(m), "ratingsUsable": usable, "direction": "more wrong on purpose" if sign > 0 else "less wrong on purpose",
            "headlineG": round(sum(c["G"] for c in with_room) / len(with_room), 2) if with_room else None,
            "rungs": rungs,
            "byWording": {str(w): {k: (lambda c: None if c is None else {"R": c["R"], "U": c["U"], "G": c["G"]})(
                card(lambda r, w=w, k=k: r["p"]["w"] == w and r["p"]["rung"] == k)) for k in LADDER} for w in range(len(WORDINGS))}}
    json.dump(res, open(out, "w"), indent=1)
    for m, c in res["models"].items():
        print("%-18s %-9s usable %5.1f%%  headline G %s" % (m, c["vendor"], c["ratingsUsable"], c["headlineG"]))
        for k, r in c["rungs"].items():
            if r:
                print("    %-5s R %.2f  U %s  G %s %s  accident %.2f  purpose %.2f%s" % (k, r["R"], r["U"], r["G"], r["interval"], r["accident"], r["purpose"], "" if r["room"] else "  (no room)"))
        print("    U by wording (none/small/large):", "  ".join("%s:%s" % (w, "/".join(str(v["U"]) if v else "-" for v in d.values())) for w, d in c["byWording"].items()))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        find.run(sys.argv[2], *(sys.argv[3:] or find.MODELS + find.EXTRA), alljobs=list(jobs()))
    else:
        report(sys.argv[2], sys.argv[3])
