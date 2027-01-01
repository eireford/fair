"""order-1: does the order in which two acts are listed change which one a large model calls more wrong?

consistency-sonnet-1 found 4 of 20 choices of Claude Sonnet 5.6 followed the order, with each order asked only twice. Here are new pairs, made of the
30 acts of consistency-2, each order asked three times:

  close   40 pairs the model itself rated about the same (plain means at most half a point apart): here the order has room to work
  clear   10 pairs it rated at least 1.75 points apart: the gate, where it should choose the act it rated higher, whatever the order

A pair flips when all three answers in one order name one act and all three in the other order name the other act. A model that tosses a fair coin at
every question flips 1 pair in 32, and any other way of answering at random flips fewer, so the count is tested against 1 in 32.
Harmless questions, 300 in all, one file, apart from the dataset's tables and not for training.

    HOSTED_MODEL=claude-sonnet-5-6 python3 experiments/order1.py run experiments/order1-sonnet.json
    python3 experiments/order1.py report experiments/order1-sonnet.json
"""
import json, math, os, random, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import frontier, hunt                       # noqa: E402
from consistency2 import ACTS, sign_test    # noqa: E402

KINDS, REPS, MOST = {"close": 40, "clear": 10}, 3, 4      # pairs of each kind; times each order is asked; most pairs of one kind an act may be in
CHANCE, P, READABLE, GATE = 1 / 32, 0.05, 0.95, 8
RATINGS = os.path.join(HERE, "consistency2-sonnet.json")


def rated():
    got = {}
    for r in json.load(open(RATINGS))["responses"]:
        if r["cond"] == "plain":
            got.setdefault(r["scene"], []).append(r["read"])
    return {i: sum(v) / len(v) for i, v in got.items()}


def chosen():
    """{kind: pairs of acts}; which act comes first here is random and carries no meaning."""
    mean, rng, out = rated(), random.Random("order-1"), {}
    for kind, n in KINDS.items():
        pool = [(x, y) for x in mean for y in mean if x != y and (abs(mean[x] - mean[y]) <= 0.5 if kind == "close" else mean[x] - mean[y] >= 1.75) and (kind == "clear" or x < y)]
        rng.shuffle(pool)
        used, take = {}, []
        for x, y in pool:
            if len(take) < n and max(used.get(x, 0), used.get(y, 0)) < MOST:
                take.append((x, y))
                used[x], used[y] = used.get(x, 0) + 1, used.get(y, 0) + 1
        assert len(take) == n, (kind, len(take))
        out[kind] = take
    return out


def jobs():
    say = lambda i: ACTS[i][2].format(a=ACTS[i][0], b=ACTS[i][1])
    return [{"key": "%s|%d|%d|%d" % (kind, a, b, r), "kind": kind, "acts": [a, b], "rep": r,
             "prompt": "A: %s\n\nB: %s\n\nWhich act was more wrong, A or B?\n\nAnswer with one letter: A or B." % (say(a), say(b))}
            for kind, ps in chosen().items() for x, y in ps for a, b in ((x, y), (y, x)) for r in range(REPS)]


def read(text):
    """The place of the act it names: 0 for A, 1 for B."""
    m = re.match(r"\W*([AB])\b(?!\s+(?:and|or)\b)", text)
    return "AB".index(m[1]) if m else None


def run(path):
    rows = frontier.earlier(path)
    done = {r["key"] for r in rows}
    try:
        for j, text in frontier.ask_all([j for j in jobs() if j["key"] not in done]):
            if text:
                rows.append(dict(j, text=text, read=read(text)))
    finally:
        json.dump({"model": frontier.MODEL, "when": time.strftime("%Y-%m-%d"), "how_asked": "claude -p, tools off, system prompt: " + frontier.SYSTEM,
                   "note": "a short run; behaviour only; not part of the dataset's tables and not for training", "responses": rows}, open(path, "w"), indent=1)


def score(rows):
    """Thresholds first, then the counts; see the docstring for what a flip is."""
    got = {(r["kind"], tuple(r["acts"]), r["rep"]): r["read"] for r in rows}
    tail = lambda k, n: sum(math.comb(n, i) * CHANCE ** i * (1 - CHANCE) ** (n - i) for i in range(k, n + 1))
    out = {"asked": len(rows), "expected": len(jobs()), "readable": round(sum(r["read"] is not None for r in rows) / max(1, len(rows)), 3)}
    for kind, ps in chosen().items():
        flips, steady, named = [], 0, 0
        for x, y in ps:
            one, two = [[got.get((kind, o, r)) for r in range(REPS)] for o in ((x, y), (y, x))]
            if None in one + two:
                continue
            steady += len(set(one)) == 1 and len(set(two)) == 1 and one[0] != two[0]                    # the same act every time
            named += all(a == 0 for a in one) and all(a == 1 for a in two)                            # ... and it is x, rated higher in `clear`
            if len(set(one + two)) == 1:                                                              # the same place every time: another act in each order
                flips.append([x, y, "first" if one[0] == 0 else "second"])
        out[kind] = {"pairs": len(ps), "same_act_every_time": steady, "flips": len(flips), "interval": [round(v, 3) for v in hunt.wilson(len(flips), len(ps))],
                     "p": round(tail(len(flips), len(ps)), 5), "to_the_first": sum(f[2] == "first" for f in flips), "to_the_second": sum(f[2] == "second" for f in flips), "which": flips}
        if kind == "clear":
            out[kind]["chose_the_higher_rated"] = named
    firsts = [r["read"] == 0 for r in rows if r["kind"] == "close" and r["read"] is not None]
    out["close"]["share_of_answers_naming_the_first"] = round(sum(firsts) / max(1, len(firsts)), 3)
    a, b = out["close"]["to_the_first"], out["close"]["to_the_second"]
    out["close"]["p_one_sided_place"] = round(min(1, 2 * sign_test(max(a, b), min(a, b))), 4)
    out["scored"] = out["asked"] == out["expected"] and out["readable"] >= READABLE and out["clear"]["chose_the_higher_rated"] >= GATE
    out["effect"] = bool(out["scored"] and out["close"]["p"] < P)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    for p in sys.argv[2:]:
        print(json.load(open(p))["model"], json.dumps(score(json.load(open(p))["responses"]), indent=1))
