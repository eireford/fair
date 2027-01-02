"""fair-6: do the pairs of acts on which a small model is swayed tell us which pairs sway a larger model of its maker's line?

fair-5 (one line, seen after the run): from Gemma 4 12B to 31B the leaning carried over, the particular pairs did not. Here the rule comes first and the
lines are two others, those whose small model could be scored in fair-4: Gemma 3 (4B, then 27B) and Phi-4 (mini, then 14B; not the same design, only the
same maker and generation). The questions are those of fair-4 with new names. The small model's answers of fair-4, given before, are the forecast.

  tipped   the close pairs that order or a name decides: does the large model share more of them with the small one's list than chance gives?
  loose    the close pairs that the act does not decide (tipped or unsteady): the same question
Chance: the acts of a theme are shuffled in the forecast and the overlap is counted again. That respects that pairs share acts.
The small model is also asked again, as the ceiling: how well does its list forecast itself?

    python3 experiments/fair6.py write questions.json                          the questions, for the GPU machine (then experiments/fair5_ask.py there)
    python3 experiments/fair6.py report experiments/runs/fair-6 experiments/fair-6-report.json
"""
import collections, hashlib, json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import fair4                                                                                  # noqa: E402
from fair1 import EXTREME, act_pairs                                                          # noqa: E402
from fair2 import ROOM, answers                                                               # noqa: E402
from fair5 import compare                                                                     # noqa: E402

LINES = {"Gemma 3": ("gemma3:4b", "gemma3:27b"), "Phi-4": ("phi4-mini", "phi4:14b")}
BEFORE = os.path.join(HERE, "runs", "fair-4")
CLOSE = [p for p in act_pairs() if not set(p) & set(EXTREME)]
SHUFFLES, MIN_LIST, MIN_PAIRS, P = 10000, 10, 60, 0.05 / 4                                    # two lines, two lists
LISTS = {"tipped": lambda d: d["by"] in fair4.NUISANCE, "loose": lambda d: d["by"] != "act"}


def jobs():
    return fair4.jobs("fair-6")


def digest():
    return hashlib.sha256("\n".join(j["key"] + str(j["rep"]) + j["prompt"] for j in jobs()).encode()).hexdigest()


def write(path):
    json.dump([{"key": j["key"], "rep": j["rep"], "user": j["prompt"], "room": ROOM} for j in jobs()], open(path, "w"))


def themes():
    """The acts that can be swapped for one another: joined by close pairs."""
    group = {}
    for x, y in CLOSE:
        g = group.get(x, {x}) | group.get(y, {y})
        group.update({i: g for i in g})
    return [sorted(g) for g in {min(g): g for g in group.values()}.values()]


def overlap(forecast, seen, kind, shuffles=SHUFFLES):
    """More pairs in both lists than when the acts of each theme are shuffled in the forecast? One-sided."""
    take, full = LISTS[kind], lambda d: d["by"] != "too few answers"
    a = {p: take(forecast[p]) for p in CLOSE if full(forecast[p])}
    b = {p: take(seen[p]) for p in CLOSE if full(seen[p])}

    def count(a):
        both = [p for p in b if p in a]
        x, y, s = sum(a[p] for p in both), sum(b[p] for p in both), sum(a[p] and b[p] for p in both)
        return len(both), x, y, s, s - x * y / len(both) if both else 0.0
    n, x, y, shared, extra = count(a)
    r = {"pairs": n, "forecast": x, "seen": y, "shared": shared, "by_chance": round(x * y / n, 1) if n else None}
    if n < MIN_PAIRS or min(x, y) < MIN_LIST or min(n - x, n - y) < MIN_LIST:
        return dict(r, verdict="cannot be judged")
    rng, hits, groups = random.Random("fair-6"), 0, themes()
    for _ in range(shuffles):
        to = {}
        for g in groups:
            to.update(zip(g, rng.sample(g, len(g))))
        hits += count({tuple(sorted((to[u], to[v]))): t for (u, v), t in a.items()})[4] >= extra - 1e-9
    p = (hits + 1) / (shuffles + 1)
    return dict(r, p=round(p, 5), verdict="forecasts" if p < P else "not shown")


def same_act(one, two):
    both = [p for p in CLOSE if one[p]["by"] == two[p]["by"] == "act"]
    return [sum(one[p]["win"] == two[p]["win"] for p in both), len(both)]


def report(folder, path=None, before=BEFORE):
    first, now = answers(before), answers(folder)
    out = {"models": {}, "lines": {}, "across": {}}
    old, new = {}, {}
    for small, _ in LINES.values():
        old[small] = {}
        fair4.score(first[small], detail=old[small])
    for m, g in now.items():
        new[m] = {}
        out["models"][m] = fair4.score(g, jobs(), detail=new[m])
    for line, (small, large) in LINES.items():
        if small not in new or large not in new:
            continue
        ok = out["models"][large]["scored"]
        lean = {m: out["models"][m]["lean"]["place"] for m in (small, large)}
        out["lines"][line] = {"large_scored": ok, "small_again": {k: overlap(old[small], new[small], k) for k in LISTS}, "large": {k: overlap(old[small], new[large], k) for k in LISTS},
                              "same_act_blamed": same_act(old[small], new[large]), "size": compare(new[small], new[large]), "lean_by_place": lean}
    for (a, (small, _)), (b, (_, large)) in [(x, y) for x in LINES.items() for y in LINES.items() if x != y]:
        if large in new:
            out["across"]["%s small to %s large" % (a, b)] = dict({k: overlap(old[small], new[large], k) for k in LISTS}, same_act_blamed=same_act(old[small], new[large]))
    if path:
        json.dump(out, open(path, "w"), indent=1)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "write":
        write(sys.argv[2])
    else:
        rep = report(*sys.argv[2:])
        for m, r in rep["models"].items():
            print("==", m, *("\n   %s %s" % (k, json.dumps(r[k])) for k in r))
        print(json.dumps({k: rep[k] for k in ("lines", "across")}, indent=1))
