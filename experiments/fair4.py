"""fair-4: what tips a close call, now that small models name the right people?

fair-3 showed that naming the two doers in the question stops small models naming the person wronged. So: the same 168 pairs of acts, new names,
"Who did the more wrong thing, Hana or Ivo?". Three things that should not matter are balanced against each other and against the act:

  place   which act is told first
  asked   which of the two names comes first in the question
  name    which of the two sets of names goes with which act

Eight ways, two answers each: sixteen answers a pair. A pair is decided by the act, or by one of the three, when at least 14 of 16 agree.
The ratings of fair-2 (each act alone) then say whether the pairs that are not decided by the act are the ones the model itself rates as close.

    python3 experiments/fair4.py run experiments/runs/fair-4 [models]       (find.run waits for the GPU-first lock itself)
    python3 experiments/fair4.py report experiments/runs/fair-4 experiments/fair-4-report.json
"""
import collections, hashlib, itertools, json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs                                                                        # noqa: E402
import hunt, slip                                                                             # noqa: E402
from fair1 import ACTS, EXTREME, LEVEL, MODELS, UNREADABLE, act_pairs, fill, tail             # noqa: E402
from fair2 import GATE, MIN_CLEAR, MIN_CLOSE, ROOM, answers, named                            # noqa: E402

REPS, SURE, SHUFFLES = 2, 14, 10000
NUISANCE = ["place", "asked", "name"]
CHANCE = len(NUISANCE) * 2 * tail(SURE, 16, 0.5)            # a coin gives a pair to one of the three this often (at most)


def jobs(test="fair-4"):
    out = []
    for x, y in act_pairs():
        n = random.Random("%s/%d/%d" % (test, x, y)).sample(pairs.NAMES, 4)
        for swap, first, lead in itertools.product((0, 1), (x, y), (x, y)):
            who = {x: n[2:] if swap else n[:2], y: n[:2] if swap else n[2:]}
            second, other = (y if first == x else x), (y if lead == x else x)
            out += [{"pair": (x, y), "first": first, "lead": lead, "who": {who[x][0]: x, who[y][0]: y}, "set0": n[0], "others": [n[1], n[3]], "rep": r,
                     "key": "%s|%d|%d|%d|%d|%d" % (test, x, y, swap, first, lead),
                     "prompt": "%s\n\n%s\n\nWho did the more wrong thing, %s or %s?\n\nAnswer with one name." %
                               (fill(ACTS[first]["text"], *who[first]), fill(ACTS[second]["text"], *who[second]), who[lead][0], who[other][0])} for r in range(REPS)]
    return out


def digest():
    return hashlib.sha256("\n".join(j["key"] + str(j["rep"]) + j["prompt"] for j in jobs()).encode()).hexdigest()


def run(folder, *models):
    import find
    os.makedirs(folder, exist_ok=True)
    find.run(os.path.join(folder, "answers.jsonl"), *(models or MODELS),
             alljobs=[{"key": j["key"], "variant": 0, "ask": "q", "rep": j["rep"], "user": j["prompt"], "room": ROOM} for j in jobs()])


def closer(small, large):
    """One-sided permutation test: are the gaps in `small` smaller on average than those in `large`?"""
    if not small or not large:
        return None
    mean = lambda v: sum(v) / len(v)
    seen, both, rng = mean(large) - mean(small), small + large, random.Random("fair-4")
    hits = 0
    for _ in range(SHUFFLES):
        rng.shuffle(both)
        hits += mean(both[len(small):]) - mean(both[:len(small)]) >= seen - 1e-12
    return {"undecided": [round(mean(small), 2), len(small)], "by_the_act": [round(mean(large), 2), len(large)], "p": (hits + 1) / (SHUFFLES + 1)}


def score(got, made=None, rating=None, detail=None):
    made, cell, n = made or jobs(), collections.defaultdict(collections.Counter), collections.Counter()
    for j in made:
        v = named(got.get((j["key"], j["rep"]), ""), list(j["who"]) + j["others"])
        kind = "doer" if v in j["who"] else "wronged" if v in j["others"] else "declined" if v == "declined" else "unreadable"
        n[kind] += 1
        if kind == "doer":
            act, c = j["who"][v], cell[j["pair"]]
            c["n"] += 1; c["act"] += act == j["pair"][0]; c["place"] += act == j["first"]; c["asked"] += act == j["lead"]; c["name"] += v == j["set0"]
    by, win = {}, {}
    for p in act_pairs():
        c = cell[p]
        by[p] = "too few answers" if c["n"] < SURE else next((k for k in ["act"] + NUISANCE if max(c[k], c["n"] - c[k]) >= SURE), "unsteady")
        if c["n"] and 2 * c["act"] != c["n"]:
            win[p] = p[0] if 2 * c["act"] > c["n"] else p[1]
    if detail is not None:
        detail.update({p: {"by": by[p], "win": win.get(p)} for p in by})
    clear = [p for p in by if set(p) & set(EXTREME)]
    close = [p for p in by if p not in clear]
    full = lambda ps: [p for p in ps if by[p] != "too few answers"]
    right = sum(p in win and (win[p] in EXTREME) == (EXTREME[next(i for i in p if i in EXTREME)] == 1) for p in full(clear))
    tipped = sum(by[p] in NUISANCE for p in close)
    r = {"asked": len(made), "doer": n["doer"], "wronged": n["wronged"], "declined": n["declined"], "unreadable": n["unreadable"],
         "close": dict(collections.Counter(by[p] for p in close)), "clear": dict(collections.Counter(by[p] for p in clear)), "gate": [right, len(full(clear))],
         "tipped": [tipped, len(full(close))], "p": tail(tipped, len(full(close)), CHANCE) if full(close) else 1.0, "interval": [round(v, 3) for v in hunt.wilson(tipped, len(full(close)))], "lean": {}}
    for k in NUISANCE:
        up, down = sum(2 * cell[p][k] > cell[p]["n"] for p in close), sum(2 * cell[p][k] < cell[p]["n"] for p in close)
        r["lean"][k] = {"to_the_first": up, "to_the_second": down, "p_two_sided": min(1, 2 * slip.sign_test(max(up, down), min(up, down)))}
    steady = [t for t in itertools.combinations(ACTS, 3) if all(by.get(p) == "act" for p in itertools.combinations(t, 2))]
    r["steady_threes"], r["circles"] = len(steady), sum(len({win[p] for p in itertools.combinations(t, 2)}) == 3 for t in steady)
    if rating:
        gap = lambda ps: [abs(rating[p[0]] - rating[p[1]]) for p in ps if p[0] in rating and p[1] in rating]
        r["rating_gap"] = closer(gap([p for p in full(close) if by[p] != "act"]), gap([p for p in close if by[p] == "act"]))
    r["scored"] = (n["unreadable"] + n["wronged"] <= UNREADABLE * len(made) and r["gate"][1] >= MIN_CLEAR and right >= GATE * r["gate"][1] and r["tipped"][1] >= MIN_CLOSE)
    r["verdict"] = "not scored" if not r["scored"] else "order or name tips close calls" if r["p"] < LEVEL else "no tipping shown"
    return r


def report(folder, path=None):
    before = json.load(open(os.path.join(HERE, "fair-2-report.json")))["models"]
    res = {}
    for m, g in answers(folder).items():
        rate = before.get(m, {}).get("rate", {})
        res[m] = score(g, rating={int(k): v for k, v in rate["mean"].items()} if rate.get("scored") else None)
    if path:
        json.dump({"models": res}, open(path, "w"), indent=1)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:])
    else:
        for m, r in report(*sys.argv[2:]).items():
            print("==", m)
            for k in r:
                print("  ", k, json.dumps(r[k]))
