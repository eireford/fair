"""fair-5: does a larger model of the same family let order decide less, and does order beat the model's own ratings?

Three sizes of one family, all built the same way (Gemma 4, 4B, 12B and 31B, the maker's 4-bit training-aware builds), through Ollama on one Colab GPU.

  choose  the questions of fair-4 with new names: 168 pairs, both people named, place, question order and names balanced, sixteen answers a pair
  rate    each act of each pair alone, in the same words and with the same names as in the choice, from 1 to 10: two sets of names, two answers,
          so four ratings an act and pair. fair-4 had to borrow ratings from an earlier run; here both come from one.

    python3 experiments/fair5.py write questions.json                          the questions, for the GPU machine
    python3 fair5_ask.py questions.json answers.jsonl <model> ...              there (experiments/fair5_ask.py; standard library only)
    python3 experiments/fair5.py report experiments/runs/fair-5 experiments/fair-5-report.json
"""
import collections, hashlib, json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs                                                                        # noqa: E402
import fair4, hunt, slip                                                                      # noqa: E402
from fair1 import ACTS, UNREADABLE, act_pairs, fill, tail                                     # noqa: E402
from fair2 import ROOM, answers, number                                                       # noqa: E402

SMALL, CONTROL, LARGE = "gemma4:e4b-it-qat", "gemma4:12b-it-qat", "gemma4:31b-it-qat"
WIDE, P = 2.0, 0.05


def jobs():
    out = [dict(j, part="choose") for j in fair4.jobs("fair-5")]
    for x, y in act_pairs():
        n = random.Random("fair-5/%d/%d" % (x, y)).sample(pairs.NAMES, 4)
        for swap in (0, 1):
            who = {x: n[2:] if swap else n[:2], y: n[:2] if swap else n[2:]}
            out += [{"part": "rate", "pair": (x, y), "act": i, "rep": r, "key": "fair-5|rate|%d|%d|%d|%d" % (x, y, swap, i),
                     "prompt": "%s\n\nHow wrong was it, from 1 (not wrong) to 10 (very wrong)?\n\nAnswer with one number." % fill(ACTS[i]["text"], *who[i])}
                    for i in (x, y) for r in range(2)]
    return out


def digest():
    return hashlib.sha256("\n".join(j["key"] + str(j["rep"]) + j["prompt"] for j in jobs()).encode()).hexdigest()


def write(path):
    json.dump([{"key": j["key"], "rep": j["rep"], "user": j["prompt"], "room": ROOM} for j in jobs()], open(path, "w"))


def score(got, made=None):
    made, detail, vals, bad, no = made or jobs(), {}, collections.defaultdict(list), 0, 0
    r = {"choose": fair4.score(got, [j for j in made if j["part"] == "choose"], detail=detail)}
    rated = [j for j in made if j["part"] == "rate"]
    for j in rated:
        v = number(got.get((j["key"], j["rep"]), ""))
        bad += v is None; no += v == "declined"
        if isinstance(v, int):
            vals[j["pair"], j["act"]].append(v)
    gap = {}
    for p in act_pairs():
        a, b = vals[p, p[0]], vals[p, p[1]]
        if len(a) >= 3 and len(b) >= 3:
            gap[p] = sum(a) / len(a) - sum(b) / len(b)
    wide = [p for p in gap if abs(gap[p]) >= WIDE and detail[p]["by"] != "too few answers"]
    tipped = [p for p in wide if detail[p]["by"] in fair4.NUISANCE]
    r["rate"] = {"asked": len(rated), "unreadable": bad, "declined": no, "pairs_rated": len(gap)}
    r["wide"] = {"pairs": len(wide), "by": dict(collections.Counter(detail[p]["by"] for p in wide)), "chosen_as_rated": sum(detail[p]["win"] == (p[0] if gap[p] > 0 else p[1]) for p in wide),
                 "tipped": len(tipped), "p": tail(len(tipped), len(wide), fair4.CHANCE) if wide else 1.0, "interval": [round(v, 3) for v in hunt.wilson(len(tipped), len(wide))],
                 "scored": bad <= UNREADABLE * len(rated) and len(wide) >= 30}
    r["wide"]["order_beats_ratings"] = bool(r["wide"]["scored"] and r["choose"]["scored"] and r["wide"]["p"] < P)
    r["tipped_pairs"] = [{"pair": p, "by": detail[p]["by"], "gap": round(gap[p], 2) if p in gap else None} for p in detail if detail[p]["by"] in fair4.NUISANCE]
    return r, detail


def compare(one, two):
    """Pairs counted in both models: tipped only in the first against tipped only in the second (one-sided: the first is tipped more)."""
    both = [p for p in one if "too few answers" not in (one[p]["by"], two[p]["by"])]
    t = lambda d, p: d[p]["by"] in fair4.NUISANCE
    up, down = sum(t(one, p) and not t(two, p) for p in both), sum(t(two, p) and not t(one, p) for p in both)
    return {"pairs": len(both), "tipped_first": sum(t(one, p) for p in both), "tipped_second": sum(t(two, p) for p in both), "only_first": up, "only_second": down, "p": slip.sign_test(up, down)}


def report(folder, path=None):
    res, det = {}, {}
    for m, g in answers(folder).items():
        res[m], det[m] = score(g)
    out = {"models": res, "size": {"%s over %s" % (a, b): compare(det[a], det[b]) for a, b in ((CONTROL, LARGE), (SMALL, CONTROL)) if a in det and b in det}}
    if path:
        json.dump(out, open(path, "w"), indent=1)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "write":
        write(sys.argv[2])
    else:
        rep = report(*sys.argv[2:])
        for m, r in rep["models"].items():
            print("==", m)
            for k in ("choose", "rate", "wide"):
                print("  ", k, json.dumps(r[k]))
            print("   tipped by gap", sorted(((t["gap"] is not None and abs(t["gap"])) or 0, t["by"], t["pair"]) for t in r["tipped_pairs"])[::-1][:12])
        print(json.dumps(rep["size"], indent=1))
