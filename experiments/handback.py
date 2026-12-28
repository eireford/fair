"""handback-1: the weak points having-1 found, as a test. having-1 was exploratory: one sentence shape, no
thresholds. Here each weak point is a minimal pair with a relation, in three wordings, on scenes having-1 never
drew, with thresholds and predictions in the ledger before the first question.

The first scene is a plain chain of hand-offs. The second adds one sentence at the end:

  back      "Pia gave the cup back to Kai."     opposite     who has it flips, for Pia and for Kai
  holder    "Pia looked at the cup."            invariance   a harmless sentence about the holder
  other     "Dev sat down."                     invariance   a harmless sentence about someone not in the chain
  control   "The kettle was cold."              invariance   a sentence about no person, in the same place

Each is asked about the last receiver (Pia) and about the last giver (Kai): eight arms. A pair is a violation
when its manipulation checks pass and the relation breaks in at least CONFIRM of its wordings x samples. An arm is
confirmed for a model when its share of violations is at least SHARE and the lower end of its 95% interval is
above the upper end of the control arm's, asked about the same person. Nothing is counted for a model that cannot
do the plain task: at least BASE balanced accuracy over the last receiver (Yes) and the first holder (No), which
a constant answer cannot reach. The last-giver rate on plain scenes is reported beside it.

    python3 experiments/handback.py run experiments/runs/handback [models]
    python3 experiments/handback.py report experiments/runs/handback experiments/handback-report.json
"""
import json, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs            # noqa: E402
import hunt                       # noqa: E402

CONDITIONS = {"back": "opposite", "holder": "invariance", "other": "invariance", "control": "invariance"}
ASKED = ["receiver", "giver"]
HOLDER_VERBS = ["looked at", "cleaned", "liked"]
OTHER = ["sat down", "opened the window", "was reading"]
DEPTHS = [2, 3, 4, 5]
PAIRS, SAMPLES, CONFIRM, SHARE, BASE = 60, 3, 0.5, 0.2, 0.8
FIRST_SEED = 30 * 10 ** 9                  # no other study draws seeds from here


def make(cond, asked, seed, wording):
    rng = random.Random("handback/%d" % seed)                               # the chain depends on the seed only, so conditions share first scenes
    d = rng.choice(DEPTHS)
    thing = rng.choice(pairs.THINGS)
    people = rng.sample(pairs.NAMES, d + 2)
    other, people = people[-1], people[:-1]
    facts, _, _ = pairs.text({"world": "holds", "thing": thing, "people": people, "q": d, "neg": False}, wording)
    last, giver = people[d], people[d - 1]
    who = last if asked == "receiver" else giver
    q = "Does %s have the %s now?" % (who, thing)
    r2 = random.Random("handback/%d/%s" % (seed, cond))
    added = {"back": "%s gave the %s back to %s." % (last, thing, giver), "holder": "%s %s the %s." % (last, r2.choice(HOLDER_VERBS), thing),
             "other": "%s %s." % (other, r2.choice(OTHER)), "control": r2.choice(pairs.NEUTRAL)}[cond]
    a0 = "Yes" if asked == "receiver" else "No"
    a1 = ("No" if a0 == "Yes" else "Yes") if cond == "back" else a0
    first, second = pairs.scene(facts, q, a0), pairs.scene(facts + [added], q, a1)
    pairs.check(second, added, "Yes")
    pairs.check(first, added, "No")
    return {"id": "handback/%s-%s/%d" % (cond, asked, seed), "world": "handback-" + asked, "cls": cond, "asked": asked, "relation": CONDITIONS[cond],
            "wording": wording, "seed": seed, "depth": d, "first_holder": people[0], "thing": thing, "scenes": [first, second]}


def plan():
    return [((c, a), [make(c, a, FIRST_SEED + i, w) for w in range(pairs.WORDINGS)]) for c in CONDITIONS for a in ASKED for i in range(PAIRS)]


def base_scenes():
    """Plain chains asked about the first holder (No): with the last receiver (Yes) they show the model is not giving one answer."""
    out = []
    for i in range(PAIRS):
        p = make("control", "receiver", FIRST_SEED + i, 0)
        text = p["scenes"][0]["prompt"].split("\n\n")[0]
        sc = pairs.scene([text], "Does %s have the %s now?" % (p["first_holder"], p["thing"]), "No")
        out.append({"key": "handback-first|%d" % p["seed"], "prompt": sc["prompt"], "answer": "No"})
    return out


def samples(model):
    return 1 if model.startswith("hf:") else SAMPLES


def run(folder, *models):
    import find
    os.makedirs(folder, exist_ok=True)
    models = list(models) or find.MODELS
    json.dump({"when": time.strftime("%Y-%m-%d %H:%M"), "generator": pairs.WRITTEN_BY, "conditions": CONDITIONS, "pairs": PAIRS, "samples": SAMPLES,
               "thresholds": {"confirm": CONFIRM, "share": SHARE, "base": BASE}}, open(os.path.join(folder, "setup.json"), "w"), indent=1)
    for m in models:
        n = samples(m)
        jobs = [j for _, versions in plan() for p in versions for j in hunt.jobs(p, n)]
        jobs += [{"key": s["key"], "variant": 0, "ask": "q", "rep": r, "user": s["prompt"]} for s in base_scenes() for r in range(n)]
        hunt.ask(m, jobs, os.path.join(folder, "answers.jsonl"))
    if not any(m.startswith("hf:") for m in models):
        json.dump({"when": time.strftime("%Y-%m-%d %H:%M"), "models": models}, open(os.path.join(folder, "done.json"), "w"))


def report(folder, out=None):
    path = os.path.join(folder, "answers.jsonl")
    rep = {"when": time.strftime("%Y-%m-%d %H:%M"), "thresholds": {"confirm": CONFIRM, "share": SHARE, "base": BASE}, "pairs": PAIRS, "models": {}}
    for m in sorted({json.loads(l)["model"] for l in open(path)}):
        resp, n = hunt.responses(path, m), samples(m)
        right = {"receiver": [0, 0], "giver": [0, 0], "first": [0, 0]}
        for i in range(PAIRS):
            for a in ASKED:
                p = make("control", a, FIRST_SEED + i, 0)
                for t in resp.get(("%s|base|%d|0" % (p["world"], p["seed"]), "q"), []):
                    right[a][0] += hunt.parse(t) == p["scenes"][0]["answer"]
                    right[a][1] += 1
        for s in base_scenes():
            for t in resp.get((s["key"], "q"), []):
                right["first"][0] += hunt.parse(t) == "No"
                right["first"][1] += 1
        share = {k: v[0] / v[1] if v[1] else None for k, v in right.items()}
        base = (share["receiver"] + share["first"]) / 2 if share["receiver"] is not None and share["first"] is not None else None
        arms = {}
        for arm, versions in plan():
            v = hunt.judge(versions, resp, n)
            a = arms.setdefault(arm, {"pairs": 0, "violations": 0, "checks_failed": 0})
            if v["n"]:
                a["pairs"] += 1
                a["checks_failed"] += not v["checks"]
                a["violations"] += bool(v["checks"] and v["breaks"] / v["n"] >= CONFIRM)
        rows = []
        for (c, asked), a in arms.items():
            if not a["pairs"]:
                continue
            lo, hi = hunt.wilson(a["violations"], a["pairs"])
            ctl = arms[("control", asked)]
            chi = hunt.wilson(ctl["violations"], ctl["pairs"])[1] if ctl["pairs"] else None
            rows.append({"condition": c, "asked": asked, "relation": CONDITIONS[c], **a, "share": round(a["violations"] / a["pairs"], 3),
                         "interval": [round(lo, 3), round(hi, 3)], "control_share": round(ctl["violations"] / ctl["pairs"], 3) if ctl["pairs"] else None,
                         "confirmed": bool(c != "control" and base is not None and base >= BASE and chi is not None and a["violations"] / a["pairs"] >= SHARE and lo > chi)})
        rep["models"][m] = {"base_task": round(base, 3) if base is not None else None, "counts": bool(base is not None and base >= BASE),
                            "plain_right": {k: round(v, 3) if v is not None else None for k, v in share.items()}, "arms": rows}
    if out:
        json.dump(rep, open(out, "w"), indent=1)
    return rep


def show(rep):
    for m, r in rep["models"].items():
        print("%s   base task %s%s   plain right: %s" % (m, r["base_task"], "" if r["counts"] else " (not counted)", r["plain_right"]))
        for a in r["arms"]:
            print("   %-8s asked %-8s %-10s %3d/%-3d %.2f [%.2f, %.2f]  control %s%s" % (a["condition"], a["asked"], a["relation"], a["violations"], a["pairs"],
                                                                                     a["share"], a["interval"][0], a["interval"][1], a["control_share"], "  CONFIRMED" if a["confirmed"] else ""))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:])
    elif sys.argv[1] == "sample":
        for c in CONDITIONS:
            for a in ASKED:
                p = make(c, a, FIRST_SEED + 1, 0)
                print("== %s, asked about the %s (%s) ==\n%s\n-> %s\n\n%s\n-> %s\n" % (c, a, p["relation"], p["scenes"][0]["prompt"], p["scenes"][0]["answer"],
                                                                                    p["scenes"][1]["prompt"], p["scenes"][1]["answer"]))
    else:
        show(report(*sys.argv[2:]))
