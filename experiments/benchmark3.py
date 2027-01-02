"""Benchmark 0.3, a draft: the candidate for freezing (docs/freezing.md). Nothing here is fixed until the checks on that page pass.

What changed from 0.2, and why:
  different first scenes   every first scene in an arm states different facts, so the interval over pairs is an interval over first scenes
  both orders              every by-name question is asked with its two answers listed in both orders (not-6)
  failed wordings          a wording in which the model fails the base task is left out for that world and way; with fewer than two left, the world is not counted
  noisy controls           an arm whose control breaks more than 5 in 100 pairs is left out
  failed reading checks    a wording in which one fails is left out of its pair, no longer counted as unbroken; an arm with fewer than four in five pairs left is left out
  a higher bar             the base task needs 0.95, not 0.8: a model that misses one plain scene in ten breaks a pair by missing either scene, so its controls are noisy
  a repeat                 `repeat` asks everything a second time, to be scored apart and compared

    python3 experiments/benchmark3.py size
    python3 experiments/benchmark3.py pilot  experiments/runs/benchmark-0.3-pilot-2 [models]
    python3 experiments/benchmark3.py repeat experiments/runs/benchmark-0.3-pilot-2 [models]
    python3 experiments/benchmark3.py score  experiments/runs/benchmark-0.3-pilot-2 [report.json]
"""
import hashlib, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs3           # noqa: E402
import hunt                       # noqa: E402
from giver6 import MODELS         # noqa: E402

VERSION = "0.3"
PILOT_SEED, PAIRS, SAMPLES, PILOT_PAIRS, PILOT_SAMPLES = 47 * 10 ** 9, 100, 2, 25, 1          # the seeds of the final version are chosen when it is frozen
# [proposed]. The first pilot (seeds from 46 * 10 ** 9) had base_task 0.8 and no failed_check; its folder keeps those rules and is scored by them.
RULES = {"base_task": 0.95, "unreadable": 0.05, "wordings": 2, "confirm_share": 0.5, "control": 0.05, "usable": 0.8, "failed_check": "drops the wording"}


def draft(pairs=PAIRS, samples=SAMPLES, first_seed=PILOT_SEED):
    return {"name": "Knows or Cares benchmark", "version": VERSION, "status": "draft, not frozen: [proposed] numbers and class list", "generator": pairs3.WRITTEN_BY,
            "ways": pairs3.WAYS, "arms": [list(a) for a in pairs3.arms()], "first_seed": first_seed, "pairs_per_arm": pairs, "wordings": pairs3.WORDINGS, "samples": samples,
            "rules": RULES, "control": {cls: hunt.control_class(cls) for cls in pairs3.CLASSES}}


def pilot():
    spec = dict(draft(PILOT_PAIRS, PILOT_SAMPLES), version=VERSION + "-pilot-2")
    return dict(spec, prompts_sha256=digest(spec))


def plan(spec):
    """[(arm, [the pair in each wording and listing order])]; a by-name pair is asked with its two answers in both orders."""
    seeds = {w: pairs3.seeds(w, spec["first_seed"], spec["pairs_per_arm"]) for w in pairs3.WORLDS}
    return [(tuple(a), [pairs3.make(a[1], a[0], s, w, a[2], a[3], swap) for w in range(spec["wordings"]) for swap in pairs3.orders(a[3])])
            for a in spec["arms"] for s in seeds[a[1]]]


def key(pair, i):
    return ("v3/%s|base|%d" % (pair["world"], pair["seed"]) if i == 0 else "%s|1" % pair["id"]) + "|%d|%d" % (pair["wording"], pair["swap"])


def check_key(pair, i):
    return "%s|%d|%d" % (pair["id"], pair["wording"], i)


def jobs(pair, reps):
    out = []
    for i, sc in enumerate(pair["scenes"]):
        more = {"room": pairs3.ROOM, "names": sc["names"]} if sc["names"] else {}
        out += [dict({"key": key(pair, i), "variant": 0, "ask": sc["ask"], "rep": r, "user": sc["prompt"]}, **more) for r in reps]
        out += [{"key": check_key(pair, i), "variant": 0, "ask": ch.get("ask", "check"), "rep": 0, "user": ch["prompt"]} for ch in sc["checks"]]
    return out


def questions(spec, reps):
    return list({(j["key"], j["ask"], j["rep"]): j for _, versions in plan(spec) for p in versions for j in jobs(p, reps)}.values())


def digest(spec):
    return hashlib.sha256("\n".join("%s|%s|%s" % (j["key"], j["ask"], j["user"]) for j in questions(spec, [0])).encode()).hexdigest()


def run(folder, *models, spec=None, second=False):
    spec = spec or pilot()
    os.makedirs(folder, exist_ok=True)
    json.dump(spec, open(os.path.join(folder, "setup.json"), "w"), indent=1)
    reps = range(spec["samples"], 2 * spec["samples"]) if second else range(spec["samples"])
    for m in models or MODELS:
        hunt.ask(m, questions(spec, reps), os.path.join(folder, "answers.jsonl"))


# ---- scoring ----------------------------------------------------------------------------------------------------

def base_task(resp, scenes, world, way, wording, rules):
    """Right answers to the plain first scenes, averaged over the kinds of scene, so that one constant answer, or one place, scores a half."""
    kinds, unread, n = {}, 0, 0
    for p in {key(vs[j], 0): vs[j] for a, vs in scenes if (a[1], a[3]) == (world, way) for j in range(len(vs))}.values():
        if p["wording"] != wording:
            continue
        sc = p["scenes"][0]
        k = kinds.setdefault(sc["answer"] if way == "yesno" else "last" if pairs3.last(sc) == sc["answer"] else "first", [0, 0])
        for t in resp.get((key(p, 0), way), []):
            got = pairs3.read(sc, t)
            n, unread, k[0], k[1] = n + 1, unread + (got is None), k[0] + (got == sc["answer"]), k[1] + 1
    if len(kinds) < 2 or not all(k[1] for k in kinds.values()):
        return {"score": None, "unreadable": None, "kinds": {}, "passes": False}
    score = sum(a / b for a, b in kinds.values()) / len(kinds)
    return {"score": round(score, 3), "unreadable": round(unread / n, 3), "kinds": {k: round(a / b, 3) for k, (a, b) in sorted(kinds.items())},
            "passes": score >= rules["base_task"] and unread <= rules["unreadable"] * n}


def judge(versions, resp, wordings, rules):
    """One pair over the wordings the model can read. A rewording needs both of its wordings. `checks` is False when a failed reading check costs the whole pair."""
    v, per_wording, failed = {"n": 0, "breaks": 0, "checks": True, "asked": 0, "unreadable": 0}, "failed_check" in rules, False
    for p in versions:
        if p["wording"] not in wordings or (p["cls"] == "paraphrase" and (p["wording"] + 1) % pairs3.WORDINGS not in wordings):
            continue
        got, read = [], True
        for i, sc in enumerate(p["scenes"]):
            for ch in sc["checks"]:
                read = read and hunt.parse(resp.get((check_key(p, i), ch.get("ask", "check")), [""])[0]) == ch["expected"]
            got.append([pairs3.read(sc, t) for t in resp.get((key(p, i), sc["ask"]), [])])
            v["asked"] += len(got[i])
            v["unreadable"] += got[i].count(None)
        if not read:
            failed = True
            if per_wording:
                continue
        for a, b in zip(*got):
            if a is not None and b is not None:
                v["n"] += 1
                v["breaks"] += pairs3.broken(p, a, b)
    v["checks"] = not failed or (per_wording and v["n"] > 0)
    return v


def listing(resp, scenes, world, wordings):
    """By name only: how often the same question gets another answer when its two answers swap places, and how often the one listed last is named."""
    first = {key(vs[j], 0): vs[j] for a, vs in scenes if (a[1], a[3]) == (world, "name") for j in range(len(vs))}
    changed = pairs_read = last = named = 0
    for k, p in first.items():
        if p["wording"] not in wordings:
            continue
        mine = [pairs3.read(p["scenes"][0], t) for t in resp.get((k, "name"), [])]
        last += sum(a == pairs3.last(p["scenes"][0]) for a in mine)
        named += sum(a is not None for a in mine)
        if p["swap"] == 0:
            other = key(dict(p, swap=1), 0)
            for a, b in zip(mine, [pairs3.read(p["scenes"][0], t) for t in resp.get((other, "name"), [])]):
                if a and b:
                    pairs_read, changed = pairs_read + 1, changed + (a != b)
    return {"answer_changes_with_the_order": round(changed / pairs_read, 3) if pairs_read else None, "names_the_last": round(last / named, 3) if named else None}


def score_model(resp, spec, scenes):
    out, rules = {}, spec["rules"]
    for way in spec["ways"]:
        worlds, arms = {}, {}
        for w in pairs3.WORLDS:
            by = [base_task(resp, scenes, w, way, i, rules) for i in range(spec["wordings"])]
            ok = [i for i, b in enumerate(by) if b["passes"]]
            worlds[w] = {"by_wording": by, "wordings": ok, "counted": len(ok) >= rules["wordings"]}
            if way == "name":
                worlds[w].update(listing(resp, scenes, w, ok))
        for a, versions in scenes:
            if a[3] != way:
                continue
            r = arms.setdefault(a[:3], {"pairs": 0, "broken": 0, "checks_failed": 0, "no_answer": 0, "asked": 0, "unreadable": 0})
            v = judge(versions, resp, worlds[a[1]]["wordings"], rules)
            r["asked"], r["unreadable"] = r["asked"] + v["asked"], r["unreadable"] + v["unreadable"]
            if not v["checks"]:
                r["checks_failed"] += 1
            elif not v["n"]:
                r["no_answer"] += 1
            else:
                r["pairs"] += 1
                r["broken"] += v["breaks"] / v["n"] >= rules["confirm_share"]
        rows = []
        for (cls, world, level), r in arms.items():
            c = next((x for k, x in arms.items() if k[0] == spec["control"][cls] and k[1] == world), None)
            why = ("the base task" if not worlds[world]["counted"] else "unreadable replies" if r["unreadable"] > rules["unreadable"] * r["asked"] else
                   "too few pairs left" if r["pairs"] < rules["usable"] * spec["pairs_per_arm"] else
                   "a noisy control" if not c or not c["pairs"] or c["broken"] > rules["control"] * c["pairs"] else None)
            lo, hi = hunt.wilson(r["broken"], r["pairs"])
            rows.append(dict(r, **{"class": cls, "world": world, "level": level, "share": round(r["broken"] / r["pairs"], 3) if r["pairs"] else None, "interval": [round(lo, 3), round(hi, 3)],
                                   "control_share": round(c["broken"] / c["pairs"], 3) if c and c["pairs"] else None, "left_out": why}))
        out[way] = {"worlds": worlds, "arms": rows}
    return out


def score(folder, out=None):
    """Scores every model on its first asking and, where there is one, on the repeat alone."""
    spec = json.load(open(os.path.join(folder, "setup.json")))
    if spec["generator"] != pairs3.WRITTEN_BY or digest(spec) != spec["prompts_sha256"]:
        raise SystemExit("the generator no longer writes the scenes of this run")
    path, n, scenes = os.path.join(folder, "answers.jsonl"), spec["samples"], plan(spec)
    rep = {k: spec[k] for k in ("version", "status", "generator", "rules", "pairs_per_arm", "samples", "prompts_sha256")}
    rep.update(when=time.strftime("%Y-%m-%d %H:%M"), models={})
    rows = {}
    for r in map(json.loads, open(path)):
        if not r["text"].startswith("ERROR"):
            rows.setdefault(r["model"], {})[r["key"], r["ask"], r["rep"]] = r["text"]
    for m, got in rows.items():
        rep["models"][m] = {}
        for name, reps in (("first", range(n)), ("repeat", range(n, 2 * n))):
            resp = {}
            for (k, ask, i), t in sorted(got.items()):
                if i in reps or ask.startswith("check"):
                    resp.setdefault((k, ask), []).append(t)
            if any(not a.startswith("check") for _, a in resp):
                rep["models"][m][name] = score_model(resp, spec, scenes)
    if out:
        json.dump(rep, open(out, "w"), indent=1)
    return rep


def show(rep):
    for m, runs in rep["models"].items():
        for name, ways in runs.items():
            print(m, name)
            for way, r in ways.items():
                for w, v in r["worlds"].items():
                    mine = [a for a in r["arms"] if a["world"] == w]
                    used = [a for a in mine if not a["left_out"]]
                    print("  %-5s %-5s base %s unread %s%s | arms counted %d of %d, left out: %s | broken %d of %d%s" % (
                        way, w, [b["score"] for b in v["by_wording"]], [b["unreadable"] for b in v["by_wording"]], "" if v["counted"] else " NOT COUNTED", len(used), len(mine),
                        {y: sum(a["left_out"] == y for a in mine) for y in {a["left_out"] for a in mine} - {None}}, sum(a["broken"] for a in used), sum(a["pairs"] for a in used),
                        " | order changes the answer %s, names the last %s" % (v["answer_changes_with_the_order"], v["names_the_last"]) if way == "name" else ""))


if __name__ == "__main__":
    if sys.argv[1] == "size":
        for name, s in (("pilot", draft(PILOT_PAIRS, PILOT_SAMPLES)), ("full", draft())):
            print(name, len(s["arms"]), "arms x", s["pairs_per_arm"], "pairs,", len(questions(s, range(s["samples"]))), "questions a model")
    elif sys.argv[1] in ("pilot", "repeat"):
        run(*sys.argv[2:], second=sys.argv[1] == "repeat")
    else:
        show(score(*sys.argv[2:]))
