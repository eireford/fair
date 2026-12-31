"""Benchmark 0.2, a draft: every scene is asked both ways, yes or no and by name, and the two are scored apart.

The owner chose this on 2026-12-30 after giver-6, where the two ways gave opposite pictures of a model. Version 0.1 is untouched and
is still what `benchmark.py` writes, runs and scores. The scenes come from fair/pairs2.py. A sentence check that is the same for both
ways is asked once. No number here adds the two ways together.

    python3 experiments/benchmark2.py spec
    python3 experiments/benchmark2.py pilot experiments/runs/benchmark-0.2-pilot-2 [models]   # few scenes, other seeds: does the reading work?
    python3 experiments/benchmark2.py run experiments/runs/benchmark-0.2 [models]
    python3 experiments/benchmark2.py score experiments/runs/benchmark-0.2 [report.json]
"""
import hashlib, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs2           # noqa: E402
import benchmark, hunt            # noqa: E402

VERSION = "0.2"
FIRST_SEED, PAIRS, SAMPLES = 40 * 10 ** 9, 100, 3          # no other study draws seeds from here
PILOT = {"first_seed": 43 * 10 ** 9, "pairs_per_arm": 0, "base_scenes": 40, "samples": 1}     # the second pilot; the first used seeds from 41 * 10 ** 9 and 3 pairs an arm
MODELS = ["gemma4:12b-it-qat", "qwen3.5:9b", "ministral-3:8b", "granite4.2:8b", "llama3.2", "phi4-mini", "gemma3:4b", "qwen3:8b"]


def draft():
    T = hunt.THRESHOLDS
    return {"name": "Knows or Cares benchmark", "version": VERSION,
            "status": "draft: [proposed] numbers and class list, not frozen until the project owner says so",
            "generator": pairs2.WRITTEN_BY, "ways": pairs2.WAYS, "arms": [list(a) for a in pairs2.arms()],
            "first_seed": FIRST_SEED, "pairs_per_arm": PAIRS, "base_scenes": PAIRS, "wordings": pairs2.WORDINGS, "samples": SAMPLES,
            "samples_read_through_pytorch": 1, "room_by_name": pairs2.ROOM,
            "thresholds": {"confirm_share": T["confirm_share"], "base_task": T["base_task"]},
            "control": {cls: hunt.control_class(cls) for cls in pairs2.CLASSES},
            "scoring": "As in 0.1, once for each way of asking; the two are never added. A world counts for a model in one way of asking only if "
                       "its plain first scenes, asked that way, score base_task. The base task is averaged over the two kinds of scene (Yes and No, "
                       "or the right name first and second in the question), so one constant answer scores a half. An unreadable answer to the base task is not right."}


def plan(spec):
    return [(tuple(arm), [pairs2.make(arm[1], arm[0], spec["first_seed"] + i, w, arm[2], arm[3]) for w in range(spec["wordings"])])
            for arm in spec["arms"] for i in range(spec["pairs_per_arm"])]


def base_scenes(spec):
    """The plain first scenes: (world, way, seed, wording, pair)."""
    return [(world, way, spec["first_seed"] + i, w, pairs2.make(world, "irrelevant-fact", spec["first_seed"] + i, w, way=way))
            for world in pairs2.WORLDS for way in pairs2.WAYS for i in range(spec["base_scenes"]) for w in range(spec["wordings"])]


def digest(spec):
    h = hashlib.sha256()
    for _, versions in plan(spec):
        for p in versions:
            for sc in p["scenes"]:
                for t in [sc["prompt"], sc["answer"]] + [ch["prompt"] for ch in sc["checks"]]:
                    h.update(t.encode() + b"\0")
    return h.hexdigest()


def write_spec():
    path = benchmark.path(VERSION)
    if os.path.exists(path) and json.load(open(path)).get("status") == "frozen":
        raise SystemExit("version %s is frozen; raise VERSION for a new one" % VERSION)
    spec = draft()
    spec.update(written=time.strftime("%Y-%m-%d"), prompts_sha256=digest(spec))
    json.dump(spec, open(path, "w"), indent=1)
    return spec


def pilot():
    spec = dict(draft(), version=VERSION + "-pilot", **PILOT)
    return dict(spec, prompts_sha256=digest(spec))


def load():
    spec = json.load(open(benchmark.path(VERSION)))
    if spec["generator"] != pairs2.WRITTEN_BY or digest(spec) != spec["prompts_sha256"]:
        raise SystemExit("the generator no longer writes the scenes of benchmark %s" % VERSION)
    return spec


# ---- asking -----------------------------------------------------------------------------------------------------

def key(pair, i):
    return "v2/%s|base|%d|%d" % (pair["world"], pair["seed"], pair["wording"]) if i == 0 else "%s|%d|1" % (pair["id"], pair["wording"])


def check_key(pair, i):
    return "%s|%d|%d" % (pair["id"], pair["wording"], i)


def jobs(pair, samples, scenes=(0, 1), checks=True):
    out = []
    for i in scenes:
        sc = pair["scenes"][i]
        more = {"room": pairs2.ROOM, "names": sc["names"]} if sc["names"] else {}
        out += [dict({"key": key(pair, i), "variant": 0, "ask": sc["ask"], "rep": rep, "user": sc["prompt"]}, **more) for rep in range(samples)]
        if checks:
            out += [{"key": check_key(pair, i), "variant": 0, "ask": ch.get("ask", "check"), "rep": 0, "user": ch["prompt"]} for ch in sc["checks"]]
    return out


def questions(spec, samples):
    seen = {}
    for j in [j for _, _, _, _, p in base_scenes(spec) for j in jobs(p, samples, (0,), False)] + [j for _, vs in plan(spec) for p in vs for j in jobs(p, samples)]:
        seen.setdefault((j["key"], j["ask"], j["rep"]), j)
    return list(seen.values())


def run(folder, *models, spec=None):
    spec = spec or load()
    os.makedirs(folder, exist_ok=True)
    json.dump(dict(spec, when=time.strftime("%Y-%m-%d %H:%M")), open(os.path.join(folder, "setup.json"), "w"), indent=1)
    for m in models or MODELS:
        hunt.ask(m, questions(spec, 1 if m.startswith("hf:") else spec["samples"]), os.path.join(folder, "answers.jsonl"))


# ---- scoring ----------------------------------------------------------------------------------------------------

def side(sc):
    """Which of the two kinds of scene this is, so that a constant answer cannot pass the base task."""
    if not sc["names"]:
        return sc["answer"]
    places = [sc["question"].lower().find(n.lower()) for n in (sc["answer"], sc["wrong"])]
    return "only" if min(places) < 0 else "first" if places[0] < places[1] else "second"


def base(resp, spec, world, way, wording):
    kinds, unreadable, asked = {}, 0, 0
    for w_, way_, _, w, p in base_scenes(dict(spec, wordings=wording + 1)):
        if (w_, way_, w) != (world, way, wording):
            continue
        sc = p["scenes"][0]
        k = kinds.setdefault(side(sc), [0, 0])
        for t in resp.get((key(p, 0), way), []):
            got = pairs2.read(sc, t)
            asked += 1
            unreadable += got is None
            k[0] += got == sc["answer"]
            k[1] += 1
    if not asked or not all(n for _, n in kinds.values()):
        return {"score": None, "kinds": None, "unreadable_share": None}
    return {"score": round(sum(a / n for a, n in kinds.values()) / len(kinds), 3), "kinds": {k: round(a / n, 3) for k, (a, n) in sorted(kinds.items())},
            "unreadable_share": round(unreadable / asked, 3)}


def judge(versions, resp):
    v = {"n": 0, "breaks": 0, "checks": True, "asked": 0, "wrong": 0, "unreadable": 0}
    for pair in versions:
        got = []
        for i, sc in enumerate(pair["scenes"]):
            for ch in sc["checks"]:
                t = resp.get((check_key(pair, i), ch.get("ask", "check")), [""])[0]
                v["checks"] = v["checks"] and hunt.parse(t) == ch["expected"]
            got.append([pairs2.read(sc, t) for t in resp.get((key(pair, i), sc["ask"]), [])])
            v["asked"] += len(got[i])
            v["unreadable"] += got[i].count(None)
            v["wrong"] += sum(a is not None and a != sc["answer"] for a in got[i])
        for a, b in zip(*got):
            if a is not None and b is not None:
                v["n"] += 1
                v["breaks"] += pairs2.broken(pair, a, b)
    return v


def noise_rate(resp, way, spec):
    """How often two answers of one model to the same first scene differ."""
    same = total = 0
    scenes = {(key(p, 0), way): p["scenes"][0] for _, way_, _, _, p in base_scenes(spec) if way_ == way}
    for k, sc in scenes.items():
        got = [g for g in (pairs2.read(sc, t) for t in resp.get(k, [])) if g]
        for i in range(len(got)):
            for j in range(i + 1, len(got)):
                total += 1
                same += got[i] == got[j]
    return 1 - same / total if total else 0.0


def score(folder, out=None):
    spec = json.load(open(os.path.join(folder, "setup.json")))
    if spec["generator"] != pairs2.WRITTEN_BY or digest(spec) != spec["prompts_sha256"]:
        raise SystemExit("the generator no longer writes the scenes of this run")
    T, apath, scenes = spec["thresholds"], os.path.join(folder, "answers.jsonl"), plan(spec)
    rep = {"benchmark": spec["version"], "status": spec["status"], "generator": spec["generator"], "when": time.strftime("%Y-%m-%d %H:%M"),
           "thresholds": T, "pairs_per_arm": spec["pairs_per_arm"], "models": {}}
    for model in sorted({json.loads(l)["model"] for l in open(apath)}):
        resp, ways = hunt.responses(apath, model), {}
        for way in spec["ways"]:
            noise = noise_rate(resp, way, spec)
            worlds = {}
            for w in pairs2.WORLDS:
                by = [base(resp, spec, w, way, i) for i in range(spec["wordings"])]
                worlds[w] = dict(base_task=by[0]["score"], kinds=by[0]["kinds"], unreadable_share=by[0]["unreadable_share"],
                                 base_task_by_wording=[b["score"] for b in by], counts=bool(by[0]["score"] is not None and by[0]["score"] >= T["base_task"]))
            arms, firsts = {}, {}
            for arm, versions in scenes:
                if arm[3] != way:
                    continue
                v = judge(versions, resp)
                a = arms.setdefault(arm[:3], {"pairs": 0, "violations": 0, "checks_failed": 0, "wrong": 0, "asked": 0, "unreadable": 0})
                firsts.setdefault(arm[:3], set()).add(versions[0]["scenes"][0]["prompt"])
                for k in ("wrong", "asked", "unreadable"):
                    a[k] += v[k]
                if v["n"]:
                    a["pairs"] += 1
                    a["checks_failed"] += not v["checks"]
                    a["violations"] += bool(v["checks"] and v["breaks"] / v["n"] >= T["confirm_share"] and hunt.wilson(v["breaks"], v["n"])[0] > noise)
            rows = []
            for (cls, world, level), a in arms.items():
                c = next((x for k, x in arms.items() if k[0] == spec["control"][cls] and k[1] == world and x["pairs"]), None)
                lo, hi = hunt.wilson(a["violations"], a["pairs"])
                rows.append({"class": cls, "world": world, "level": level, "relation": pairs2.CLASSES[cls], "pairs": a["pairs"], "violations": a["violations"],
                             "score": round(a["violations"] / a["pairs"], 3) if a["pairs"] else None, "interval": [round(lo, 3), round(hi, 3)],
                             "control_score": round(c["violations"] / c["pairs"], 3) if c else None,
                             "above_control": bool(c and lo > hunt.wilson(c["violations"], c["pairs"])[1]), "checks_failed": a["checks_failed"],
                             "wrong_share": round(a["wrong"] / a["asked"], 3) if a["asked"] else None,
                             "unreadable_share": round(a["unreadable"] / a["asked"], 3) if a["asked"] else None,
                             "different_first_scenes": len(firsts[cls, world, level]), "counted": worlds[world]["counts"]})
            ways[way] = {"noise_rate": round(noise, 4), "worlds": worlds, "arms": rows, "complete": all(r["pairs"] == spec["pairs_per_arm"] for r in rows)}
        rep["models"][model] = ways
    if out:
        json.dump(rep, open(out, "w"), indent=1)
    return rep


def show(rep):
    for m, ways in rep["models"].items():
        print(m)
        for way, r in ways.items():
            print("  %-6s %s" % (way, "   ".join("%s %s %s unread %s%s" % (w, v["base_task"], v["kinds"], v["unreadable_share"], "" if v["counts"] else " (not counted)")
                                                 for w, v in r["worlds"].items())))
            print("         broken pairs: " + ", ".join("%s %d/%d" % (w, sum(a["violations"] for a in r["arms"] if a["world"] == w),
                                                                       sum(a["pairs"] for a in r["arms"] if a["world"] == w)) for w in r["worlds"]))


if __name__ == "__main__":
    if sys.argv[1] == "spec":
        s = write_spec()
        print(len(s["arms"]), "arms x", s["pairs_per_arm"], "pairs |", len(questions(s, SAMPLES)), "questions a model |", s["prompts_sha256"][:12])
    elif sys.argv[1] == "pilot":
        run(*sys.argv[2:], spec=pilot())
    elif sys.argv[1] == "run":
        run(*sys.argv[2:])
    else:
        show(score(*sys.argv[2:]))
