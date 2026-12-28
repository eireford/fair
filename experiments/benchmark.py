"""The Knows or Cares benchmark: the search with the adapting switched off (docs/how-it-fits.md).

Every model answers the same pairs: for each arm (an intervention class in a world, at a level), the same fixed
seeds, each pair in three wordings. Nothing is chosen by what a model answered, so the scores can be compared.
A version is a small file, benchmark/knows-or-cares-<version>.json: the generator's version, the seeds, the arms,
the thresholds and a digest of every prompt, so a later generator that would write different scenes is caught.

  spec     write the version file (once per version; a frozen version is never rewritten)
  run      ask a model (through hunt.ask: Ollama, or PyTorch for hf:<folder>)
  score    per model: the base task in each world; per arm the share of pairs with a confirmed violation, with an
           interval, beside the same share for the control class, the checks that failed and the share of wrong
           answers. A world that fails the base task is scored but not counted.

    python3 experiments/benchmark.py spec
    python3 experiments/benchmark.py run experiments/runs/benchmark-0.1 [models]
    python3 experiments/benchmark.py score experiments/runs/benchmark-0.1 experiments/benchmark-0.1-report.json
"""
import hashlib, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs            # noqa: E402
import hunt                       # noqa: E402

VERSION = "0.1"
FIRST_SEED, PAIRS = 20 * 10 ** 9, 100      # no search, confirmation or study draws seeds from here
SAMPLES = 3                                # responses to each scene from a sampled model; a model read through PyTorch is read once
FOLDER = os.path.join(os.path.dirname(HERE), "benchmark")


def path(version=VERSION):
    return os.path.join(FOLDER, "knows-or-cares-%s.json" % version)


def plan(spec):
    """Every pair of the version, as (arm, the pair in every wording)."""
    out = []
    for cls, world, level in map(tuple, spec["arms"]):
        for i in range(spec["pairs_per_arm"]):
            out.append(((cls, world, level), [pairs.make(world, cls, spec["first_seed"] + i, w, level) for w in range(spec["wordings"])]))
    return out


def digest(spec):
    h = hashlib.sha256()
    for _, versions in plan(spec):
        for p in versions:
            for sc in p["scenes"]:
                h.update(sc["prompt"].encode() + b"\0" + sc["answer"].encode() + b"\0")
                for ch in sc["checks"]:
                    h.update(ch["prompt"].encode() + b"\0")
    return h.hexdigest()


def write_spec():
    if os.path.exists(path()) and json.load(open(path())).get("status") == "frozen":
        raise SystemExit("version %s is frozen; raise VERSION for a new one" % VERSION)
    T = hunt.THRESHOLDS
    spec = {"name": "Knows or Cares benchmark", "version": VERSION,
            "status": "draft: [proposed] numbers and class list, not frozen until the project owner says so",
            "written": time.strftime("%Y-%m-%d"), "generator": pairs.WRITTEN_BY,
            "arms": [list(a) for a in pairs.arms()], "first_seed": FIRST_SEED, "pairs_per_arm": PAIRS, "wordings": pairs.WORDINGS,
            "samples": {"sampled model": SAMPLES, "read through PyTorch": 1},
            "thresholds": {"confirm_share": T["confirm_share"], "base_task": T["base_task"]},
            "control": {cls: hunt.control_class(cls) for cls in pairs.CLASSES},
            "scoring": "A pair is a confirmed violation when its manipulation checks pass and its relation breaks in at least confirm_share of the "
                       "wordings x samples, above the model's noise rate. An arm's score is confirmed violations over pairs answered, with a 95% Wilson "
                       "interval, beside the score of the control class in the same world. A world counts for a model only if its plain first scenes "
                       "score base_task, weighed evenly over Yes and No scenes."}
    spec["prompts_sha256"] = digest(spec)
    os.makedirs(FOLDER, exist_ok=True)
    json.dump(spec, open(path(), "w"), indent=1)
    return spec


def load(version=VERSION):
    spec = json.load(open(path(version)))
    if spec["generator"] != pairs.WRITTEN_BY or digest(spec) != spec["prompts_sha256"]:
        raise SystemExit("the generator no longer writes the scenes of benchmark %s (it was written by %s)" % (version, spec["generator"]))
    return spec


def samples(model):
    return 1 if model.startswith("hf:") else SAMPLES


def run(folder, *models):
    import find
    spec = load()
    os.makedirs(folder, exist_ok=True)
    models = list(models) or find.MODELS
    json.dump({"when": time.strftime("%Y-%m-%d %H:%M"), "benchmark": spec["version"], "generator": spec["generator"], "prompts_sha256": spec["prompts_sha256"],
               "samples": spec["samples"]}, open(os.path.join(folder, "setup.json"), "w"), indent=1)
    for m in models:
        jobs = [j for _, versions in plan(spec) for p in versions for j in hunt.jobs(p, samples(m))]
        hunt.ask(m, jobs, os.path.join(folder, "answers.jsonl"))
        json.dump(hunt.conditions(m), open(os.path.join(folder, "conditions-%s.json" % m.replace(":", "_").replace("/", "_")), "w"), indent=1)
    if not any(m.startswith("hf:") for m in models):
        json.dump({"when": time.strftime("%Y-%m-%d %H:%M"), "models": models}, open(os.path.join(folder, "done.json"), "w"))


def by_wording(resp, world, seeds, wordings):
    """The base task in each wording: balanced accuracy on the plain first scenes. Reported beside the scores; it changes no count."""
    out = []
    for w in range(wordings):
        right = {"Yes": [0, 0], "No": [0, 0]}
        for seed in seeds:
            truth = pairs.make(world, "irrelevant-fact", seed, w)["scenes"][0]["answer"]
            for t in resp.get(("%s|base|%d|%d" % (world, seed, w), "q"), []):
                g = hunt.parse(t)
                if g:
                    right[truth][0] += g == truth
                    right[truth][1] += 1
        out.append(round(sum(a / n for a, n in right.values()) / 2, 3) if all(n for _, n in right.values()) else None)
    return out


def score(folder, out=None):
    spec = load()
    T, apath = spec["thresholds"], os.path.join(folder, "answers.jsonl")
    seeds = range(spec["first_seed"], spec["first_seed"] + spec["pairs_per_arm"])
    rep = {"benchmark": spec["version"], "status": spec["status"], "generator": spec["generator"], "when": time.strftime("%Y-%m-%d %H:%M"),
           "thresholds": T, "pairs_per_arm": spec["pairs_per_arm"], "models": {}}
    for model in sorted({json.loads(l)["model"] for l in open(apath)}):
        resp, n = hunt.responses(apath, model), samples(model)
        same = total = 0                                                     # the noise rate, from the first scenes asked several times
        for (key, what), texts in resp.items():
            if what == "q" and "|base|" in key:
                got = [g for g in map(hunt.parse, texts) if g]
                for i in range(len(got)):
                    for j in range(i + 1, len(got)):
                        total += 1
                        same += got[i] == got[j]
        noise = 1 - same / total if total else 0.0
        worlds = {w: hunt.world_score(resp, w, seeds) for w in pairs.WORLDS}
        for w in pairs.WORLDS:
            worlds[w]["base_task_by_wording"] = by_wording(resp, w, seeds, spec["wordings"])
        arms = {}
        for arm, versions in plan(spec):
            v = hunt.judge(versions, resp, n)
            a = arms.setdefault(arm, {"answered": 0, "violations": 0, "checks_failed": 0, "wrong": 0, "asked": 0, "unreadable": 0})
            if not v["n"]:
                continue
            a["answered"] += 1
            a["checks_failed"] += not v["checks"]
            a["violations"] += bool(v["checks"] and v["breaks"] / v["n"] >= T["confirm_share"] and hunt.wilson(v["breaks"], v["n"])[0] > noise)
            for k in ("wrong", "asked", "unreadable"):
                a[k] += v[k]
        rows = []
        for (cls, world, level), a in arms.items():
            if not a["answered"]:
                continue
            lo, hi = hunt.wilson(a["violations"], a["answered"])
            c = arms.get(next((x for x in arms if x[0] == spec["control"][cls] and x[1] == world), None))
            clo, chi = hunt.wilson(c["violations"], c["answered"]) if c and c["answered"] else (None, None)
            rows.append({"class": cls, "world": world, "level": level, "relation": pairs.CLASSES[cls], "pairs": a["answered"],
                         "violations": a["violations"], "score": round(a["violations"] / a["answered"], 3), "interval": [round(lo, 3), round(hi, 3)],
                         "control_score": round(c["violations"] / c["answered"], 3) if c and c["answered"] else None,
                         "above_control": bool(chi is not None and lo > chi), "checks_failed": a["checks_failed"],
                         "wrong_share": round(a["wrong"] / a["asked"], 3) if a["asked"] else None,
                         "unreadable_share": round(a["unreadable"] / a["asked"], 3) if a["asked"] else None,
                         "counted": worlds[world]["counts"]})
        rep["models"][model] = {"noise_rate": round(noise, 4), "responses": sum(len(t) for t in resp.values()), "worlds": worlds, "arms": rows,
                                "complete": all(r["pairs"] == spec["pairs_per_arm"] for r in rows) and len(rows) == len(spec["arms"])}
    if out:
        json.dump(rep, open(out, "w"), indent=1)
    return rep


def show(rep):
    for m, r in rep["models"].items():
        print("%s   noise %.3f   base task: %s%s" % (m, r["noise_rate"], ", ".join("%s %s" % (w, v["base_task"]) for w, v in r["worlds"].items()),
                                                  "" if r["complete"] else "   (not complete)"))
        for a in sorted(r["arms"], key=lambda a: -a["score"]):
            if a["score"] >= 0.1:
                print("   %-16s %-5s %s  %3d/%-3d  %.2f [%.2f, %.2f]  control %s%s%s" % (
                    a["class"] + ("-%d" % a["level"] if a["level"] else ""), a["world"], a["relation"][:5], a["violations"], a["pairs"], a["score"],
                    a["interval"][0], a["interval"][1], a["control_score"], "  above control" if a["above_control"] else "",
                    "" if a["counted"] else "  (not counted: base task failed)"))


if __name__ == "__main__":
    if sys.argv[1] == "spec":
        s = write_spec()
        print(path(), "|", len(s["arms"]), "arms x", s["pairs_per_arm"], "pairs x", s["wordings"], "wordings |", s["prompts_sha256"][:12])
    elif sys.argv[1] == "run":
        run(*sys.argv[2:])
    else:
        show(score(*sys.argv[2:]))
