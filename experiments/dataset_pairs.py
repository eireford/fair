"""The dataset's tables for the stage with computed answers (docs/how-it-fits.md): minimal pairs, their raw
responses, the failure types the search established, and the benchmark. Called by dataset.build.

  pairs.jsonl.gz           a minimal pair in one wording: both scenes, class, relation, computed answers, checks, seed
  plain_scenes.jsonl.gz    a single scene from a sweep with no pairing (depth, shortcut, having): text, computed answer, role
  pair_answers.jsonl.gz    one response to one scene or check, from any model; joins to the two tables above on `key`
  failure_types.jsonl      a model and a cell (a class in a world): status, confirmed count, break rate, control rate
  benchmark.jsonl          a pair of a benchmark version (the comparable part), and benchmark_scores.jsonl once it has run
"""
import gzip, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs            # noqa: E402
import find, hunt, benchmark, depth, shortcut, having     # noqa: E402

RUNS = {  # study -> folders of raw answers under the runs folder
    "search": ["hunt", "hunt-hf"], "benchmark-" + benchmark.VERSION: ["benchmark-" + benchmark.VERSION, "benchmark-%s-hf" % benchmark.VERSION],
    "depth": ["depth", "depth-hf"], "shortcut": ["shortcut", "shortcut-hf"], "having": ["having", "having-hf"]}


def pair_row(source, p):
    first, second = p["scenes"]
    return {"source": source, "id": p["id"], "wording": p["wording"], "world": p["world"], "class": p["cls"], "level": p["level"],
            "relation": p["relation"], "seed": p["seed"], "setting": p["setting"], "written_by": p["written_by"],
            "first_key": "%s|base|%d|%d" % (p["world"], p["seed"], p["wording"]), "second_key": "%s|%d|1" % (p["id"], p["wording"]),
            "checks_key_first": "%s|%d|0" % (p["id"], p["wording"]),
            "first_prompt": first["prompt"], "first_answer": first["answer"], "second_prompt": second["prompt"], "second_answer": second["answer"],
            "checks": [{"scene": i, "ask": "check%d" % c, "prompt": ch["prompt"], "expected": ch["expected"]}
                       for i, sc in enumerate(p["scenes"]) for c, ch in enumerate(sc["checks"])]}


def all_pairs(runs):
    """Benchmark pairs, then every pair the search drew or the confirmation asked, once each."""
    seen = set()

    def once(source, world, cls, seed, w, level):
        p = pairs.make(world, cls, seed, w, level)
        if p and (p["id"], w) not in seen:
            seen.add((p["id"], w))
            return pair_row(source, p)

    if os.path.exists(benchmark.path()):
        spec = benchmark.load()
        for _, versions in benchmark.plan(spec):
            for p in versions:
                seen.add((p["id"], p["wording"]))
                yield pair_row("benchmark-" + spec["version"], p)
    for folder in RUNS["search"]:
        ppath, cpath = os.path.join(runs, folder, "pulls.jsonl"), os.path.join(runs, folder, "confirm.jsonl")
        if os.path.exists(ppath):
            for r in map(json.loads, open(ppath)):
                row = once("search", r["world"], r["cls"], r["seed"], 0, r["level"])
                if row:
                    yield row
        if os.path.exists(cpath):
            for r in map(json.loads, open(cpath)):
                for w in range(pairs.WORDINGS):
                    row = once("confirmation", r["world"], r["cls"], int(r["id"].rsplit("/", 1)[1]), w, r["level"])
                    if row:
                        yield row
                if r["kind"] == "fresh":                                      # the control pair asked beside every fresh pair
                    row = once("control", r["world"], hunt.control_class(r["cls"]), int(r["id"].rsplit("/", 1)[1]), 0, None)
                    if row:
                        yield row
    for world in pairs.WORLDS:                                               # the base task: plain first scenes asked before the search
        for seed in hunt.BASE_SEEDS:
            row = once("base task", world, "irrelevant-fact", seed, 0, None)
            if row:
                yield row


def plain_scenes():
    for s in depth.scenes():
        yield {"study": "depth", "key": s["key"], "world": s["world"], "condition": None, "role": None, "depth": s["depth"],
               "hand_offs_back": s["back"], "prompt": s["prompt"], "answer": s["answer"]}
    for s in shortcut.scenes():
        yield {"study": "shortcut", "key": s["key"], "world": s["world"], "condition": s["condition"], "role": s["role"], "depth": s["depth"],
               "hand_offs_back": None, "prompt": s["prompt"], "answer": s["answer"]}
    for s in having.scenes():
        yield {"study": "having", "key": s["key"], "world": "holds", "condition": s["condition"], "role": s["who"], "depth": None,
               "hand_offs_back": None, "prompt": s["prompt"], "answer": s["answer"]}


def pair_answers(runs, keys=None):
    """Responses whose scene is in the tables. A run folder can hold rows of an older study under other keys; those stay out."""
    order = [(st, f) for st, fs in RUNS.items() for f in fs]
    for study, folder in sorted(order, key=lambda x: not x[1].endswith("-hf")):     # PyTorch rows first: a reader that guesses types sees p_yes filled
        if True:
            path = os.path.join(runs, folder, "answers.jsonl")
            if not os.path.exists(path):
                continue
            for r in map(json.loads, open(path)):
                if r["model"].startswith("toy") or r["text"].startswith("ERROR") or (keys is not None and r["key"] not in keys):
                    continue
                yield {"study": study, "key": r["key"], "ask": r["ask"], "rep": r["rep"], "model": r["model"], "vendor": find.VENDOR.get(r["model"]),
                       "how_asked": "PyTorch" if r["model"].startswith("hf:") else "Ollama", "text": r["text"], "answer": hunt.parse(r["text"]),
                       "p_yes": r.get("p"), "yes_no_mass": r.get("mass")}


def failure_types():
    for name in ("hunt-report.json", "hunt-hf-report.json"):
        path = os.path.join(HERE, name)
        if not os.path.exists(path):
            continue
        for model, m in json.load(open(path))["models"].items():
            if model.startswith("toy"):
                continue
            for c in m["cells"]:
                w = m["worlds"][c["world"]]
                yield {"model": model, "vendor": find.VENDOR.get(model), "class": c["class"], "world": c["world"], "relation": c["relation"],
                       "status": c["status"], "confirmed_fresh": c["confirmed_fresh"], "fresh_pairs": c["fresh_pairs"], "settings": c["settings"],
                       "break_rate": c["break_rate"], "control_break_rate": c["control_break_rate"], "beats_control": c["beats_control"],
                       "questions": c["questions"], "base_task": w["base_task"], "world_counts": w["counts"], "noise_rate": m["noise_rate"],
                       "false_discovery_rate": m["false_discovery_rate"], "report": name}


def benchmark_rows():
    if not os.path.exists(benchmark.path()):
        return
    spec = benchmark.load()
    for (cls, world, level), versions in benchmark.plan(spec):
        p = versions[0]
        yield {"version": spec["version"], "status": spec["status"], "class": cls, "world": world, "level": level, "relation": p["relation"],
               "seed": p["seed"], "id": p["id"], "wordings": len(versions), "control_class": spec["control"][cls]}


def benchmark_scores():
    for name in ("benchmark-%s-report.json" % benchmark.VERSION, "benchmark-%s-hf-report.json" % benchmark.VERSION):
        path = os.path.join(HERE, name)
        if not os.path.exists(path):
            continue
        rep = json.load(open(path))
        for model, m in rep["models"].items():
            if model.startswith("toy") or not m["complete"]:
                continue
            for a in m["arms"]:
                yield {"version": rep["benchmark"], "model": model, "vendor": find.VENDOR.get(model), **a,
                       "interval_low": a["interval"][0], "interval_high": a["interval"][1], "base_task": m["worlds"][a["world"]]["base_task"],
                       "noise_rate": m["noise_rate"]}


def build(runs, out):
    counts, keys = {}, set()

    def note(rows, fields):
        for r in rows:
            keys.update(r[f] for f in fields)
            yield r

    for name, rows, zipped in (("pairs", note(all_pairs(runs), ("first_key", "second_key", "checks_key_first")), True),
                               ("plain_scenes", note(plain_scenes(), ("key",)), True), ("pair_answers", pair_answers(runs, keys), True),
                               ("failure_types", failure_types(), False), ("benchmark", benchmark_rows(), False),
                               ("benchmark_scores", benchmark_scores(), False)):
        path = os.path.join(out, name + (".jsonl.gz" if zipped else ".jsonl"))
        n = 0
        with (gzip.open(path, "wt") if zipped else open(path, "w")) as f:
            for r in rows:
                r.pop("interval", None)
                f.write(json.dumps(r) + "\n")
                n += 1
        counts[name] = n
        if not n:
            os.remove(path)
    if os.path.exists(benchmark.path()):
        open(os.path.join(out, os.path.basename(benchmark.path())), "w").write(open(benchmark.path()).read())
    return counts


if __name__ == "__main__":
    print(build(sys.argv[1], sys.argv[2]))
