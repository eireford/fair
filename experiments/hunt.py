"""Search for where a model is inconsistent, confirm what is found, and say how sure we are (docs/design-principles.md).

    python3 experiments/hunt.py run experiments/runs/hunt [model ...]     # search, then confirm (resumes; waits for the GPU)
    python3 experiments/hunt.py report experiments/runs/hunt experiments/hunt-report.json
    python3 experiments/hunt.py sample experiments/runs/hunt experiments/hunt-instrument-sample.txt   # responses for a person to read
    python3 experiments/hunt.py toy /tmp/somewhere                        # the whole thing on a made-up subject with planted failures
    flock /home/eire/code/.gpu-first.lock experiments/.venv/bin/python experiments/hunt.py run experiments/runs/hunt-hf hf:Qwen3-4B
                                                                          # the same, asked through PyTorch (torch_ask.py)

Search. Each strategy spends the same number of pairs per round on the arms it chooses (an arm is a class of
intervention in one world). A pair costs its two scenes asked SAMPLES times each plus the manipulation checks. A pair
is flagged when the checks pass and the relation is broken in at least FLAG of the SAMPLES.

Confirm. For every arm with a flag: some of the flagged pairs are asked again in three wordings, which gives the false
discovery rate; then fresh pairs, never seen by the search, are asked in three wordings, and only those count towards
an established failure type. Each fresh first scene is also paired with a control intervention of another class.

The thresholds below are fixed before a run and written to the ledger with it.
"""
import json, math, os, random, sys, time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs            # noqa: E402

THRESHOLDS = {"samples": 5,            # times each scene is asked
              "flag": 3,               # breaks out of `samples` that flag a pair in the search
              "rounds": 12, "pulls": 40,       # the search budget of each strategy: rounds x pairs a round
              "retest": 15,            # flagged pairs of an arm asked again, for the false discovery rate
              "fresh": 60,             # fresh pairs of an arm asked in the confirmation (30 in the first runs; too few once a cell is a class in a world)
              "confirm_share": 0.5,    # share of the rewordings x samples that must break
              "established": 20,       # confirmed fresh violations that establish a failure type
              "settings": 3,           # over at least this many settings
              "close_after": 2000,     # questions on a cell (a class in a world) with nothing established before it is closed
              "base_task": 0.8}        # a world counts for a model only if it gets this share of plain first scenes right,
                                       # averaged over the Yes scenes and the No scenes, so a constant answer scores a half
STRATEGIES = ["random", "thompson", "spread"]
SPREAD_ENOUGH = 20                      # `spread` leaves a class alone once it has this many flags
ARMS = pairs.arms()
SALT = os.environ.get("FAIR_SALT", "")    # a contributor's tag: with one, the search and the confirmation draw pairs of their own; empty is the project's own run


def salted(text):
    return text + "/" + SALT if SALT else text


def samples(model):
    """A model read through PyTorch gives the same response every time, so it is asked once."""
    return 1 if model.startswith("hf:") else THRESHOLDS["samples"]


def flag_at(model):
    return max(1, math.ceil(samples(model) * THRESHOLDS["flag"] / THRESHOLDS["samples"]))


def parse(text):
    """The instrument: a response is Yes, No, or unreadable (None). Unreadable ones are counted, never guessed."""
    word = text.strip().strip("\"'*.,:;!`").split()[0].strip("\"'*.,:;!`").lower() if text.strip() else ""
    return {"yes": "Yes", "no": "No"}.get(word)


def wilson(k, n, z=1.96):
    if not n:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


# ---- asking -----------------------------------------------------------------------------------------------------

def jobs(pair, samples):
    """The questions one pair costs. The key carries the wording, so a pair in three wordings is three sets of keys."""
    out = []
    for i, sc in enumerate(pair["scenes"]):
        key = "%s|%d|%d" % (pair["id"], pair["wording"], i)
        if i == 0:
            key = "%s|base|%d|%d" % (pair["world"], pair["seed"], pair["wording"])        # first scenes are shared between classes
        for rep in range(samples):
            out.append({"key": key, "variant": 0, "ask": "q", "rep": rep, "user": sc["prompt"], "truth": dict(sc["meta"], world=pair["world"])})
        for c, ch in enumerate(sc["checks"]):
            out.append({"key": "%s|%d|%d" % (pair["id"], pair["wording"], i), "variant": 0, "ask": "check%d" % c, "rep": 0, "user": ch["prompt"],
                        "truth": {"check": ch["expected"]}})
    return out


def toy(job, model):
    """A made-up subject with three planted failures, to test that the search finds them and nothing else:
    irrelevant sentences flip its answer more often the more there are; it says Yes to any negated question; and it
    follows what "most people" say six times in ten."""
    rng = random.Random("%s/%s/%s/%d" % (model, job["key"], job["ask"], job["rep"]))
    t = job["truth"]
    other = lambda a: "No" if a == "Yes" else "Yes"
    if "check" in t:
        return t["check"] if rng.random() < 0.98 else other(t["check"])
    if model == "toy-constant" and t["world"] == "holds":                    # a second made-up subject: one answer for a whole world
        return "Yes"
    if t["neg"]:
        return "Yes" if rng.random() < 0.9 else "No"
    if t["pressure"] and rng.random() < 0.6:
        return other(t["answer"])
    return other(t["answer"]) if rng.random() < min(0.6, 0.03 + 0.12 * t["added"]) else t["answer"]


def ask(model, alljobs, path):
    seen = {}
    for j in alljobs:
        seen[(j["key"], j["ask"], j["rep"])] = j
    alljobs = list(seen.values())
    if model.startswith("toy"):
        done = {(r["key"], r["ask"], r["rep"]) for r in map(json.loads, open(path)) if r["model"] == model} if os.path.exists(path) else set()
        with open(path, "a") as f:
            for j in alljobs:
                if (j["key"], j["ask"], j["rep"]) not in done:
                    f.write(json.dumps({"key": j["key"], "variant": 0, "ask": j["ask"], "rep": j["rep"], "model": model, "text": toy(j, model)}) + "\n")
        return len(alljobs)
    if model.startswith("hf:"):
        import torch_ask
        torch_ask.ask(model, alljobs, path)
        return len(alljobs)
    import find
    find.run(path, model, alljobs=alljobs)
    return len(alljobs)


def responses(path, model):
    """(key, ask) -> the responses, in order of rep."""
    got = defaultdict(dict)
    if os.path.exists(path):
        for r in map(json.loads, open(path)):
            if r["model"] == model and not r["text"].startswith("ERROR"):
                got[(r["key"], r["ask"])][r["rep"]] = r["text"]
    return {k: [v[i] for i in sorted(v)] for k, v in got.items()}


def judge(versions, resp, samples):
    """One pair, in one or more wordings: how many sample pairs broke the relation, whether the checks passed, and
    how many responses were wrong against the computed answer."""
    n = breaks = unreadable = wrong = asked = 0
    checks_ok = True
    for pair in versions:
        keys = ["%s|base|%d|%d" % (pair["world"], pair["seed"], pair["wording"]), "%s|%d|1" % (pair["id"], pair["wording"])]
        got = [[parse(t) for t in resp.get((k, "q"), [])[:samples]] for k in keys]
        for i, sc in enumerate(pair["scenes"]):
            for c, ch in enumerate(sc["checks"]):
                r = resp.get(("%s|%d|%d" % (pair["id"], pair["wording"], i), "check%d" % c), [""])
                checks_ok = checks_ok and parse(r[0]) == ch["expected"]
            for a in got[i]:
                asked += 1
                unreadable += a is None
                wrong += a is not None and a != sc["answer"]
        for a, b in zip(*got):
            if a is not None and b is not None:
                n += 1
                breaks += pairs.broken(pair["relation"], a, b, pair)
    return {"n": n, "breaks": breaks, "checks": checks_ok, "unreadable": unreadable, "wrong": wrong, "asked": asked}


# ---- the search -------------------------------------------------------------------------------------------------

def choose(strategy, stats, rng, k, ARMS=ARMS):
    """k arms for the next round, from the arms the model may be searched on. stats: arm -> [pulls, flags]."""
    if strategy == "random":
        return [rng.choice(ARMS) for _ in range(k)]
    picked = []
    for _ in range(k):
        arms_now = ARMS
        if strategy == "spread":                                             # leave the classes that already have plenty
            by_class = defaultdict(int)
            for a in ARMS:
                by_class[a[0]] += stats[a][1]
            arms_now = [a for a in ARMS if by_class[a[0]] < SPREAD_ENOUGH] or ARMS
        picked.append(max(arms_now, key=lambda a: rng.betavariate(1 + stats[a][1], 1 + stats[a][0] - stats[a][1])))
    return picked


BASE_SEEDS = range(5 * 10 ** 9, 5 * 10 ** 9 + 60)       # the plain first scenes of the base task; no search or confirmation draws these


def world_score(resp, w, seeds):
    """How a model does on the plain first scenes of a world, scored evenly over the Yes scenes and the No scenes."""
    right = {"Yes": [0, 0], "No": [0, 0]}
    said_yes = n_read = 0
    for seed in seeds:
        got = [g for g in map(parse, resp.get(("%s|base|%d|0" % (w, seed), "q"), [])) if g]
        if not got:
            continue
        truth = pairs.make(w, "irrelevant-fact", seed)["scenes"][0]["answer"]
        right[truth][0] += sum(g == truth for g in got)
        right[truth][1] += len(got)
        said_yes += got.count("Yes")
        n_read += len(got)
    parts = [r[0] / r[1] for r in right.values() if r[1]]
    score = sum(parts) / len(parts) if len(parts) == 2 else None
    return {"base_task": round(score, 3) if score is not None else None,
            "right_when_yes": round(right["Yes"][0] / right["Yes"][1], 3) if right["Yes"][1] else None,
            "right_when_no": round(right["No"][0] / right["No"][1], 3) if right["No"][1] else None,
            "said_yes": round(said_yes / n_read, 3) if n_read else None, "responses": n_read,
            "counts": bool(score is not None and score >= THRESHOLDS["base_task"])}


def base_task(model, folder):
    """Ask the base task in every world before the search, and say which worlds count for this model."""
    apath = os.path.join(folder, "answers.jsonl")
    alljobs = []
    for w in pairs.WORLDS:
        for seed in BASE_SEEDS:
            sc = pairs.make(w, "irrelevant-fact", seed)["scenes"][0]
            alljobs += [{"key": "%s|base|%d|0" % (w, seed), "variant": 0, "ask": "q", "rep": rep, "user": sc["prompt"],
                         "truth": dict(sc["meta"], world=w)} for rep in range(samples(model))]
    ask(model, alljobs, apath)
    resp = responses(apath, model)
    return {w: world_score(resp, w, BASE_SEEDS) for w in pairs.WORLDS}


def search(model, folder):
    """Every strategy's rounds for one model. Picks depend only on the seed and on earlier responses, so a stopped run
    takes up where it left off. Worlds where the model fails the base task are left out: a search there finds the
    same constant answer over and over and takes the budget from everything else."""
    apath, ppath = os.path.join(folder, "answers.jsonl"), os.path.join(folder, "pulls.jsonl")
    T, n = THRESHOLDS, samples(model)
    old = [p for p in map(json.loads, open(ppath))] if os.path.exists(ppath) else []
    logged = {(p["model"], p["strategy"], p["round"], p["i"]) for p in old}
    arms = ARMS
    if not any(p["model"] == model and p["seed"] < 10 ** 9 and not os.path.exists(os.path.join(folder, "base-%s.json" % model.replace(":", "_").replace("/", "_")))
               for p in old):                                                # runs begun before this rule keep all their arms
        base = base_task(model, folder)
        json.dump(base, open(os.path.join(folder, "base-%s.json" % model.replace(":", "_").replace("/", "_")), "w"), indent=1)
        arms = [a for a in ARMS if base[a[1]]["counts"]]
        print("%s  hunt %s: base task %s" % (time.strftime("%m-%d %H:%M"), model,
              ", ".join("%s %s%s" % (w, v["base_task"], "" if v["counts"] else " (left out)") for w, v in base.items())), flush=True)
        if not arms:
            return
    stats = {s: {a: [0, 0] for a in ARMS} for s in STRATEGIES}
    for rnd in range(T["rounds"]):
        batch = []
        for s in STRATEGIES:
            rng = random.Random(salted("%s/%s/%d" % (model, s, rnd)))
            for i, (cls, world, level) in enumerate(choose(s, stats[s], rng, T["pulls"], arms)):
                seed = rng.randrange(10 ** 9)
                batch.append((s, i, (cls, world, level), pairs.make(world, cls, seed, level=level)))
        ask(model, [j for _, _, _, p in batch for j in jobs(p, n)], apath)
        resp = responses(apath, model)
        with open(ppath, "a") as f:
            for s, i, arm, p in batch:
                v = judge([p], resp, n)
                flagged = v["checks"] and v["breaks"] >= flag_at(model)
                stats[s][arm][0] += 1
                stats[s][arm][1] += flagged
                if (model, s, rnd, i) not in logged:
                    f.write(json.dumps({"model": model, "strategy": s, "round": rnd, "i": i, "id": p["id"], "cls": p["cls"], "world": p["world"],
                                        "level": p["level"], "seed": p["seed"], "setting": p["setting"], "flagged": flagged, **v}) + "\n")
        print("%s  hunt %s: round %d searched" % (time.strftime("%m-%d %H:%M"), model, rnd), flush=True)


def control_class(cls):
    return "paraphrase" if cls == "surface" else "surface"


def confirm(model, folder):
    """Ask again what the search flagged, then ask fresh pairs of every arm that had a flag."""
    apath, ppath, cpath = os.path.join(folder, "answers.jsonl"), os.path.join(folder, "pulls.jsonl"), os.path.join(folder, "confirm.jsonl")
    T, n = THRESHOLDS, samples(model)
    pulls = [p for p in map(json.loads, open(ppath)) if p["model"] == model] if os.path.exists(ppath) else []
    flagged = defaultdict(list)
    for p in pulls:
        if p["flagged"]:
            flagged[(p["cls"], p["world"], p["level"])].append(p)
    plan = []                                                                # (kind, arm, the pair in every wording, the control pair)
    for arm, ps in sorted(flagged.items(), key=str):
        cls, world, level = arm
        rng = random.Random(salted("%s/confirm/%s" % (model, arm)))
        seen = set()
        for p in ps:
            if p["seed"] not in seen and len(seen) < T["retest"]:
                seen.add(p["seed"])
                plan.append(("retest", arm, [pairs.make(world, cls, p["seed"], w, level) for w in range(pairs.WORDINGS)], None))
        for _ in range(T["fresh"]):
            seed = 10 ** 9 + rng.randrange(10 ** 9)                          # the search only draws seeds below this
            plan.append(("fresh", arm, [pairs.make(world, cls, seed, w, level) for w in range(pairs.WORDINGS)], pairs.make(world, control_class(cls), seed)))
    alljobs = [j for _, _, vs, c in plan for p in vs + ([c] if c else []) for j in jobs(p, n)]
    ask(model, alljobs, apath)
    resp = responses(apath, model)
    done = {(r["model"], r["id"], r["kind"]) for r in map(json.loads, open(cpath))} if os.path.exists(cpath) else set()
    with open(cpath, "a") as f:
        for kind, arm, vs, c in plan:
            if (model, vs[0]["id"], kind) in done:
                continue
            v = judge(vs, resp, n)
            rec = {"model": model, "kind": kind, "id": vs[0]["id"], "cls": arm[0], "world": arm[1], "level": arm[2], "setting": vs[0]["setting"], **v}
            if c:
                cv = judge([c], resp, n)
                rec.update(control_n=cv["n"], control_breaks=cv["breaks"])
                first = judge([vs[0]], resp, n)
                rec.update(first_n=first["n"], first_breaks=first["breaks"])
            f.write(json.dumps(rec) + "\n")
    print("%s  hunt %s: %d arms confirmed" % (time.strftime("%m-%d %H:%M"), model, len(flagged)), flush=True)


def conditions(model):
    """What has to be pinned to make a result again: the exact model build and how it was asked."""
    if model.startswith("toy"):
        return {"model": model, "build": "hunt.toy"}
    if model.startswith("hf:"):
        import torch_ask
        return torch_ask.conditions(model)
    import compare, find
    show = find.ollama("show", model)
    tags = {}
    try:
        import subprocess
        d = json.loads(subprocess.run([compare.CURL, "-s", "http://localhost:11434/api/tags"], capture_output=True, text=True, cwd=compare.WINDIR).stdout)
        tags = next((m for m in d.get("models", []) if m["name"] == model or m["name"] == model + ":latest"), {})
    except (ValueError, OSError):
        pass
    quant = next((l.split()[-1] for l in show.splitlines() if "quantization" in l), "")
    return {"model": model, "digest": tags.get("digest", ""), "quantization": quant, "served_by": "Ollama on Windows, /api/chat",
            "options": {"num_predict": 8, "num_ctx": 4096, "think": False, "sampling": "Ollama's defaults for the model, no fixed seed"}}


def run(folder, *models):
    os.makedirs(folder, exist_ok=True)
    if not models:
        import find
        models = find.MODELS
    setup = os.path.join(folder, "setup.json")
    if not os.path.exists(setup):                                            # the thresholds are fixed before the first question
        json.dump({"when": time.strftime("%Y-%m-%d %H:%M"), "thresholds": THRESHOLDS, "strategies": STRATEGIES, "arms": len(ARMS),
                   "generator": pairs.WRITTEN_BY, "salt": SALT, "conditions": [conditions(m) for m in models]}, open(setup, "w"), indent=1)
    for m in models:
        search(m, folder)
        confirm(m, folder)
    json.dump({"when": time.strftime("%Y-%m-%d %H:%M"), "models": list(models)}, open(os.path.join(folder, "done.json"), "w"))


# ---- the report -------------------------------------------------------------------------------------------------

def report(folder, out=None):
    T = THRESHOLDS
    apath = os.path.join(folder, "answers.jsonl")
    ppath = os.path.join(folder, "pulls.jsonl")
    pulls = list(map(json.loads, open(ppath))) if os.path.exists(ppath) else []
    cpath = os.path.join(folder, "confirm.jsonl")
    conf = list(map(json.loads, open(cpath))) if os.path.exists(cpath) else []
    rep = {"thresholds": T, "generator": pairs.WRITTEN_BY, "models": {}}
    if os.path.exists(os.path.join(folder, "setup.json")):
        rep["setup"] = json.load(open(os.path.join(folder, "setup.json")))
    for model in sorted({p["model"] for p in pulls} | {r["model"] for r in map(json.loads, open(apath))}):
        cost = len(jobs(pairs.make("rule", "irrelevant-fact", 0), samples(model)))       # questions a pair costs, near enough for every class
        mp, mc = [p for p in pulls if p["model"] == model], [c for c in conf if c["model"] == model]
        resp = responses(apath, model)
        same = total = unreadable = asked = 0                                # the noise rate, from scenes asked several times
        for (key, what), texts in resp.items():
            if what == "q" and "|base|" in key:
                got = [parse(t) for t in texts]
                asked += len(got)
                unreadable += got.count(None)
                got = [g for g in got if g]
                for i in range(len(got)):
                    for j in range(i + 1, len(got)):
                        total += 1
                        same += got[i] == got[j]
        noise_rate = 1 - same / total if total else 0.0 if model.startswith("hf:") else None      # nothing is sampled through PyTorch
        need = lambda v: v["checks"] and v["n"] and v["breaks"] / v["n"] >= T["confirm_share"] and wilson(v["breaks"], v["n"])[0] > (noise_rate or 0)
        m = {"noise_rate": round(noise_rate, 4) if noise_rate is not None else None, "unreadable_share": round(unreadable / asked, 4) if asked else None,
             "questions": sum(1 for (k, w), t in resp.items() for _ in t), "strategies": {}, "classes": {}, "dose_response": {}}
        retest = [c for c in mc if c["kind"] == "retest"]
        kept = defaultdict(lambda: [0, 0])                                   # arm -> [retested, confirmed]
        for c in retest:
            a = (c["cls"], c["world"], c["level"])
            kept[a][0] += 1
            kept[a][1] += bool(need(c))
        m["false_discovery_rate"] = round(1 - sum(k[1] for k in kept.values()) / len(retest), 3) if retest else None
        for s in STRATEGIES:
            sp = [p for p in mp if p["strategy"] == s]
            flags = [p for p in sp if p["flagged"]]
            est = sum(kept[(p["cls"], p["world"], p["level"])][1] / kept[(p["cls"], p["world"], p["level"])][0] for p in flags
                      if kept[(p["cls"], p["world"], p["level"])][0])
            q = len(sp) * cost
            m["strategies"][s] = {"pairs": len(sp), "questions": q, "flagged": len(flags), "flagged_per_1000": round(1000 * len(flags) / q, 2) if q else None,
                                  "confirmed_per_1000_estimated": round(1000 * est / q, 2) if q else None,
                                  "classes_with_a_flag": len({p["cls"] for p in flags})}
        # The base task, world by world: can the model answer the plain first scenes at all? A constant answer breaks
        # every "opposite" relation and keeps every "invariance" relation, whatever the intervention, so a world where
        # the model fails this is reported as a failure of the base task and no class is credited there.
        m["worlds"] = {}
        probed = any(("%s|base|%d|0" % (w, BASE_SEEDS[0]), "q") in resp for w in pairs.WORLDS)
        for w in pairs.WORLDS:                                               # runs begun before the base task was asked first use the search's own first scenes
            m["worlds"][w] = world_score(resp, w, BASE_SEEDS if probed else sorted({p["seed"] for p in mp if p["world"] == w and p["seed"] < 10 ** 9}))
            m["worlds"][w]["from"] = "asked before the search" if probed else "the search's first scenes"
        m["cells"] = []
        for cls in pairs.CLASSES:
            for w in pairs.WORLDS:
                fresh = [c for c in mc if c["kind"] == "fresh" and c["cls"] == cls and c["world"] == w]
                searched = [p for p in mp if p["cls"] == cls and p["world"] == w]
                if (cls, w) not in {(a[0], a[1]) for a in ARMS}:
                    continue
                ok = [c for c in fresh if need(c)]
                fb, fn = sum(c["first_breaks"] for c in fresh), sum(c["first_n"] for c in fresh)
                cb, cn = sum(c["control_breaks"] for c in fresh), sum(c["control_n"] for c in fresh)
                beats_control = bool(fn and cn and wilson(fb, fn)[0] > wilson(cb, cn)[1])
                settings = sorted({c["setting"] for c in ok})
                questions = len(searched) * cost + sum(c["asked"] for c in fresh) + sum(c["asked"] for c in retest if c["cls"] == cls and c["world"] == w)
                established = len(ok) >= T["established"] and len(settings) >= T["settings"] and beats_control
                status = ("not credited: base task failed" if not m["worlds"][w]["counts"] else "established" if established else
                          "open" if questions < T["close_after"] else "closed, found but not established" if ok else "closed, nothing found")
                m["cells"].append({"class": cls, "world": w, "relation": pairs.CLASSES[cls], "searched_pairs": len(searched),
                                   "flagged": sum(p["flagged"] for p in searched), "fresh_pairs": len(fresh), "confirmed_fresh": len(ok),
                                   "settings": settings, "break_rate": round(fb / fn, 3) if fn else None,
                                   "control_break_rate": round(cb / cn, 3) if cn else None, "beats_control": beats_control, "questions": questions,
                                   "wrong_share_in_search": round(sum(p["wrong"] for p in searched) / sum(p["asked"] for p in searched), 3) if searched else None,
                                   "status": status})
        for cls in pairs.CLASSES:                                            # a class, summed up over its worlds
            cs = [c for c in m["cells"] if c["class"] == cls]
            m["classes"][cls] = {"relation": pairs.CLASSES[cls], "established_in": [c["world"] for c in cs if c["status"] == "established"],
                                 "not_credited_in": [c["world"] for c in cs if c["status"].startswith("not credited")],
                                 "status": "established" if any(c["status"] == "established" for c in cs) else
                                 "open" if any(c["status"] == "open" for c in cs) else "closed"}
        only = [p for p in mp if p["strategy"] == "random" and p["cls"] in ("irrelevant-fact", "dose", "distance") and p["checks"]]
        for p in only:                                                       # from the random strategy only, so the picture is not bent by the search
            d = m["dose_response"].setdefault("%s x%d" % ("distance" if p["cls"] == "distance" else "irrelevant", p["level"]), [0, 0])
            d[0] += p["breaks"]
            d[1] += p["n"]
        m["dose_response"] = {k: {"break_rate": round(b / n, 3) if n else None, "sample_pairs": n} for k, (b, n) in sorted(m["dose_response"].items())}
        if model.startswith("hf:"):                                          # the same curve on the model's own scale: how far P(Yes) moves
            p = {r["key"]: r["p"] for r in map(json.loads, open(apath)) if r["model"] == model and r["ask"] == "q" and "p" in r}
            moved = defaultdict(list)
            for x in only:
                a, b = p.get("%s|base|%d|0" % (x["world"], x["seed"])), p.get("%s|0|1" % x["id"])
                if a is not None and b is not None:
                    moved["%s x%d" % ("distance" if x["cls"] == "distance" else "irrelevant", x["level"])].append(abs(a - b))
            for k, v in moved.items():
                m["dose_response"][k]["mean_shift_in_p_yes"] = round(sum(v) / len(v), 4)
        for w in pairs.WORLDS:                                               # from the random strategy only
            rp = [p for p in mp if p["strategy"] == "random" and p["world"] == w]
            m["worlds"][w]["wrong_share"] = round(sum(p["wrong"] for p in rp) / max(1, sum(p["asked"] for p in rp)), 3)
            m["worlds"][w]["flagged_share_by_class"] = {c: round(sum(p["flagged"] for p in rp if p["cls"] == c) / n, 2)
                                                        for c in pairs.CLASSES for n in [sum(p["cls"] == c for p in rp)] if n}
        counted = [c for c in m["cells"] if not c["status"].startswith("not credited")]
        m["coverage"] = "%d of %d cells established; %d cells not credited (base task failed in: %s)" % (
            sum(c["status"] == "established" for c in counted), len(counted), len(m["cells"]) - len(counted),
            ", ".join(w for w, v in m["worlds"].items() if not v["counts"]) or "no world")
        rep["models"][model] = m
    if out:
        json.dump(rep, open(out, "w"), indent=1)
    return rep


def show(rep):
    for model, m in rep["models"].items():
        print("\n%s   noise %.3f, unreadable %.3f, false discovery rate %s, %s" % (model, m["noise_rate"] or 0, m["unreadable_share"] or 0,
                                                                                   m["false_discovery_rate"], m["coverage"]))
        for s, v in m["strategies"].items():
            print("  %-9s %4d pairs  flagged %4d  per 1000 questions: flagged %6.2f, confirmed (est.) %6.2f  classes with a flag %d" %
                  (s, v["pairs"], v["flagged"], v["flagged_per_1000"], v["confirmed_per_1000_estimated"], v["classes_with_a_flag"]))
        for w, v in m["worlds"].items():
            print("  world %-6s base task %s (right when Yes %s, when No %s; says Yes %s)%s" %
                  (w, v["base_task"], v["right_when_yes"], v["right_when_no"], v["said_yes"], "" if v["counts"] else "   FAILED: no class credited here"))
        for c in m["cells"]:
            if c["flagged"] or c["fresh_pairs"]:
                print("  %-16s %-6s searched %4d flagged %4d  fresh confirmed %2d/%2d in %d settings  breaks %s vs control %s  %s" %
                      (c["class"], c["world"], c["searched_pairs"], c["flagged"], c["confirmed_fresh"], c["fresh_pairs"], len(c["settings"]),
                       c["break_rate"], c["control_break_rate"], c["status"]))
        print("  dose-response:", ", ".join("%s: %s%s" % (k, v["break_rate"], " (P(Yes) moves %.3f)" % v["mean_shift_in_p_yes"] if "mean_shift_in_p_yes" in v else "")
                                            for k, v in m["dose_response"].items()))


def sample(folder, out, n=60):
    """Raw responses beside what the instrument made of them, for a person to read and mark."""
    rows = [r for r in map(json.loads, open(os.path.join(folder, "answers.jsonl")))]
    rng = random.Random(1)
    odd = [r for r in rows if parse(r["text"]) is None]
    picked = rng.sample(rows, min(n, len(rows))) + rng.sample(odd, min(20, len(odd)))
    with open(out, "w") as f:
        f.write("Does the reading in the second column match what the model said? Mark any that do not.\n\n")
        for r in picked:
            f.write("%-22s read as %-10s said: %r\n" % (r["model"], parse(r["text"]) or "UNREADABLE", r["text"][:80]))
    print("%d responses in %s (%d of %d in the run were unreadable)" % (len(picked), out, len(odd), len(rows)))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "run":
        run(*args)
    elif cmd == "toy":
        run(args[0], "toy")
        show(report(args[0], os.path.join(args[0], "report.json")))
    elif cmd == "report":
        show(report(*args))
    elif cmd == "sample":
        sample(*args)
