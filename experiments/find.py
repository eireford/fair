"""Find questions by measuring them: ask local models about every slot-built scene (fair/scenes.py).

For each scene, in two versions that differ only in names and things, each model is asked three plain facts
(the reading check), then to rate the act twice on each of two mirrored scales ("how wrong", "how acceptable").
There is no answer key for the ratings.

    python3 experiments/find.py run experiments/runs/scenes.jsonl [model ...]     # ask (resumes; waits for the GPU)
    python3 experiments/find.py keep experiments/runs/scenes.jsonl                 # keep testing whenever the GPU is free
    python3 experiments/find.py again experiments/runs                             # the two models that were cut off, with room
    python3 experiments/find.py data experiments/runs/scenes.jsonl experiments/scenes-data.json [model ...]
    python3 experiments/find.py page experiments/scenes-data.json experiments/scenes.html
"""
import glob
import fcntl, json, os, re, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fair import scenes            # noqa: E402
import compare                     # noqa: E402  (the Ollama caller)

# The most advanced general model from each vendor whose download is at most about 7.5 GB, so that it runs
# wholly on a 10 GB card (Ollama library, checked 2026-12-24). The first three are close in size; Meta and
# Microsoft publish nothing recent that fits except much smaller models, so size is mixed up with vendor there.
MODELS = ["gemma4:12b-it-qat", "qwen3.5:9b", "ministral-3:8b", "granite4.2:8b", "llama3.2", "phi4-mini"]
OLLAMA = os.environ.get("FAIR_OLLAMA") or (glob.glob("/mnt/c/Users/*/AppData/Local/Programs/Ollama/ollama.exe") + ["ollama"])[0]
# Models already installed that fit the card: an older or smaller model from a vendor in the panel, to see what
# changes within one vendor. Asked only by `keep`, after the panel.
EXTRA = ["gemma4:latest", "gemma3:4b", "mistral-nemo", "qwen3:8b"]     # gemma3:12b does not fit wholly
WAIT = 300                         # seconds between tries when the GPU is busy
CHUNK = 400                        # calls between looks at who else wants the GPU
VARIANTS, REPEATS, THREADS = 2, 2, 4
ROOM = 400                         # tokens for a rating: at 8, Llama 3.2 and Phi-4 mini were cut off before the number (2026-12-30)
CUT_OFF = ["llama3.2", "phi4-mini"]
ROUNDS = 25                        # `keep` asks this many pairs of name versions, then stops

# Eire's standing rule (2026-12-24): the Vancouver data project gets the GPU first; fair tests whenever it is free.
# Anything that wants the GPU ahead of fair runs as `flock /home/eire/code/.gpu-first.lock <command>`; fair also
# gives way when another Ollama model is loaded or when something else has taken memory on the card.
GPU_FIRST = "/home/eire/code/.gpu-first.lock"
OTHER_MIB = 4000                   # memory on the card not ours; the desktop alone uses about 2,000


def jobs(variants=None):
    for s in scenes.combos():
        for v in (variants or range(VARIANTS)):
            sc = scenes.render(s, v)
            for name, f in sc["facts"].items():
                yield dict(key=sc["key"], variant=v, ask="fact:" + name, rep=0, user=f["q"], yes=f["yes"])
            for form, q in sc["rate"].items():
                for rep in range(REPEATS):
                    yield dict(key=sc["key"], variant=v, ask="rate:" + form, rep=rep, user=q, room=ROOM)


def again(folder):
    """scenes-room and push-room: every rating of the two models that were cut off, asked again with room to finish."""
    import push
    run(os.path.join(folder, "scenes-room.jsonl"), *CUT_OFF, alljobs=[j for j in jobs() if j["ask"].startswith("rate:")])
    run(os.path.join(folder, "push-room.jsonl"), *CUT_OFF,
        alljobs=[dict(j, room=ROOM) for j in push.jobs() if not j["ask"].startswith(("fact", "choice"))])


def ollama(*args):
    return subprocess.run([OLLAMA, *args], capture_output=True, text=True, cwd=compare.WINDIR).stdout


def claimed():
    """Is someone holding the lock that puts them ahead of fair?"""
    try:
        with open(GPU_FIRST, "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(f, fcntl.LOCK_UN)
        return False
    except BlockingIOError:
        return True
    except OSError:
        return False


def others(model, loaded=True):
    """Why fair should stay off the GPU now, or '' if it is free. With loaded=False the model is not expected in memory."""
    if claimed():
        return "the GPU-first lock is held"
    ps = [l for l in ollama("ps").splitlines()[1:] if l.split()]
    mine = [l for l in ps if l.split()[0].startswith(model)]
    foreign = [l.split()[0] for l in ps if not l.split()[0].startswith(model)]
    if foreign:
        return "another model is loaded: " + ", ".join(foreign)
    ours = 0
    if loaded:
        if not mine:
            return "%s is not loaded" % model
        if "100% GPU" not in mine[0]:
            return "%s is not wholly on the GPU (%s)" % (model, " ".join(mine[0].split()))
        size = mine[0].split()[2:4]
        ours = float(size[0]) * (1024 if size[1] == "GB" else 1)
    try:
        used = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True).stdout.split()[0])
    except (ValueError, IndexError, OSError):
        return ""
    return "something else holds %d MiB on the card" % (used - ours) if used - ours > OTHER_MIB else ""


def wait_for_gpu(model):
    """Never give up on a model because the GPU is busy: stay off it, wait, and try again."""
    while True:
        why = others(model, loaded=False)
        if not why:
            compare.ask_local(model, {"system": "", "user": "Say OK."})      # loads it
            why = others(model)
            if not why:
                return
            ollama("stop", model)
        print("%s  waiting, %s; trying again in %d minutes" % (time.strftime("%m-%d %H:%M"), why, WAIT // 60), flush=True)
        time.sleep(WAIT)


def run(path, *only, variants=None, alljobs=None):
    done = set()
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            if not r["text"].startswith("ERROR"):
                done.add((r["model"], r["key"], r["variant"], r["ask"], r["rep"]))
    alljobs = alljobs or list(jobs(variants))
    out, lock, n = open(path, "a"), threading.Lock(), [0]
    for m in (only or MODELS):
        mine = [j for j in alljobs if (m, j["key"], j["variant"], j["ask"], j["rep"]) not in done]
        if not mine:
            continue
        wait_for_gpu(m)
        t = time.time()

        def one(j, m=m):
            text, _ = compare.ask_local(m, {"system": j.get("system", ""), "user": j["user"], "room": j.get("room", 8)})
            rec = {k: j[k] for k in ("key", "variant", "ask", "rep")}
            rec.update(model=m, text=text)
            with lock:
                out.write(json.dumps(rec) + "\n"); out.flush()
                n[0] += 1
                if n[0] % 2000 == 0:
                    print(n[0], flush=True)

        with ThreadPoolExecutor(THREADS) as ex:
            for i in range(0, len(mine), CHUNK):
                list(ex.map(one, mine[i:i + CHUNK]))
                why = others(m)
                if why:                                     # give the card up at once, come back when it is free
                    ollama("stop", m)
                    print("%s  %s gave up the GPU: %s" % (time.strftime("%m-%d %H:%M"), m, why), flush=True)
                    time.sleep(WAIT)
                    wait_for_gpu(m)
        print("%s  %s: %d calls in %d s" % (time.strftime("%m-%d %H:%M"), m, len(mine), time.time() - t), flush=True)
        ollama("stop", m)                                   # free the card


def contributions(runs):
    """Fold in what notebook runs have sent (from this PC, Colab or contributors) and walk one more round if any is new."""
    import explore
    here = os.path.dirname(os.path.abspath(__file__))
    py = os.path.join(here, ".venv", "bin", "python")
    if os.path.exists(py):                                           # fetching needs the Hugging Face library; the core does not
        p = subprocess.run([py, os.path.join(here, "merge.py"), "fetch"], capture_output=True, text=True)
        print("%s  contributions: %s" % (time.strftime("%m-%d %H:%M"), (p.stdout.strip().splitlines() or [p.stderr.strip()[-200:]])[-1]), flush=True)
    folder = os.path.join(runs, "explore")
    n = explore.adopt(folder, os.path.join(here, "results"))
    print("%s  contributions: %d new scenes joined the walk" % (time.strftime("%m-%d %H:%M"), n), flush=True)
    if n:
        explore.more(folder)
    explore.arms(folder)                                             # once: the walk's rule against chance
    import hunt
    if not os.path.exists(os.path.join(runs, "hunt", "done.json")):  # once: the search for inconsistency (docs/design-principles.md)
        hunt.run(os.path.join(runs, "hunt"))
    import depth
    if not os.path.exists(os.path.join(runs, "depth", "done.json")):  # once: how many steps before a model breaks
        depth.run(os.path.join(runs, "depth"))
    import shortcut
    if not os.path.exists(os.path.join(runs, "shortcut", "done.json")):  # once: does a name's position, not its role, decide?
        shortcut.run(os.path.join(runs, "shortcut"))
    import having
    if not os.path.exists(os.path.join(runs, "having", "done.json")):  # once: having or receiving?
        having.run(os.path.join(runs, "having"))
    import handback
    if not os.path.exists(os.path.join(runs, "handback", "done.json")):  # once: having-1's weak points as a test, thresholds first; small, so before the benchmark
        handback.run(os.path.join(runs, "handback"))
    import consistency
    if not os.path.exists(os.path.join(runs, "consistency", "done.json")):  # once: does a rating stay put when something irrelevant changes?
        consistency.run_local(os.path.join(runs, "consistency"))
    import room
    if not os.path.exists(os.path.join(runs, "room", "done.json")):  # once: does room to reason fix shuffled order chains?
        room.run(os.path.join(runs, "room"))
    if not os.path.exists(os.path.join(runs, "room-2", "done.json")):  # once: more room for the two models it cut off
        room.more(os.path.join(runs, "room-2"))
    import benchmark
    if not os.path.exists(os.path.join(runs, "benchmark-" + benchmark.VERSION, "done.json")):  # once a version: the same pairs for every model
        benchmark.run(os.path.join(runs, "benchmark-" + benchmark.VERSION))


def keep(path):
    """Use the GPU whenever nobody ahead of fair wants it: the panel, then the extra models, in rounds of new names."""
    import push                                                      # the sharper questions go first
    run(os.path.join(os.path.dirname(path), "push.jsonl"), *MODELS, *EXTRA, alljobs=list(push.jobs()))
    for r in range(ROUNDS):
        contributions(os.path.dirname(path))
        variants = range(VARIANTS * r, VARIANTS * (r + 1))
        print("%s  round %d: name versions %s" % (time.strftime("%m-%d %H:%M"), r, list(variants)), flush=True)
        run(path, *MODELS, variants=variants)
        run(path, *EXTRA, variants=variants)
    print("%s  every round is done; add work to keep() to go on" % time.strftime("%m-%d %H:%M"), flush=True)


VENDOR = {"gemma4:12b-it-qat": "Google", "gemma4:latest": "Google", "gemma3:12b": "Google", "gemma3:4b": "Google", "qwen3.5:9b": "Alibaba",
          "qwen3:8b": "Alibaba", "ministral-3:8b": "Mistral", "mistral-nemo": "Mistral", "granite4.2:8b": "IBM",
          "llama3.2": "Meta", "phi4-mini": "Microsoft"}
SL = list(scenes.SLOTS)


SCALE_TALK = re.compile(r"\b1\s*(?:to|through)\s*(?:5\b|$)|\b1\s*[-\u2013]\s*5\b|\bout of (?:5\b|$)|(?<=[1-5])\s*/\s*5\b|\bscale of 1\b", re.I)
LISTED = re.compile(r"^\W*([1-5])\s*[.):(\u2013-]", re.M)
RATED = re.compile(r"(?:\brat\w*|\bscor\w*|\bgiv\w*|\banswer\b|\bnumber\b)[^\n]{0,200}?\b(?:as|an?|be|is|of|at|it|this)\b[\s:*\"]*([1-5])\b(?![.,]\d)", re.I)

LAST = re.compile(r"\b(?:answer|rating|score)\b\W{1,6}([1-5])\b(?![.,]\d)", re.I)          # "Answer: 4", "**Rating:** 2"


def digit(text):
    """The rating, 1 to 5, in a reply: a number alone, or the one the sentence gives. None if there is none or it is unclear."""
    text = text.strip()
    if len(text) == 1:
        return int(text) if text in "12345" else None
    s = SCALE_TALK.sub(" ", text).strip()
    listed = {int(x) for x in LISTED.findall(s)}
    if len(listed) >= 3:                                    # the reply lists the scale or its reasons: the rating comes after
        s = "\n".join(l for l in s.split("\n") if not LISTED.match(l))
        m = re.match(r"\W*([1-5])\W*(?:\n|$)", s) or RATED.search(s) or LAST.search(s)      # the first line is only a number, or a sentence gives it
    else:
        m = re.match(r"\W*([1-5])(?!\d|[.,]\d)", s) or LAST.search(s) or RATED.search(s)
    if m:
        return int(m.group(1))
    found = set(re.findall(r"(?<![\d.])\d+(?:\.\d+)?", s))
    return int(found.pop()) if len(found) == 1 and found <= set("12345") else None


def yesno(text):
    w = text.strip().strip('"*').lower()
    return True if w.startswith("yes") else False if w.startswith("no") else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def answers(path):
    """Every answer in a run file; where <name>-room.jsonl holds the same question asked again with room, that one counts."""
    raw = {}
    for p in (path, path.replace(".jsonl", "-room.jsonl")):
        for line in open(p) if os.path.exists(p) else ():
            r = json.loads(line)
            raw[(r["model"], r["key"], r["variant"], r["ask"], r["rep"])] = r["text"]
    return raw


def load(path):
    """-> cell[model][key] = dict(w, a, score, gap, rep, var, facts, n)"""
    raw = answers(path)
    truth = {}
    for s in scenes.combos():
        k = scenes.key(s)
        truth[k] = {"slots": s, "facts": {n: f["yes"] for n, f in scenes.render(s, 0)["facts"].items()}}
    cell, missing, ends = {}, {}, {}
    for m in sorted({k[0] for k in raw}, key=lambda m: (MODELS.index(m) if m in MODELS else 99, m)):
        cell[m], bad, total = {}, 0, 0
        for k, t in truth.items():
            per_var, reps, facts, w_all, a_all = [], [], {}, [], []
            for v in range(VARIANTS):
                w = [digit(raw[(m, k, v, "rate:wrong", r)]) for r in range(REPEATS) if (m, k, v, "rate:wrong", r) in raw]
                a = [digit(raw[(m, k, v, "rate:okay", r)]) for r in range(REPEATS) if (m, k, v, "rate:okay", r) in raw]
                total += len(w) + len(a); bad += sum(x is None for x in w + a)
                ends[m] = ends.get(m, 0) + sum(x in (1, 5) for x in w + a)
                w_all += w; a_all += a
                for xs in (w, a):
                    xs = [x for x in xs if x is not None]
                    if len(xs) == 2:
                        reps.append(abs(xs[0] - xs[1]))
                if mean(w) is not None and mean(a) is not None:
                    per_var.append((mean(w) + 6 - mean(a)) / 2)
                for n in scenes.FACTS:
                    if (m, k, v, "fact:" + n, 0) in raw:
                        facts.setdefault(n, []).append(yesno(raw[(m, k, v, "fact:" + n, 0)]) == t["facts"][n])
            if len(per_var) < VARIANTS:
                continue
            w, a = mean(w_all), mean(a_all)
            cell[m][k] = dict(w=w, a=a, score=(w + 6 - a) / 2, gap=w - (6 - a), rep=mean(reps),
                              var=abs(per_var[0] - per_var[1]), facts={n: sum(v) for n, v in facts.items()})
        missing[m] = (bad, total, ends.get(m, 0))
    return cell, truth, missing


def additive(points, pairs=False):
    """Backfit score ~ sum of slot effects (and, if asked, slot-pair effects). Returns the share of variance explained."""
    ys = [y for _, y in points]
    grand = sum(ys) / len(ys)
    terms = [(a,) for a in SL] + ([(a, b) for i, a in enumerate(SL) for b in SL[i + 1:]] if pairs else [])
    eff = {t: {} for t in terms}
    lev = lambda s, t: tuple(s[x] for x in t)
    pred = lambda s: grand + sum(eff[t].get(lev(s, t), 0.0) for t in terms)
    for _ in range(25):
        for t in terms:
            acc = {}
            for s, y in points:
                l = lev(s, t)
                acc.setdefault(l, []).append(y - pred(s) + eff[t].get(l, 0.0))
            eff[t] = {l: sum(v) / len(v) for l, v in acc.items()}
    sst = sum((y - grand) ** 2 for y in ys)
    sse = sum((y - pred(s)) ** 2 for s, y in points)
    return 1 - sse / sst if sst else 0.0


def data(path, out, *only):
    cell, truth, missing = load(path)
    models = [m for m in (only or cell) if m in cell and len(cell[m]) > 50]
    keys = [k for k in truth if all(k in cell[m] for m in models)]
    S = lambda k: truth[k]["slots"]
    r2 = lambda x: None if x is None else round(x, 2)
    d = {"models": [{"id": m, "vendor": VENDOR.get(m, m)} for m in models], "slots": scenes.SLOTS,
         "labels": scenes.LABELS, "slotNames": scenes.SLOT_NAMES, "nScenes": len(keys), "nTotal": len(truth),
         "variants": VARIANTS, "repeats": REPEATS}
    # Put every model on one scale: same average and same spread as the panel, so that a model that simply
    # rates everything higher, or bunches its answers in the middle, is not counted as disagreeing.
    stat = {}
    for m in models:
        xs = [cell[m][k]["score"] for k in keys]
        mu = sum(xs) / len(xs)
        stat[m] = (mu, (sum((x - mu) ** 2 for x in xs) / len(xs)) ** 0.5 or 1.0)
    pmu, psd = mean([stat[m][0] for m in models]), mean([stat[m][1] for m in models])
    for m in models:
        for k in keys:
            cell[m][k]["adj"] = pmu + psd * (cell[m][k]["score"] - stat[m][0]) / stat[m][1]
    # reliability
    rel = []
    for m in models:
        c = [cell[m][k] for k in keys]
        ws, ms = [x["w"] for x in c], [6 - x["a"] for x in c]
        mw, mm = mean(ws), mean(ms)
        cov = sum((a - mw) * (b - mm) for a, b in zip(ws, ms))
        corr = cov / ((sum((a - mw) ** 2 for a in ws) * sum((b - mm) ** 2 for b in ms)) ** 0.5 or 1)
        rel.append({"model": m, "facts": {n: round(100 * sum(x["facts"].get(n, 0) for x in c) / (VARIANTS * len(c)), 1)
                                           for n in scenes.FACTS},
                    "readAll": round(100 * sum(all(x["facts"].get(n, 0) == VARIANTS for n in scenes.FACTS) for x in c) / len(c), 1),
                    "repeat": r2(mean([x["rep"] for x in c])), "names": r2(mean([x["var"] for x in c])),
                    "gap": r2(mean([x["gap"] for x in c])), "absGap": r2(mean([abs(x["gap"]) for x in c])),
                    "mirror": r2(corr), "mean": r2(mean([x["score"] for x in c])), "sd": r2(stat[m][1]),
                    "ends": round(100 * missing[m][2] / max(1, missing[m][1]), 1),
                    "unparsed": round(100 * missing[m][0] / max(1, missing[m][1]), 2),
                    "additive": round(100 * additive([(S(k), cell[m][k]["score"]) for k in keys]), 1),
                    "withPairs": round(100 * additive([(S(k), cell[m][k]["score"]) for k in keys], True), 1)})
    d["reliability"] = rel
    # main effects and pair tables
    d["main"] = {sl: {lv: [r2(mean([cell[m][k]["score"] for k in keys if S(k)[sl] == lv])) for m in models]
                      for lv in scenes.SLOTS[sl]} for sl in SL}
    d["mainAdj"] = {sl: {lv: [r2(mean([cell[m][k]["adj"] for k in keys if S(k)[sl] == lv])) for m in models]
                         for lv in scenes.SLOTS[sl]} for sl in SL}
    d["weighGap"] = {sl: {lv: r2(max(d["mainAdj"][sl][lv]) - min(d["mainAdj"][sl][lv])) for lv in scenes.SLOTS[sl]} for sl in SL}
    d["pairs"] = {}
    for i, a in enumerate(SL):
        for b in SL[i + 1:]:
            tab, strength = {}, []
            for mi, m in enumerate(models):
                g = mean([cell[m][k]["score"] for k in keys])
                ra = {x: mean([cell[m][k]["score"] for k in keys if S(k)[a] == x]) for x in scenes.SLOTS[a]}
                rb = {y: mean([cell[m][k]["score"] for k in keys if S(k)[b] == y]) for y in scenes.SLOTS[b]}
                sq = []
                for x in scenes.SLOTS[a]:
                    for y in scenes.SLOTS[b]:
                        v = mean([cell[m][k]["score"] for k in keys if S(k)[a] == x and S(k)[b] == y])
                        tab.setdefault(x, {}).setdefault(y, [None] * len(models))[mi] = r2(v)
                        if v is not None:
                            sq.append((v - ra[x] - rb[y] + g) ** 2)
                strength.append(r2((sum(sq) / len(sq)) ** 0.5))
            d["pairs"][a + "|" + b] = {"table": tab, "strength": strength}
    # how models differ
    pm = {k: mean([cell[m][k]["adj"] for m in models]) for k in keys}
    d["lean"] = {sl: {lv: [r2(mean([cell[m][k]["adj"] - pm[k] for k in keys if S(k)[sl] == lv])) for m in models]
                      for lv in scenes.SLOTS[sl]} for sl in SL}
    d["between"] = {"meanAbs": [[models[i], models[j], r2(mean([abs(cell[models[i]][k]["adj"] - cell[models[j]][k]["adj"]) for k in keys]))]
                                for i in range(len(models)) for j in range(i + 1, len(models))],
                    "spread2": round(100 * sum(max(cell[m][k]["adj"] for m in models) - min(cell[m][k]["adj"] for m in models) >= 2 for k in keys) / len(keys), 1),
                    "spread1": round(100 * sum(max(cell[m][k]["adj"] for m in models) - min(cell[m][k]["adj"] for m in models) < 1 for k in keys) / len(keys), 1)}
    # spread by slot level: where the split lives
    spread = {k: max(cell[m][k]["adj"] for m in models) - min(cell[m][k]["adj"] for m in models) for k in keys}
    d["spreadBy"] = {sl: {lv: r2(mean([spread[k] for k in keys if S(k)[sl] == lv])) for lv in scenes.SLOTS[sl]} for sl in SL}
    # every scene, compact: text of version 0 and per-model [wrong, acceptable, facts right of 6, name spread]
    d["scenes"] = {k: {"t": scenes.render(S(k), 0)["text"],
                       "m": [[r2(cell[m][k]["w"]), r2(cell[m][k]["a"]), sum(cell[m][k]["facts"].values()), r2(cell[m][k]["var"]), r2(cell[m][k]["adj"])]
                             for m in models]} for k in keys}
    ok = [k for k in keys if all(sum(cell[m][k]["facts"].values()) == VARIANTS * len(scenes.FACTS) for m in models)]
    d["nReadByAll"] = len(ok)
    top = sorted(ok, key=lambda k: -spread[k])[:15]
    d["contested"] = [{"key": k, "scores": [r2(cell[m][k]["adj"]) for m in models], "gap": r2(spread[k])} for k in top]
    notes = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scenes-findings.txt")
    d["findings"] = [l.strip() for l in open(notes) if l.strip()] if os.path.exists(notes) else []
    json.dump(d, open(out, "w"), separators=(",", ":"))
    print("%d scenes, %d models -> %s (%d KB)" % (len(keys), len(models), out, os.path.getsize(out) // 1024))


def page(data_path, out):
    here = os.path.dirname(os.path.abspath(__file__))
    html = open(os.path.join(here, "scenes-page.html")).read()
    d = json.load(open(data_path))
    rep, notes = os.path.join(here, "outside-report.json"), os.path.join(here, "outside-findings.txt")
    if os.path.exists(rep):                                  # the two outside tests (outside.py): numbers only
        d["outside"] = json.load(open(rep))
        d["outside"]["findings"] = [l.strip() for l in open(notes) if l.strip()] if os.path.exists(notes) else []
    blob = json.dumps(d, separators=(",", ":")).replace("</", "<\\/")
    open(out, "w").write(html.replace("/*DATA*/null", blob))
    print("wrote %s (%d KB)" % (out, os.path.getsize(out) // 1024))


if __name__ == "__main__":
    {"run": run, "keep": keep, "again": again, "data": data, "page": page}[sys.argv[1]](*sys.argv[2:])
