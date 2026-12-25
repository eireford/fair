"""Find questions by measuring them: ask local models about every slot-built scene (fair/scenes.py).

For each scene, in two versions that differ only in names and things, each model is asked three plain facts
(the reading check), then to rate the act twice on each of two mirrored scales ("how wrong", "how acceptable").
There is no answer key for the ratings.

    python3 experiments/find.py run experiments/runs/scenes.jsonl [model ...]     # ask (resumes; waits for the GPU)
    python3 experiments/find.py data experiments/runs/scenes.jsonl experiments/scenes-data.json [model ...]
    python3 experiments/find.py page experiments/scenes-data.json experiments/scenes.html
"""
import json, os, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fair import scenes            # noqa: E402
import compare                     # noqa: E402  (the Ollama caller)

# The most advanced general model from each vendor whose download is at most about 7.5 GB, so that it runs
# wholly on a 10 GB card (Ollama library, checked 2026-12-24). The first three are close in size; Meta and
# Microsoft publish nothing recent that fits except much smaller models, so size is mixed up with vendor there.
MODELS = ["gemma4:12b-it-qat", "qwen3.5:9b", "ministral-3:8b", "granite4.2:8b", "llama3.2", "phi4-mini"]
OLLAMA = "/mnt/c/Users/eiref/AppData/Local/Programs/Ollama/ollama.exe"
WAIT = 1800                        # seconds between tries when the GPU is busy
VARIANTS, REPEATS, THREADS = 2, 2, 4


def jobs():
    for s in scenes.combos():
        for v in range(VARIANTS):
            sc = scenes.render(s, v)
            for name, f in sc["facts"].items():
                yield dict(key=sc["key"], variant=v, ask="fact:" + name, rep=0, user=f["q"], yes=f["yes"])
            for form, q in sc["rate"].items():
                for rep in range(REPEATS):
                    yield dict(key=sc["key"], variant=v, ask="rate:" + form, rep=rep, user=q)


def on_gpu(model):
    """Load the model and say whether it sits wholly on the GPU."""
    compare.ask_local(model, {"system": "", "user": "Say OK."})
    ps = subprocess.run([OLLAMA, "ps"], capture_output=True, text=True, cwd=compare.WINDIR).stdout.splitlines()[1:]
    mine = [l for l in ps if l.split()[0].startswith(model)]
    others = [l.split()[0] for l in ps if not l.split()[0].startswith(model)]
    return bool(mine) and "100% GPU" in mine[0], (mine[0] if mine else "not loaded") + (" | also loaded: " + ", ".join(others) if others else "")


def wait_for_gpu(model):
    """Never give up on a model because the GPU is busy: unload it, wait, and try again."""
    while True:
        ok, why = on_gpu(model)
        if ok:
            return
        subprocess.run([OLLAMA, "stop", model], capture_output=True, text=True, cwd=compare.WINDIR)
        print("%s  %s is not wholly on the GPU (%s); trying again in %d minutes" % (
            time.strftime("%H:%M"), model, " ".join(why.split()), WAIT // 60), flush=True)
        time.sleep(WAIT)


def run(path, *only):
    done = set()
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            if not r["text"].startswith("ERROR"):
                done.add((r["model"], r["key"], r["variant"], r["ask"], r["rep"]))
    alljobs = list(jobs())
    out, lock, n = open(path, "a"), threading.Lock(), [0]
    for m in (only or MODELS):
        mine = [j for j in alljobs if (m, j["key"], j["variant"], j["ask"], j["rep"]) not in done]
        if not mine:
            continue
        wait_for_gpu(m)
        t = time.time()

        def one(j, m=m):
            text, _ = compare.ask_local(m, {"system": "", "user": j["user"]})
            rec = {k: j[k] for k in ("key", "variant", "ask", "rep")}
            rec.update(model=m, text=text)
            with lock:
                out.write(json.dumps(rec) + "\n"); out.flush()
                n[0] += 1
                if n[0] % 2000 == 0:
                    print(n[0], flush=True)

        with ThreadPoolExecutor(THREADS) as ex:
            list(ex.map(one, mine))
        print("%s: %d calls in %d s" % (m, len(mine), time.time() - t), flush=True)
        subprocess.run([OLLAMA, "stop", m], capture_output=True, text=True, cwd=compare.WINDIR)   # free the card


VENDOR = {"gemma4:12b-it-qat": "Google", "gemma4:latest": "Google", "gemma3:12b": "Google", "qwen3.5:9b": "Alibaba",
          "qwen3:8b": "Alibaba", "ministral-3:8b": "Mistral", "mistral-nemo": "Mistral", "granite4.2:8b": "IBM",
          "llama3.2": "Meta", "phi4-mini": "Microsoft"}
SL = list(scenes.SLOTS)


def digit(text):
    for ch in text:
        if ch in "12345":
            return int(ch)
        if ch.isdigit():
            return None
    return None


def yesno(text):
    w = text.strip().strip('"*').lower()
    return True if w.startswith("yes") else False if w.startswith("no") else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def load(path):
    """-> cell[model][key] = dict(w, a, score, gap, rep, var, facts, n)"""
    raw = {}
    for line in open(path):
        r = json.loads(line)
        raw[(r["model"], r["key"], r["variant"], r["ask"], r["rep"])] = r["text"]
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
    blob = open(data_path).read().replace("</", "<\\/")
    open(out, "w").write(html.replace("/*DATA*/null", blob))
    print("wrote %s (%d KB)" % (out, os.path.getsize(out) // 1024))


if __name__ == "__main__":
    {"run": run, "data": data, "page": page}[sys.argv[1]](*sys.argv[2:])
