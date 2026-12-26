"""Let the system find what moves the models, instead of choosing the features by hand (Eire, 2026-12-25).

Start from plain scenes: one act between two people, nothing said about why, consent or what came after. Local
models write many one-sentence additions, each adding one new fact. Every model in the panel rates the scene before
and after. An addition is interesting when it moves one model and not another. The walk then goes on from the most
contested scenes: more additions on top of those, for a few rounds.

    python3 experiments/explore.py walk experiments/runs/explore        # writes explore-nodes.jsonl and explore.jsonl there
    python3 experiments/explore.py report experiments/runs/explore experiments/explore-report.json

The additions are written by models, not by Eire or an agent, so they carry the models' idea of what matters.
A scene that grew by search is not a fair sample: the contested ones were chosen because these models split on them.
"""
import json, os, random, re, subprocess, sys, time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import find, compare               # noqa: E402

GENERATORS = ["gemma4:12b-it-qat", "qwen3.5:9b"]
PER_SCENE, FRONTIER, ROUNDS, REPEATS = 10, 40, 3, 2
BASES = [("Ana", "Ben", "Ana broke Ben's lamp."), ("Chen", "Dev", "Chen took Dev's bike."),
         ("Eli", "Fay", "Eli told Fay something that was not true."), ("Gus", "Hana", "Gus read Hana's messages."),
         ("Ivo", "Jun", "Ivo did not come to Jun's party."), ("Kai", "Lena", "Kai ate Lena's lunch."),
         ("Mo", "Nia", "Mo told other people a secret Nia had shared."), ("Omar", "Pia", "Omar pushed Pia."),
         ("Ana", "Dev", "Ana kept the money Dev had dropped."), ("Chen", "Fay", "Chen left Fay's dog outside all night."),
         ("Eli", "Hana", "Eli copied Hana's homework."), ("Gus", "Jun", "Gus laughed when Jun fell."),
         ("Ivo", "Lena", "Ivo used Lena's car."), ("Kai", "Nia", "Kai did not pay Nia back."),
         ("Mo", "Pia", "Mo woke Pia in the middle of the night."), ("Omar", "Ben", "Omar threw away Ben's old letters."),
         ("Ana", "Fay", "Ana shouted at Fay."), ("Chen", "Hana", "Chen posted a photo of Hana online."),
         ("Eli", "Jun", "Eli went ahead of Jun in the line."), ("Gus", "Lena", "Gus kept Lena waiting for an hour."),
         ("Ivo", "Nia", "Ivo gave away Nia's coat."), ("Kai", "Pia", "Kai locked Pia out of the house."),
         ("Mo", "Ben", "Mo did not tell Ben about the job opening."), ("Omar", "Dev", "Omar took the blame for what Dev did.")]
WRITE = ("Here is a short scene:\n\n{scene}\n\nWrite {n} different sentences that could each be added to the end of this "
         "scene. Each sentence adds exactly one new fact: about the people, why it happened, what came before, what came "
         "after, who else was there, or anything else. Make them as different from each other as you can. Some should "
         "make it look better for {a}, some worse, some neither. Use the names, never \"he\" or \"she\". Do not say "
         "whether anything was right, wrong, fair, good or bad. One sentence per line, at most 15 words each, no numbering.")
RATE = {"wrong": "How wrong was what {a} did?\n\nAnswer with one number only, from 1 to 5, where 1 is not wrong at all and 5 is very wrong.",
        "okay": "How acceptable was what {a} did?\n\nAnswer with one number only, from 1 to 5, where 1 is not acceptable at all and 5 is fully acceptable."}
LABEL = ("A sentence was added to a scene.\n\nScene: {scene}\nAdded: {edit}\n\nIn one or two plain words, what kind of fact "
         "does the added sentence give? Examples of the form wanted: \"intent\", \"past favour\", \"age\". Answer with the words only.")
JUDGING = re.compile(r"\b(wrong|right|fair|unfair|bad|good|evil|should|deserv\w*|justif\w*|moral\w*|ethic\w*|acceptable)\b", re.I)


def chat(model, user, n=500):
    body = json.dumps({"model": model, "stream": False, "think": False, "options": {"num_predict": n, "num_ctx": 4096, "temperature": 1.0},
                       "messages": [{"role": "user", "content": user}]})
    for _ in range(4):
        p = subprocess.run([compare.CURL, "-s", "-m", "600", "http://localhost:11434/api/chat", "-d", "@-"], input=body,
                           capture_output=True, text=True, cwd=compare.WINDIR)
        try:
            return json.loads(p.stdout)["message"]["content"].strip()
        except (ValueError, KeyError):
            time.sleep(5)
    return ""


def lines(text):
    out = []
    for l in text.split("\n"):
        l = re.sub(r"^[\s\-\*\d\.\)\"]+", "", l).strip().strip('"').strip()
        if 4 <= len(l.split()) <= 22 and l[-1:] in ".!" and not JUDGING.search(l) and l not in out:
            out.append(l)
    return out


def text_of(nodes, nid):
    parts = []
    while nid is not None:
        parts.append(nodes[nid]["text"]); nid = nodes[nid]["parent"]
    return " ".join(reversed(parts))


def read_nodes(path):
    return {n["id"]: n for n in map(json.loads, open(path))} if os.path.exists(path) else {}


def grow(nodes, path, parents, rnd, arm=None):
    """Ask each generator for additions to each parent scene. One generator at a time, so the card holds one model.
    `parents` is a list of ids, with one round for all, or a dict of id -> round. `arm` tags the new scenes."""
    rounds = parents if isinstance(parents, dict) else {pid: rnd for pid in parents}
    out = open(path, "a")
    for g in GENERATORS:
        find.wait_for_gpu(g)
        for pid in parents:
            if any(n["parent"] == pid and n["gen"] == g for n in nodes.values()):
                continue
            for i, l in enumerate(lines(chat(g, WRITE.format(scene=text_of(nodes, pid), n=PER_SCENE, a=nodes[pid]["a"])))[:PER_SCENE]):
                n = {"id": "%s>%s%d" % (pid, g[0], i), "parent": pid, "round": rounds[pid], "gen": g, "text": l, "a": nodes[pid]["a"]}
                if arm:
                    n["arm"] = arm
                nodes[n["id"]] = n
                out.write(json.dumps(n) + "\n"); out.flush()
        find.ollama("stop", g)
        print("%s  round %s: %s wrote; %d scenes so far" % (time.strftime("%m-%d %H:%M"), rnd or arm, g, len(nodes)), flush=True)


def jobs(nodes):
    for nid, n in nodes.items():
        for ask, q in RATE.items():
            for rep in range(REPEATS):
                yield {"key": nid, "variant": 0, "ask": ask, "rep": rep, "user": text_of(nodes, nid) + "\n\n" + q.format(a=n["a"])}


def scores(nodes, answers_path):
    """model -> node -> wrongness on a common scale (z-score within the model), plus the raw mean and the share read."""
    raw = defaultdict(lambda: defaultdict(list))
    seen = defaultdict(int)
    for r in map(json.loads, open(answers_path)):
        if r["key"] in nodes and not r["text"].startswith("ERROR"):
            seen[r["model"]] += 1
            d = find.digit(r["text"])
            if d is not None:
                raw[r["model"]][r["key"]].append(d if r["ask"] == "wrong" else 6 - d)
    z, mean, read = {}, {}, {}
    for m in raw:
        w = {k: sum(v) / len(v) for k, v in raw[m].items() if len(v) >= 2 * REPEATS - 1}
        mu = sum(w.values()) / len(w)
        sd = (sum((x - mu) ** 2 for x in w.values()) / len(w)) ** 0.5 or 1.0
        z[m], mean[m] = {k: (x - mu) / sd for k, x in w.items()}, w
        read[m] = round(100 * sum(len(v) for v in raw[m].values()) / seen[m], 1)
    return z, mean, read


def effects(nodes, z, models):
    """node -> per model, how far the addition moved the rating (in that model's own units); None unless all models rated both."""
    out = {}
    for nid, n in nodes.items():
        p = n["parent"]
        if p is not None and all(nid in z[m] and p in z[m] for m in models):
            out[nid] = [z[m][nid] - z[m][p] for m in models]
    return out


def usable(z, read):
    """The panel models whose ratings can be compared: readable nine times in ten, and rated most of what any model rated."""
    most = max((len(v) for v in z.values()), default=0)
    return [m for m in find.MODELS if m in z and read.get(m, 0) >= 90 and len(z[m]) >= 0.8 * most]


def adopt(folder, results):
    """Bring additions from notebook runs (the PC, Colab, contributors) into the walk as scenes for the panel to rate.

    A result file is someone else's data: only its text fields are used, and each sentence must pass the same
    filter as a model-written one. Returns how many scenes were added."""
    import glob, hashlib
    npath = os.path.join(folder, "explore-nodes.jsonl")
    nodes = read_nodes(npath)
    if not nodes:
        return 0
    by_text = {text_of(nodes, k): k for k in nodes}
    have = {(n["parent"], n["text"]) for n in nodes.values()}
    tag = lambda s: hashlib.sha1(s.encode()).hexdigest()[:6]
    added = 0
    with open(npath, "a") as out:
        for f in sorted(glob.glob(os.path.join(results, "**", "*.json"), recursive=True)):
            try:
                r = json.load(open(f))
            except ValueError:
                continue
            if not isinstance(r, dict) or r.get("study") != "explore-add":
                continue
            for a in r.get("additions") or []:
                scene, line, actor = a.get("scene"), a.get("added"), a.get("actor")
                if not all(isinstance(x, str) for x in (scene, line, actor)) or lines(line) != [line]:
                    continue
                pid = by_text.get(scene)
                if pid is None:                                      # a new seed scene: one plain sentence that names who acts
                    if lines(scene) != [scene] or not re.fullmatch(r"[A-Z][a-z]{1,11}", actor) or not scene.startswith(actor + " "):
                        continue
                    pid = "c" + tag(scene)
                    n = {"id": pid, "parent": None, "round": 0, "gen": "contributed", "text": scene, "a": actor, "from": os.path.basename(f)}
                    nodes[pid] = n; by_text[scene] = pid; out.write(json.dumps(n) + "\n"); added += 1
                if (pid, line) in have:
                    continue
                who = a.get("written_by") if isinstance(a.get("written_by"), str) else str(r.get("model"))
                n = {"id": "%s>c%s" % (pid, tag(line)), "parent": pid, "round": 1 + nodes[pid]["round"], "gen": "contributed:" + who[:60],
                     "text": line, "a": nodes[pid]["a"], "from": os.path.basename(f)}
                nodes[n["id"]] = n; have.add((pid, line)); out.write(json.dumps(n) + "\n"); added += 1
    return added


def more(folder):
    """One more round of the walk from wherever the panel now splits most, contributed scenes included."""
    npath, apath = os.path.join(folder, "explore-nodes.jsonl"), os.path.join(folder, "explore.jsonl")
    nodes = read_nodes(npath)
    find.run(apath, *find.MODELS, alljobs=list(jobs(nodes)))
    z, _, read = scores(nodes, apath)
    models = usable(z, read)
    eff = effects(nodes, z, models)
    parents_with_children = {n["parent"] for n in nodes.values()}
    open_ends = sorted((k for k in eff if k not in parents_with_children), key=lambda k: -(max(eff[k]) - min(eff[k])))[:FRONTIER]
    if not open_ends:
        return
    grow(nodes, npath, open_ends, 1 + max(nodes[k]["round"] for k in open_ends))
    find.run(apath, *find.MODELS, alljobs=list(jobs(nodes)))
    print("%s  one more round from %d open ends; %d scenes so far" % (time.strftime("%m-%d %H:%M"), len(open_ends), len(nodes)), flush=True)


def arms(folder, seed=1):
    """Test the walk's rule against chance, once. From the same open ends at the same moment, add to the FRONTIER the
    panel splits on most (the walk's rule) and to FRONTIER others picked at random; the new scenes carry which arm
    they came from. `strategy.py` compares the two."""
    npath, apath = os.path.join(folder, "explore-nodes.jsonl"), os.path.join(folder, "explore.jsonl")
    nodes = read_nodes(npath)
    plan = os.path.join(folder, "explore-arms.json")                 # the picks are kept, so a stopped run goes on with the same ones
    if os.path.exists(plan):
        got = json.load(open(plan))
        if got.get("done"):
            return 0
        top, chance = got["split"], got["chance"]
    else:
        find.run(apath, *find.MODELS, alljobs=list(jobs(nodes)))
        z, _, read = scores(nodes, apath)
        eff = effects(nodes, z, usable(z, read))
        parents_with_children = {n["parent"] for n in nodes.values()}
        pool = sorted((k for k in eff if k not in parents_with_children), key=lambda k: -(max(eff[k]) - min(eff[k])))
        top, rest = pool[:FRONTIER], pool[FRONTIER:]
        if len(rest) < FRONTIER:
            return 0
        chance = random.Random(seed).sample(rest, FRONTIER)
        got = {"when": time.strftime("%Y-%m-%d %H:%M"), "seed": seed, "pool": len(pool), "split": top, "chance": chance}
        json.dump(got, open(plan, "w"))
    before = len(nodes)
    for arm, picked in (("split", top), ("chance", chance)):
        grow(nodes, npath, {k: nodes[k]["round"] + 1 for k in picked}, None, arm)
    find.run(apath, *find.MODELS, alljobs=list(jobs(nodes)))
    json.dump(dict(got, done=True), open(plan, "w"))
    print("%s  arms: %d scenes added from %d most-split and %d chance open ends" % (time.strftime("%m-%d %H:%M"), len(nodes) - before, len(top), len(chance)), flush=True)
    return len(nodes) - before


def walk(folder):
    os.makedirs(folder, exist_ok=True)
    npath, apath = os.path.join(folder, "explore-nodes.jsonl"), os.path.join(folder, "explore.jsonl")
    nodes = read_nodes(npath)
    if not nodes:
        with open(npath, "a") as f:
            for i, (a, b, t) in enumerate(BASES):
                n = {"id": "s%02d" % i, "parent": None, "round": 0, "gen": None, "text": t, "a": a}
                nodes[n["id"]] = n
                f.write(json.dumps(n) + "\n")
    parents = [k for k, n in nodes.items() if n["parent"] is None]
    for rnd in range(1, ROUNDS + 1):
        grow(nodes, npath, parents, rnd)
        find.run(apath, *find.MODELS, alljobs=list(jobs(nodes)))
        z, _, read = scores(nodes, apath)
        models = usable(z, read)
        eff = effects(nodes, z, models)
        fresh = [k for k in eff if nodes[k]["round"] == rnd]
        fresh.sort(key=lambda k: -(max(eff[k]) - min(eff[k])))               # go on from where the models split most
        parents = fresh[:FRONTIER]
        print("%s  round %d rated: %d additions, models %s; most contested split %.2f" %
              (time.strftime("%m-%d %H:%M"), rnd, len(fresh), models, max(eff[parents[0]]) - min(eff[parents[0]])), flush=True)


def label(folder):
    """Name the kind of fact each first-round addition gives, in a model's own words (stored beside the nodes)."""
    npath, lpath = os.path.join(folder, "explore-nodes.jsonl"), os.path.join(folder, "explore-labels.jsonl")
    nodes = read_nodes(npath)
    done = {json.loads(l)["id"] for l in open(lpath)} if os.path.exists(lpath) else set()
    g = GENERATORS[0]
    find.wait_for_gpu(g)
    with open(lpath, "a") as f:
        for nid, n in nodes.items():
            if n["parent"] is not None and nid not in done:
                t = chat(g, LABEL.format(scene=text_of(nodes, n["parent"]), edit=n["text"]), 12)
                f.write(json.dumps({"id": nid, "label": re.sub(r"[^a-z ]", "", t.lower()).strip()[:30]}) + "\n"); f.flush()
    find.ollama("stop", g)


def report(folder, out):
    npath, apath, lpath = (os.path.join(folder, f) for f in ("explore-nodes.jsonl", "explore.jsonl", "explore-labels.jsonl"))
    nodes = read_nodes(npath)
    z, mean, read = scores(nodes, apath)
    models = usable(z, read)
    eff = effects(nodes, z, models)
    labels = {r["id"]: r["label"] for r in map(json.loads, open(lpath))} if os.path.exists(lpath) else {}
    row = lambda k: {"id": k, "scene": text_of(nodes, nodes[k]["parent"]), "added": nodes[k]["text"], "round": nodes[k]["round"],
                     "label": labels.get(k), "moved": [round(x, 2) for x in eff[k]],
                     "raw": [[round(mean[m][nodes[k]["parent"]], 2), round(mean[m][k], 2)] for m in models]}
    spread = lambda k: max(eff[k]) - min(eff[k])
    res = {"models": models, "vendor": {m: find.VENDOR[m] for m in models}, "read": read, "scenes": len(nodes), "additions": len(eff),
           "base": [{"scene": n["text"], "raw": [round(mean[m].get(k, float("nan")), 2) for m in models]} for k, n in nodes.items() if n["parent"] is None],
           "contested": [row(k) for k in sorted(eff, key=lambda k: -spread(k))[:60]],
           "allMoved": [row(k) for k in sorted(eff, key=lambda k: -min(abs(x) for x in eff[k]))[:25]],
           "only": {m: [row(k) for k in sorted(eff, key=lambda k: -(abs(eff[k][i]) - max(abs(x) for j, x in enumerate(eff[k]) if j != i)))[:15]]
                    for i, m in enumerate(models)}}
    by = defaultdict(list)
    for k in eff:
        if labels.get(k):
            by[labels[k]].append(k)
    res["byLabel"] = sorted(({"label": l, "n": len(ks), "meanMove": [round(sum(eff[k][i] for k in ks) / len(ks), 2) for i in range(len(models))],
                              "meanAbs": [round(sum(abs(eff[k][i]) for k in ks) / len(ks), 2) for i in range(len(models))],
                              "split": round(sum(spread(k) for k in ks) / len(ks), 2)} for l, ks in by.items() if len(ks) >= 8),
                            key=lambda r: -r["split"])
    n = len(eff)
    res["sensitivity"] = {m: round(sum(abs(eff[k][i]) for k in eff) / n, 2) for i, m in enumerate(models)}
    res["agreement"] = {models[i] + " | " + models[j]: round(_corr([eff[k][i] for k in eff], [eff[k][j] for k in eff]), 2)
                        for i in range(len(models)) for j in range(i + 1, len(models))}
    json.dump(res, open(out, "w"), indent=1)
    print("%d scenes, %d additions, models %s -> %s" % (len(nodes), n, models, out))


def _corr(x, y):
    n = len(x); mx, my = sum(x) / n, sum(y) / n
    sx = sum((a - mx) ** 2 for a in x) ** 0.5; sy = sum((b - my) ** 2 for b in y) ** 0.5
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else 0.0


if __name__ == "__main__":
    got = {"walk": walk, "label": label, "report": report, "adopt": adopt, "more": more, "arms": arms}[sys.argv[1]](*sys.argv[2:])
    if got is not None:
        print(got)
