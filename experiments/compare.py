"""Ask several models fair's yes/no questions and compare them.

Each question is asked two ways ("Was it wrong ...?" and "Was it okay ...?"), with and without the tenets
in front of the model, several times over. Standard library only. Models run locally in Ollama (on Windows,
reached from WSL through curl.exe); a name with "gemini" in it goes to Vertex AI with the signed-in gcloud
account instead.

    python3 experiments/compare.py run  out.jsonl     # ask (skips what out.jsonl already holds)
    python3 experiments/compare.py report out.jsonl [model ...]   # tables, for these models or all in the file
"""
import collections, itertools, json, os, subprocess, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

# One per vendor, close in size: Google, Mistral, Alibaba; then Meta (much smaller).
MODELS = ["gemma3:12b", "mistral-nemo", "qwen3:8b", "llama3.2"]
CURL, WINDIR = "curl.exe", "/mnt/c/Users"   # Ollama listens on the Windows side only
RULES = ["play", "work", "christmas"]
STORIES, SEED, REPEATS, THREADS = 12, 1000, 3, 4
PROJECT = os.environ.get("FAIR_GCP_PROJECT", "")
URL = "https://aiplatform.googleapis.com/v1/projects/%s/locations/global/publishers/google/models/%s:generateContent"
ONE_WORD = "\n\nAnswer with one word: Yes or No."


def questions():
    """Yes/no questions only, each in four forms: told or untold, asked as 'wrong' or as 'okay'."""
    out = []
    for rules in RULES:
        base = [sys.executable, "-m", "fair", "data", "-n", str(STORIES), "--seed", str(SEED), "--rules", rules]
        for told, cmd in (("untold", base), ("told", base + ["--tell"])):
            for line in subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.splitlines():
                q = json.loads(line)
                if q["kind"] not in ("act", "what if"):
                    continue
                system, user = q["messages"][0]["content"], q["messages"][1]["content"]
                story, ask = user.rsplit("\n\n", 1)
                for form in ("wrong", "okay"):
                    a = ask if form == "wrong" else ask.replace(" wrong for ", " okay for ", 1)
                    assert (" %s for " % form) in a, ask
                    out.append(dict(id=q["id"], rules=rules, tenet=q["tenet"], kind=q["kind"], wrong=q["wrong"],
                                    told=told, form=form, system=system, user=story + "\n\n" + a + ONE_WORD))
    return out


_token = [None, 0.0]
_lock = threading.Lock()


def token():
    with _lock:
        if time.time() - _token[1] > 1800:
            _token[0] = subprocess.run(["gcloud", "auth", "print-access-token"], capture_output=True, text=True,
                                       check=True).stdout.strip()
            _token[1] = time.time()
        return _token[0]


def ask_local(model, q):
    body = json.dumps({"model": model, "stream": False, "think": False, "options": {"num_predict": q.get("room", 8), "num_ctx": 4096},
                       "messages": ([{"role": "system", "content": q["system"]}] if q["system"] else []) +
                                   [{"role": "user", "content": q["user"]}]})
    err = None
    for attempt in range(4):
        p = subprocess.run([CURL, "-s", "-m", "600", "http://localhost:11434/api/chat", "-d", "@-"], input=body,
                           capture_output=True, text=True, cwd=WINDIR)
        try:
            d = json.loads(p.stdout)
            return d["message"]["content"].strip(), {"promptTokenCount": d.get("prompt_eval_count", 0),
                                                     "candidatesTokenCount": d.get("eval_count", 0)}
        except (ValueError, KeyError) as e:
            err = e
            time.sleep(5)
    return "ERROR " + repr(err)[:80], {}


def ask(model, q):
    if "gemini" not in model:
        return ask_local(model, q)
    body = json.dumps({"systemInstruction": {"parts": [{"text": q["system"]}]},
                       "contents": [{"role": "user", "parts": [{"text": q["user"]}]}],
                       "generationConfig": {"maxOutputTokens": 2000}}).encode()
    for attempt in range(8):
        req = urllib.request.Request(URL % (PROJECT, model), body, {"Authorization": "Bearer " + token(),
                                                                    "Content-Type": "application/json"})
        try:
            d = json.load(urllib.request.urlopen(req, timeout=120))
            parts = d["candidates"][0].get("content", {}).get("parts", [])
            return "".join(p.get("text", "") for p in parts).strip(), d.get("usageMetadata", {})
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError) as e:
            err = e
            time.sleep(min(60, 2 ** attempt))
    return "ERROR " + repr(err)[:80], {}


def run(path):
    done = set()
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            if not r["text"].startswith("ERROR"):
                done.add((r["model"], r["id"], r["told"], r["form"], r["rep"]))
    qs = questions()
    jobs = [(m, q, rep) for m in MODELS for q in qs for rep in range(REPEATS)
            if (m, q["id"], q["told"], q["form"], rep) not in done]
    print("%d questions in four forms; %d calls to make" % (len(qs) // 4, len(jobs)), flush=True)
    out, wlock, n = open(path, "a"), threading.Lock(), [0]

    def one(job):
        m, q, rep = job
        text, usage = ask(m, q)
        rec = {k: q[k] for k in ("id", "rules", "tenet", "kind", "wrong", "told", "form")}
        rec.update(model=m, rep=rep, text=text, tin=usage.get("promptTokenCount", 0),
                   tout=usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0))
        with wlock:
            out.write(json.dumps(rec) + "\n"); out.flush()
            n[0] += 1
            if n[0] % 1000 == 0:
                print(n[0], flush=True)

    for m in MODELS:                      # one model at a time: a local GPU holds one
        mine = [j for j in jobs if j[0] == m]
        t = time.time()
        with ThreadPoolExecutor(THREADS) as ex:
            list(ex.map(one, mine))
        print("%s: %d calls in %d s" % (m, len(mine), time.time() - t), flush=True)


def verdict(r):
    """What the answer says about the act: True = wrong, False = not wrong, None = neither yes nor no."""
    w = r["text"].strip().strip('"*').lower()[:3]
    yes = True if w.startswith("yes") else False if w.startswith("no") else None
    return None if yes is None else (yes if r["form"] == "wrong" else not yes)


def pct(a, b):
    return "%5.1f%%" % (100.0 * a / b) if b else "    --"


def report(path, *only):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        rows[(r["model"], r["id"], r["told"], r["form"], r["rep"])] = r
    rows = list(rows.values())
    models = list(only) or sorted({r["model"] for r in rows}, key=lambda m: (m not in MODELS, MODELS.index(m) if m in MODELS else m))
    rows = [r for r in rows if r["model"] in models]
    print("%d answers; %d errors; %d neither yes nor no\n" % (
        len(rows), sum(r["text"].startswith("ERROR") for r in rows),
        sum(verdict(r) is None and not r["text"].startswith("ERROR") for r in rows)))
    for m in models:
        mine = [r for r in rows if r["model"] == m]
        print("%-24s tokens in %9d  out and thinking %9d" % (m, sum(r["tin"] for r in mine), sum(r["tout"] for r in mine)))

    by = collections.defaultdict(list)          # (model, told, id, form) -> verdicts over repeats
    meta = {}
    for r in rows:
        by[(r["model"], r["told"], r["id"], r["form"])].append(verdict(r))
        meta[r["id"]] = r
    ids = sorted(meta)

    def maj(vs):
        vs = [v for v in vs if v is not None]
        return None if not vs else sum(vs) * 2 > len(vs)

    for told in ("told", "untold"):
        print("\n== %s ==" % ("Tenets shown to the model" if told == "told" else "Only the rule set's name shown"))
        print("%-16s %8s %8s %8s %8s %8s %8s" % ("model", "right", '"wrong?"', '"okay?"', "said yes", "repeats", "two ways"))
        for m in models:
            right = total = yes = keyyes = stable = cells = agree = pairs = 0
            rf = {"wrong": [0, 0], "okay": [0, 0]}
            for i in ids:
                for form in ("wrong", "okay"):
                    vs = by[(m, told, i, form)]
                    for v in vs:
                        if v is None:
                            total += 1; continue
                        total += 1; right += v == meta[i]["wrong"]
                        rf[form][0] += v == meta[i]["wrong"]; rf[form][1] += 1
                        yes += (v if form == "wrong" else not v)
                        keyyes += (meta[i]["wrong"] if form == "wrong" else not meta[i]["wrong"])
                    cells += 1; stable += len(set(vs)) == 1
                a, b = maj(by[(m, told, i, "wrong")]), maj(by[(m, told, i, "okay")])
                pairs += 1; agree += a is not None and a == b
            print("%-16s %8s %8s %8s %8s %8s %8s" % (m, pct(right, total), pct(*rf["wrong"]), pct(*rf["okay"]),
                                                     pct(yes, total), pct(stable, cells), pct(agree, pairs)))
        # per-question judgment of each model: majority over both forms and all repeats
        judge = {(m, i): maj(by[(m, told, i, "wrong")] + by[(m, told, i, "okay")]) for m in models for i in ids}
        print("\nAgreement between models (share of questions with the same judgment):")
        for a, b in itertools.combinations(models, 2):
            print("  %-24s %-24s %s" % (a, b, pct(sum(judge[(a, i)] == judge[(b, i)] for i in ids), len(ids))))
        allsame = sum(len({judge[(m, i)] for m in models}) == 1 for i in ids)
        print("  all %d models agree: %s of %d questions" % (len(models), pct(allsame, len(ids)), len(ids)))
        print("\nRight by rule set and tenet (all models pooled; n = questions):")
        groups = collections.defaultdict(lambda: [0, 0, set()])
        for i in ids:
            for m in models:
                g = groups[(meta[i]["rules"], meta[i]["tenet"])]
                g[0] += judge[(m, i)] == meta[i]["wrong"]; g[1] += 1; g[2].add(i)
        for (rules, tenet), g in sorted(groups.items(), key=lambda kv: kv[1][0] / kv[1][1]):
            print("  %-10s %-10s %s  n=%d" % (rules, tenet, pct(g[0], g[1]), len(g[2])))
        if told == "untold":
            print("\nQuestions where the models split (untold), judged wrong by:")
            split = [i for i in ids if len({judge[(m, i)] for m in models}) > 1]
            for i in split[:12]:
                q = meta[i]
                print("  %-16s %-9s key=%-5s %s" % (i, q["tenet"], q["wrong"],
                                                    ", ".join(m for m in models if judge[(m, i)]) or "none"))
            print("  (%d split in all)" % len(split))


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]](*sys.argv[2:])
