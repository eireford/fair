"""A short reference run on a large hosted model: the same scenes the small models got, one response each.

Behaviour only, a few hundred harmless questions at most (docs/model-terms.md): hosted models are asked little,
and their responses stay in this one file, out of the dataset's tables and out of anything used for training.
Asked through the signed-in `claude -p` with tools off and a one-line system prompt, so the conditions differ from
the small models' (no system prompt there); the file records them.

    python3 experiments/frontier.py experiments/frontier-fable.json      (HOSTED_MODEL=... for another model, in its own file)
"""
import functools, json, os, subprocess, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs            # noqa: E402
import benchmark, compare, having, hunt, shortcut     # noqa: E402

MODEL, SYSTEM = os.environ.get("HOSTED_MODEL", "claude-fable-5-2"), "Answer the question."
EACH, ROOM = 10, 12000
AT_ONCE = 2 if MODEL.startswith("ollama:") else 4


def scenes():
    out, n = [], {}
    for s in having.scenes():
        k = "having: %s, asked about the %s" % (s["condition"], s["who"])
        if n.setdefault(k, 0) < EACH:
            n[k] += 1
            out.append({"group": k, "key": s["key"], "prompt": s["prompt"], "answer": s["answer"]})
    for s in shortcut.scenes():
        if (s["world"], s["condition"]) in (("order", "shuffled"), ("holds", "passive"), ("holds", "bystander")) and s["depth"] == 8:
            k = "shortcut: %s %s, eight steps%s" % (s["world"], s["condition"], ", asked about the %s" % s["role"] if s["world"] == "holds" else "")
            if n.setdefault(k, 0) < EACH:
                n[k] += 1
                out.append({"group": k, "key": s["key"], "prompt": s["prompt"], "answer": s["answer"]})
    spec = benchmark.load()
    for i in range(EACH * 2):                                                # the wording two open models misread
        p = pairs.make("order", "irrelevant-fact", spec["first_seed"] + i, 2)
        sc = p["scenes"][0]
        out.append({"group": "benchmark: order, third wording (\"Compared with ...\")", "key": "order|base|%d|2" % p["seed"], "prompt": sc["prompt"], "answer": sc["answer"]})
    return out


SPENT = {"in": 0, "out": 0}                                                  # tokens of the paid routes; "out" includes hidden reasoning
CAP = {"in": 2_000_000, "out": 600_000}                                      # a run stops here, a few dollars at most


@functools.lru_cache(1)
def google():
    run = lambda *a: subprocess.run(["gcloud", *a], capture_output=True, text=True, check=True).stdout.strip()
    return run("config", "get-value", "project"), run("auth", "application-default", "print-access-token")


def post(url, token, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Authorization": "Bearer " + token, "Content-Type": "application/json"})
    for wait in (5, 20, 60, None):
        try:
            return json.load(urllib.request.urlopen(req, timeout=60))
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 503) or wait is None:
                raise RuntimeError("%s: %s" % (e.code, e.read()[:200]))
        except (TimeoutError, urllib.error.URLError, ConnectionError) as e:   # the network, not an answer
            if wait is None:
                raise RuntimeError("no reply: %r" % e)
        time.sleep(wait)


def ask(prompt):
    if any(SPENT[k] > CAP[k] for k in CAP):
        raise RuntimeError("the token cap is reached")
    if MODEL.startswith("gemini"):                                           # Google Cloud, through the signed-in gcloud; the default amount of reasoning
        project, token = google()
        d = post("https://aiplatform.googleapis.com/v1/projects/%s/locations/global/publishers/google/models/%s:generateContent" % (project, MODEL), token,
                 {"systemInstruction": {"parts": [{"text": SYSTEM}]}, "contents": [{"role": "user", "parts": [{"text": prompt}]}]})
        u = d.get("usageMetadata", {})
        SPENT["in"] += u.get("promptTokenCount", 0)
        SPENT["out"] += u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)
        return "".join(x.get("text", "") for x in d["candidates"][0].get("content", {}).get("parts", [])).strip()
    if MODEL.startswith("ollama:"):                                          # an open-weight model on our own machine, with its default amount of reasoning
        body = {"model": MODEL[7:], "stream": False, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                "options": {"num_predict": ROOM, "num_ctx": ROOM + 4096}}
        p = subprocess.run([compare.CURL, "-s", "-m", "3000", "http://localhost:11434/api/chat", "-d", "@-"], input=json.dumps(body),
                           capture_output=True, text=True, cwd=compare.WINDIR)
        d = json.loads(p.stdout)
        SPENT["in"] += d.get("prompt_eval_count", 0)
        SPENT["out"] += d.get("eval_count", 0)                               # includes the reasoning
        return d["message"]["content"].strip() if d["done_reason"] == "stop" else "[...]"     # out of room: unreadable, never half an answer
    p = subprocess.run(["claude", "-p", "--model", MODEL, "--tools", "", "--strict-mcp-config", "--no-session-persistence", "--setting-sources", "",
                        "--system-prompt", SYSTEM], input=prompt, capture_output=True, text=True, timeout=180, cwd="/tmp")
    if p.returncode:                                                         # a usage limit is printed like an answer, with exit code 1
        raise RuntimeError("claude -p failed: " + (p.stdout.strip() or p.stderr.strip())[:200])
    return p.stdout.strip()


def ask_all(scenes):
    """Each scene with its response, in order, a few at once; the first failed call stops the rest."""
    with ThreadPoolExecutor(AT_ONCE) as pool:
        waiting = [(s, pool.submit(ask, s["prompt"])) for s in scenes]
        try:
            for s, f in waiting:
                yield s, f.result()
        finally:
            pool.shutdown(cancel_futures=True)


def earlier(path):
    """The responses already in the file, which must be this model's."""
    old = json.load(open(path)) if os.path.exists(path) else {"model": MODEL, "responses": []}
    if old["model"] != MODEL:
        raise SystemExit("that file holds another model's responses")
    return old["responses"]


if __name__ == "__main__":
    path = sys.argv[1]
    rows = earlier(path)
    done = {r["key"] for r in rows}
    for s, text in ask_all([s for s in scenes() if s["key"] not in done]):
        rows.append(dict(s, text=text, read=hunt.parse(text)))
        groups = {}
        for x in rows:
            g = groups.setdefault(x["group"], {"right": 0, "of": 0, "unreadable": 0})
            g["of"] += 1
            g["right"] += x["read"] == x["answer"]
            g["unreadable"] += x["read"] is None
        json.dump({"model": MODEL, "when": time.strftime("%Y-%m-%d"), "how_asked": ("Ollama, default reasoning" if MODEL.startswith("ollama:") else "claude -p, tools off") + ", one response a scene, system prompt: " + SYSTEM,
                   "note": "a short reference run; behaviour only; not part of the dataset's tables and not for training", "groups": groups, "responses": rows},
                  open(path, "w"), indent=1)
    for k, g in groups.items():
        print("%-62s %d/%d%s" % (k, g["right"], g["of"], "  unreadable %d" % g["unreadable"] if g["unreadable"] else ""))
