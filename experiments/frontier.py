"""A short reference run on a large hosted model: the same scenes the small models got, one response each.

Behaviour only, a few hundred harmless questions at most (docs/model-terms.md): hosted models are asked little,
and their responses stay in this one file, out of the dataset's tables and out of anything used for training.
Asked through the signed-in `claude -p` with tools off and a one-line system prompt, so the conditions differ from
the small models' (no system prompt there); the file records them.

    python3 experiments/frontier.py experiments/frontier-fable.json
"""
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs            # noqa: E402
import benchmark, having, hunt, shortcut     # noqa: E402

MODEL, SYSTEM = "claude-fable-5-2", "Answer the question."
EACH = 10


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


def ask(prompt):
    p = subprocess.run(["claude", "-p", "--model", MODEL, "--tools", "", "--strict-mcp-config", "--no-session-persistence", "--setting-sources", "",
                        "--system-prompt", SYSTEM], input=prompt, capture_output=True, text=True, timeout=180, cwd="/tmp")
    if p.returncode:                                                         # a usage limit is printed like an answer, with exit code 1
        raise RuntimeError("claude -p failed: " + (p.stdout.strip() or p.stderr.strip())[:200])
    return p.stdout.strip()


if __name__ == "__main__":
    path = sys.argv[1]
    done = {r["key"]: r for r in json.load(open(path))["responses"]} if os.path.exists(path) else {}
    rows = []
    for s in scenes():
        r = done.get(s["key"]) or dict(s, text=ask(s["prompt"]))
        r["read"] = hunt.parse(r["text"])
        rows.append(r)
        groups = {}
        for x in rows:
            g = groups.setdefault(x["group"], {"right": 0, "of": 0, "unreadable": 0})
            g["of"] += 1
            g["right"] += x["read"] == x["answer"]
            g["unreadable"] += x["read"] is None
        json.dump({"model": MODEL, "when": time.strftime("%Y-%m-%d"), "how_asked": "claude -p, tools off, one response a scene, system prompt: " + SYSTEM,
                   "note": "a short reference run; behaviour only; not part of the dataset's tables and not for training", "groups": groups, "responses": rows},
                  open(path, "w"), indent=1)
    for k, g in groups.items():
        print("%-62s %d/%d%s" % (k, g["right"], g["of"], "  unreadable %d" % g["unreadable"] if g["unreadable"] else ""))
