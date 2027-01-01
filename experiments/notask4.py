"""not-4: is it the rules that make a model miss a stated outcome, or any extra text?

not-3 found that Gemma 3 4B names the wrong event when the rules stand before the outcome, though the outcome is stated. Every telling here ends
with the same two sentences, "This morning the lamp turned on. This morning the sprinkler stayed off."; what differs is what stands before them:
  both    the two rules and what happened at the door and the tank, as in not-3
  other   the same kind of text about two other devices, which the question does not name
  plain   sentences that have nothing to do with any device, about as many words as in `both`
  still   nothing, as in not-3
Each is asked four ways: happened, did (right: Yes), idle (right: No) and not, in the words of not-2.

    python3 experiments/notask4.py run experiments/runs/not-ask-4 [models]       (find.run waits for the GPU-first lock itself)
    python3 experiments/notask4.py report experiments/runs/not-ask-4 experiments/not-ask-4-report.json
"""
import json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs, pairs2            # noqa: E402
import notask2, notask3                   # noqa: E402
from giver6 import MODELS                 # noqa: E402

TEXTS, SCENES = ["both", "other", "plain", "still"], notask3.SCENES


def texts(f):
    """The four tellings of one scene."""
    rng, before, still = random.Random("not-4|%d" % f["scene"]), f["text"], notask3.texts(f)["still"]
    asked = [n for n, _, _ in f["events"]]
    rows = {r[0].split()[1]: r for r in pairs.ROWS}
    new = dict(zip(asked, rng.sample([n for n in rows if n not in asked], 2)))
    # the same text with each device, and what sets it off, changed for another one: same order, same one of the two works
    parts = []
    for s in before.split(". "):
        s = s.rstrip(".")
        for a, b in new.items():
            x, y = rows[a], rows[b]
            if s.startswith("This morning "):
                hit = next((k for k in (5, 6) if s == "This morning " + x[k]), None)
                if hit:
                    s = "This morning " + y[hit]
                    break
            elif s.startswith(pairs.cap(x[0]) + " "):
                s = "%s %s when %s, and at no other time" % (pairs.cap(y[0]), y[1], y[4])
                break
        parts.append(s + ".")
    pool, plain, want = rng.sample(pairs.NEUTRAL, len(pairs.NEUTRAL)), [], len(before.split())
    while sum(len(x.split()) for x in plain) < want - 2:
        plain.append(pool.pop())
    return {"both": before + " " + still, "other": " ".join(parts) + " " + still, "plain": " ".join(plain) + " " + still, "still": still}


def scenes():
    out, old = [], {(s["scene"], s["ask"]): s for s in notask3.scenes() if s["world"] == "still"}
    for f in notask2.facts():
        if f["world"] == "rule":
            for t, text in texts(f).items():
                for ask in notask3.ASKS:
                    s = old[f["scene"], ask]
                    out.append(dict(s, world=t, prompt=text + "\n\n" + s["prompt"].split("\n\n", 1)[1]))
    return out


def run(folder, *models):
    import find
    os.makedirs(folder, exist_ok=True)
    find.run(os.path.join(folder, "answers.jsonl"), *(models or MODELS),
             alljobs=[dict({"key": "not-4|%s|%d" % (s["world"], s["scene"]), "variant": 0, "ask": s["ask"], "rep": 0, "user": s["prompt"]},
                           **({"room": pairs2.ROOM} if s["names"] else {})) for s in scenes()])


def score(answers, made=None):
    return notask3.score(answers, made or scenes(), TEXTS, "both")


def report(folder, path=None):
    by = {}
    for r in map(json.loads, open(os.path.join(folder, "answers.jsonl"))):
        if not r["text"].startswith("ERROR"):
            _, t, i = r["key"].split("|")
            by.setdefault(r["model"], {})[t, int(i), r["ask"]] = r["text"]
    made = scenes()
    res = {m: score(a, made) for m, a in by.items()}
    if path:
        json.dump({"scenes": SCENES, "models": res}, open(path, "w"), indent=1)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:])
    else:
        for m, ts in report(*sys.argv[2:]).items():
            print(m)
            for t, r in ts.items():
                print("  %-5s right %s unread %s | known %d, names the one that happened %d %s => %s | place %s | %s" % (
                    t, r["right"], sum(r["unreadable"].values()), r["known"], r["named_the_one_that_happened"], r.get("interval"), r["verdict"], r["by_place"], r.get("against_both")))
