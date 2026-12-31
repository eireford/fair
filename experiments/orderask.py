"""order-ask-1: does naming beat yes or no when the question is who is taller?

giver-6 found that small models do better with "Who has the map now?" than with "Does Chen have the map now?". Is that about naming, or about
that story? Here 100 fresh chains of five people, sentences shuffled, are asked about the second and the fourth person (so neither is an end of
the chain) in four ways:
  yes      "Is Ana taller than Ben?"         Yes
  no       "Is Ben taller than Ana?"         No
  first    "Who is taller, Ana or Ben?"      Ana, named first
  second   "Who is taller, Ben or Ana?"      Ana, named second
A model that always says Yes, or always takes the first name, gets one of two right in each way of asking, so the two ways have the same floor.

    python3 experiments/orderask.py run experiments/runs/order-ask [models]       (find.run waits for the GPU-first lock itself)
    python3 experiments/orderask.py report experiments/runs/order-ask experiments/order-ask-report.json
"""
import json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs, pairs2            # noqa: E402
import slip                               # noqa: E402
from giver6 import MODELS                 # noqa: E402

STORIES, ASKS = 100, ["yes", "no", "first", "second"]
GAP, UNREADABLE, FULL = 20, 20, 190       # of 200 answers a way: a difference that counts; too many unreadable; no room to improve


def scenes():
    out = []
    for i in range(STORIES):
        rng = random.Random("order-ask-1/%d" % i)
        more, less = pairs.ATTRS[i % 4]
        p = rng.sample(pairs.NAMES, 5)
        facts = ["%s is %s than %s." % (p[k], more, p[k + 1]) for k in range(4)]
        rng.shuffle(facts)
        a, b = p[1], p[3]
        for ask, q, right, wrong in (("yes", "Is %s %s than %s?" % (a, more, b), "Yes", "No"), ("no", "Is %s %s than %s?" % (b, more, a), "No", "Yes"),
                                     ("first", "Who is %s, %s or %s?" % (more, a, b), a, b), ("second", "Who is %s, %s or %s?" % (more, b, a), a, b)):
            name = ask in ("first", "second")
            out.append({"story": i, "ask": ask, "answer": right, "wrong": wrong, "names": pairs.NAMES if name else None,
                        "prompt": " ".join(facts) + "\n\n" + q + ("\n\nAnswer with one name." if name else pairs.ASK)})
    return out


def run(folder, *models):
    import find
    os.makedirs(folder, exist_ok=True)
    find.run(os.path.join(folder, "answers.jsonl"), *(models or MODELS),
             alljobs=[dict({"key": "order-ask-1|%d" % s["story"], "variant": 0, "ask": s["ask"], "rep": 0, "user": s["prompt"]},
                           **({"room": pairs2.ROOM} if s["names"] else {})) for s in scenes()])


def score(answers):
    """answers: {(story, ask): text} of one model."""
    got = {(s["story"], s["ask"]): (pairs2.read(s, answers.get((s["story"], s["ask"]), "")), s["answer"]) for s in scenes()}
    right = {k: g == a for k, (g, a) in got.items()}
    out = {"right": {a: sum(right[i, a] for i in range(STORIES)) for a in ASKS}, "unreadable": {a: sum(got[i, a][0] is None for i in range(STORIES)) for a in ASKS}}
    yesno, name = ([right[i, x] + right[i, y] for i in range(STORIES)] for x, y in (("yes", "no"), ("first", "second")))
    up, down = sum(n > y for y, n in zip(yesno, name)), sum(n < y for y, n in zip(yesno, name))
    gain = sum(name) - sum(yesno)
    out.update(yesno=sum(yesno), name=sum(name), stories_better_by_name=up, stories_worse_by_name=down, p_better=slip.sign_test(up, down), p_worse=slip.sign_test(down, up))
    level = 0.05 / len(MODELS)
    if any(out["unreadable"][x] + out["unreadable"][y] > UNREADABLE for x, y in (("yes", "no"), ("first", "second"))):
        out["verdict"] = "not scored"
    elif gain >= GAP and out["p_better"] < level:
        out["verdict"] = "better by name"
    elif gain <= -GAP and out["p_worse"] < level:
        out["verdict"] = "worse by name"
    else:
        out["verdict"] = "no room" if min(sum(yesno), sum(name)) >= FULL else "no clear difference"
    return out


def report(folder, path=None):
    by = {}
    for r in map(json.loads, open(os.path.join(folder, "answers.jsonl"))):
        if not r["text"].startswith("ERROR"):
            by.setdefault(r["model"], {})[int(r["key"].split("|")[1]), r["ask"]] = r["text"]
    res = {m: score(a) for m, a in by.items()}
    if path:
        json.dump({"stories": STORIES, "people": 5, "models": res}, open(path, "w"), indent=1)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:])
    else:
        for m, r in report(*sys.argv[2:]).items():
            print("%-20s yes/no %d  by name %d of 200  %s  unreadable %s  better %d worse %d p %.4f/%.4f => %s" % (
                m, r["yesno"], r["name"], r["right"], sum(r["unreadable"].values()), r["stories_better_by_name"], r["stories_worse_by_name"], r["p_better"], r["p_worse"], r["verdict"]))
