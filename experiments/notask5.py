"""not-5: how much extra text does it take, does its place matter, and do the stories about chores fail too?

not-4 found that Gemma 3 4B names the wrong event once seven unrelated sentences stand before a plainly stated outcome. Seven tellings of 160 scenes:
  none     only the outcome: "This morning the lamp turned on. This morning the sprinkler stayed off." (the texts of `still` in not-3 and not-4)
  one, three, seven    that many unrelated sentences before it; the shorter sets are the last sentences of the longer one
  after    the same seven sentences after it
  chores   the stories about chores of not-2, as they were
  chores7  the same with seven unrelated sentences before them
The unrelated sentences are drawn anew, so `seven` repeats not-4 with other text. Each is asked four ways: happened, did (right: Yes), idle (right: No), not.

    python3 experiments/notask5.py run experiments/runs/not-ask-5 [models]       (find.run waits for the GPU-first lock itself)
    python3 experiments/notask5.py report experiments/runs/not-ask-5 experiments/not-ask-5-report.json
"""
import hashlib, json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs, pairs2                    # noqa: E402
import hunt, notask2, notask3, slip               # noqa: E402
from giver6 import MODELS                         # noqa: E402

SCENES, KNOWS, UNREADABLE, GAP, ASKS = notask3.SCENES, notask3.KNOWS, notask3.UNREADABLE, notask3.GAP, notask3.ASKS
TEXTS = ["none", "one", "three", "seven", "after", "chores", "chores7"]
TESTS = [("one", "none"), ("three", "none"), ("seven", "none"), ("seven", "after"), ("chores7", "chores")]      # is the first worse than the second?
# sentences that touch a chore or what people did instead of it (a swept floor, the fence, bread, a newspaper, the radio) are left out
EXTRA = [x for x in pairs.NEUTRAL if not any(w in x for w in ("floor", "fence", "bread", "newspaper", "radio"))]
LEVEL = 0.05 / len(MODELS) / len(TESTS)


def scenes():
    out = []
    bare = {("none", s["scene"], s["ask"]): s for s in notask3.scenes() if s["world"] == "still"}
    bare.update({("chores", s["scene"], s["ask"]): s for s in notask2.scenes() if s["world"] == "chores" and s["ask"] in ASKS})
    for (base, i, _), s in bare.items():
        text, question = s["prompt"].split("\n\n", 1)
        extra = random.Random("not-5|%s|%d" % (base, i)).sample(EXTRA, 7)
        front = lambda k: " ".join(extra[7 - k:]) + " " + text
        told = {"none": text, "one": front(1), "three": front(3), "seven": front(7), "after": text + " " + " ".join(extra)} if base == "none" else {"chores": text, "chores7": front(7)}
        out += [dict(s, world=t, base=text, prompt=x + "\n\n" + question) for t, x in told.items()]
    return out


def digest():
    return hashlib.sha256("\n".join("%s|%d|%s|%s" % (s["world"], s["scene"], s["ask"], s["prompt"]) for s in scenes()).encode()).hexdigest()


def run(folder, *models):
    import find
    os.makedirs(folder, exist_ok=True)
    find.run(os.path.join(folder, "answers.jsonl"), *(models or MODELS),
             alljobs=[dict({"key": "not-5|%s|%d" % (s["world"], s["scene"]), "variant": 0, "ask": s["ask"], "rep": 0, "user": s["prompt"]},
                           **({"room": pairs2.ROOM} if s["names"] else {})) for s in scenes()])


def score(answers, made=None):
    """answers: {(telling, scene, ask): reply} of one model. Judged on scenes whose two facts the model knows in that telling.
    Two scenes can share one outcome and question, so comparisons count each bare text and question once (80 in the alarm-and-door stories)."""
    made = made or scenes()
    got = {(s["world"], s["scene"], s["ask"]): (pairs2.read(s, answers.get((s["world"], s["scene"], s["ask"]), "")), s["answer"], s["wrong"]) for s in made}
    group = {(s["world"], s["scene"]): (s["base"], s["prompt"].split("\n\n", 1)[1]) for s in made if s["ask"] == "not"}
    right, out = {k: g == a for k, (g, a, _) in got.items()}, {"tellings": {}, "tests": {}}
    known = {t: [i for i in range(SCENES) if all(right[t, i, a] for a in ("happened", "did", "idle"))] for t in TEXTS}
    for t in TEXTS:
        n, wrong = len(known[t]), sum(got[t, i, "not"][0] == got[t, i, "not"][2] for i in known[t])
        r = {"right": {a: sum(right[t, i, a] for i in range(SCENES)) for a in ASKS}, "unreadable": {a: sum(got[t, i, a][0] is None for i in range(SCENES)) for a in ASKS},
             "known": n, "distinct": len({group[t, i] for i in known[t]}), "named_the_one_that_happened": wrong}
        if r["distinct"] < KNOWS or any(u > UNREADABLE * SCENES for u in r["unreadable"].values()):
            r["verdict"] = "not scored"
        else:
            r["interval"] = [round(x, 3) for x in hunt.wilson(wrong * r["distinct"] / n, r["distinct"])]          # as wide as the distinct texts allow
            r["verdict"] = "names the wrong event" if r["interval"][0] > 0.5 else "mostly right" if r["interval"][1] < 0.5 else "no better than guessing"
        out["tellings"][t] = r
    for t, base in TESTS:
        net = {}
        for i in set(known[t]) & set(known[base]):
            net[group[t, i]] = net.get(group[t, i], 0) + right[base, i, "not"] - right[t, i, "not"]
        n, worse, better = len(net), sum(v > 0 for v in net.values()), sum(v < 0 for v in net.values())
        p, bad = slip.sign_test(worse, better), "not scored" in (out["tellings"][t]["verdict"], out["tellings"][base]["verdict"])
        out["tests"]["%s against %s" % (t, base)] = {"texts": n, "worse": worse, "better": better, "p": p, "verdict": "not scored" if bad or n < KNOWS else
                                                     "worse" if worse - better >= GAP * n and p < LEVEL else "not shown"}
    return out


def report(folder, path=None):
    by, made = {}, scenes()
    for r in map(json.loads, open(os.path.join(folder, "answers.jsonl"))):
        if not r["text"].startswith("ERROR"):
            _, t, i = r["key"].split("|")
            by.setdefault(r["model"], {})[t, int(i), r["ask"]] = r["text"]
    res = {m: score(a, made) for m, a in by.items()}
    if path:
        json.dump({"scenes": SCENES, "models": res}, open(path, "w"), indent=1)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:])
    else:
        for m, r in report(*sys.argv[2:]).items():
            print(m)
            for t, x in r["tellings"].items():
                print("  %-7s right %s unread %s | known %d (%d distinct), names the one that happened %d %s => %s" % (
                    t, x["right"], sum(x["unreadable"].values()), x["known"], x["distinct"], x["named_the_one_that_happened"], x.get("interval"), x["verdict"]))
            for t, x in r["tests"].items():
                print("     ", t, x)
