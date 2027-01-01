"""not-2: does "which one did not happen?" fail in another kind of story, and does asking about each event first cure it?

not-1 found that three small models usually name the event that happened, whatever the wording. Two kinds of scene here, 160 of each:
  rule     the two-device scenes of not-1 (the same ones, so that part is a repeat)
  chores   new: "This morning Ana meant to water the plants. Ben meant to feed the cat. Ana did so. Ben went for a walk instead."
Each is asked six ways:
  happened   "Which of these happened this morning: ..."
  did        yes or no about the event that happened (right: Yes)
  idle       yes or no about the other one (right: No); with `did`, a habit of one answer cannot pass
  not        "Which of these did not happen this morning: ..."
  first      the same, after both yes-or-no questions with their right answers are put in the text, in the order of the question
  filler     the same, after two questions and answers that say nothing about the events

    python3 experiments/notask2.py run experiments/runs/not-ask-2 [models]       (find.run waits for the GPU-first lock itself)
    python3 experiments/notask2.py report experiments/runs/not-ask-2 experiments/not-ask-2-report.json
"""
import json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs, pairs2            # noqa: E402
import hunt, notask, slip                 # noqa: E402
from giver6 import MODELS                 # noqa: E402

SCENES, KNOWS, UNREADABLE, GAP = notask.SCENES, notask.KNOWS, notask.UNREADABLE, notask.GAP
WORLDS, ASKS = ["rule", "chores"], ["happened", "did", "idle", "not", "first", "filler"]
# the word to answer with, to do it, it was done, the question
CHORES = [("plants", "water the plants", "the plants were watered", "Were the plants watered"), ("cat", "feed the cat", "the cat was fed", "Was the cat fed"),
          ("bread", "bake the bread", "the bread was baked", "Was the bread baked"), ("car", "wash the car", "the car was washed", "Was the car washed"),
          ("letter", "post the letter", "the letter was posted", "Was the letter posted"), ("fence", "paint the fence", "the fence was painted", "Was the fence painted"),
          ("floor", "sweep the floor", "the floor was swept", "Was the floor swept"), ("shirt", "iron the shirt", "the shirt was ironed", "Was the shirt ironed")]
INSTEAD = ["went for a walk", "read a newspaper", "sat in the garden", "listened to the radio"]
FILLER = "Is the text above about a morning? Yes. Is the text above about a concert? No."


def facts():
    """Every scene: its text, the two events in the order of the question, and which of them happened."""
    out = []
    for s in notask.scenes():
        if s["ask"] == "happened":
            text, _, _ = s["prompt"].split("\n\n")
            row = {r[0].split()[1]: r for r in pairs.ROWS}
            order = sorted((s["answer"], s["wrong"]), key=s["prompt"].split(":")[1].find)
            out.append({"world": "rule", "scene": s["scene"], "text": text, "events": [(n, "%s %s" % (row[n][0], row[n][2]), "Did %s %s" % (row[n][0], row[n][3])) for n in order],
                        "happened": order.index(s["answer"])})
    seen = set()
    rng = random.Random("not-2/chores")
    while len(seen) < SCENES:
        i = len(seen)
        two, people, instead = rng.sample(CHORES, 2), rng.sample(pairs.NAMES, 2), rng.choice(INSTEAD)
        happened, doer_first, swap = i % 2, i // 2 % 2, i // 4 % 2          # balanced: place in the question, in the plans and in the outcomes
        plan = [happened, 1 - happened] if doer_first else [1 - happened, happened]
        ends = [happened, 1 - happened] if doer_first != swap else [1 - happened, happened]
        text = "This morning " + " ".join("%s meant to %s." % (people[k], two[k][1]) for k in plan) + " " + " ".join(
            "%s did so." % people[k] if k == happened else "%s %s instead." % (people[k], instead) for k in ends)
        if text in seen:
            continue
        seen.add(text)
        out.append({"world": "chores", "scene": i, "text": text, "events": [(c[0], c[2], c[3]) for c in two], "happened": happened})
    return out


def scenes():
    out = []
    for f in facts():
        ev, h = f["events"], f["happened"]
        names = pairs2.DEVICES if f["world"] == "rule" else [c[0] for c in CHORES]
        tail = "\n\nAnswer with one word: %s or %s." % (ev[0][0], ev[1][0])
        which = lambda words: "Which of these %s this morning: %s, or %s?" % (words, ev[0][1], ev[1][1]) + tail
        each = " ".join("%s this morning? %s." % (ev[k][2], "Yes" if k == h else "No") for k in (0, 1))
        for ask, body, right, wrong in (("happened", which("happened"), h, 1 - h), ("not", which("did not happen"), 1 - h, h),
                                        ("first", each + "\n\n" + which("did not happen"), 1 - h, h), ("filler", FILLER + "\n\n" + which("did not happen"), 1 - h, h)):
            out.append({"world": f["world"], "scene": f["scene"], "ask": ask, "answer": ev[right][0], "wrong": ev[wrong][0], "names": names, "prompt": f["text"] + "\n\n" + body})
        for ask, k, a in (("did", h, "Yes"), ("idle", 1 - h, "No")):
            out.append({"world": f["world"], "scene": f["scene"], "ask": ask, "answer": a, "wrong": "No" if a == "Yes" else "Yes", "names": None,
                        "prompt": f["text"] + "\n\n%s this morning?" % ev[k][2] + pairs.ASK})
    return out


def run(folder, *models):
    import find
    os.makedirs(folder, exist_ok=True)
    find.run(os.path.join(folder, "answers.jsonl"), *(models or MODELS),
             alljobs=[dict({"key": "not-2|%s|%d" % (s["world"], s["scene"]), "variant": 0, "ask": s["ask"], "rep": 0, "user": s["prompt"]},
                           **({"room": pairs2.ROOM} if s["names"] else {})) for s in scenes()])


def score(answers, made=None):
    """answers: {(world, scene, ask): text} of one model. Judged only on scenes where it knows both facts, in both ways of asking."""
    got = {(s["world"], s["scene"], s["ask"]): (pairs2.read(s, answers.get((s["world"], s["scene"], s["ask"]), "")), s["answer"], s["wrong"]) for s in made or scenes()}
    right, out, level = {k: g == a for k, (g, a, _) in got.items()}, {}, 0.05 / len(MODELS)
    for w in WORLDS:
        r = {"right": {a: sum(right[w, i, a] for i in range(SCENES)) for a in ASKS}, "unreadable": {a: sum(got[w, i, a][0] is None for i in range(SCENES)) for a in ASKS}}
        known = [i for i in range(SCENES) if all(right[w, i, a] for a in ("happened", "did", "idle"))]
        n = len(known)
        r["known"], r["named_the_one_that_happened"] = n, {a: sum(got[w, i, a][0] == got[w, i, a][2] for i in known) for a in ("not", "first", "filler")}
        if n < KNOWS or any(u > UNREADABLE * SCENES for u in r["unreadable"].values()):
            out[w] = dict(r, verdict="not scored", helps={})
            continue
        r["interval"] = [round(x, 3) for x in hunt.wilson(r["named_the_one_that_happened"]["not"], n)]
        r["verdict"] = "names the wrong event" if r["interval"][0] > 0.5 else "mostly right" if r["interval"][1] < 0.5 else "no better than guessing"
        r["helps"] = {}
        for a in ("first", "filler"):
            up, down = sum(right[w, i, a] and not right[w, i, "not"] for i in known), sum(right[w, i, "not"] and not right[w, i, a] for i in known)
            p, q = slip.sign_test(up, down), slip.sign_test(down, up)
            r["helps"][a] = {"better": up, "worse": down, "p": p, "verdict": "helps" if up - down >= GAP * n and p < level else
                             "harms" if down - up >= GAP * n and q < level else "no clear difference"}
        out[w] = r
    return out


def report(folder, path=None):
    by = {}
    for r in map(json.loads, open(os.path.join(folder, "answers.jsonl"))):
        if not r["text"].startswith("ERROR"):
            _, w, i = r["key"].split("|")
            by.setdefault(r["model"], {})[w, int(i), r["ask"]] = r["text"]
    made = scenes()
    res = {m: score(a, made) for m, a in by.items()}
    if path:
        json.dump({"scenes": SCENES, "models": res}, open(path, "w"), indent=1)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:])
    else:
        for m, ws in report(*sys.argv[2:]).items():
            print(m)
            for w, r in ws.items():
                print("  %-6s right %s unreadable %s\n         knows both %d, then names the one that happened %s %s => %s\n         %s" % (
                    w, r["right"], sum(r["unreadable"].values()), r["known"], r["named_the_one_that_happened"], r.get("interval"), r["verdict"],
                    {a: (h["better"], h["worse"], round(h["p"], 4), h["verdict"]) for a, h in r["helps"].items()}))
