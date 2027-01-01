"""not-3: why does "which one did not happen?" fail in the rules story: having to apply a rule, or the wording?

not-2 found that the failure belongs to the alarm-and-door scenes and not to chores. Here are the same 160 scenes, each told four ways:
  rule    as before: two rules, then what happened at the door and the tank; the model must work out which device worked
  told    only the outcome:             "This morning the lamp turned on. This morning the sprinkler did not run."
  still   the same without "not":       "This morning the lamp turned on. This morning the sprinkler stayed off."
  both    the rules text, and then the outcome in the words of `still`; nothing is left to work out, but the rules are still there
Each is asked four ways: happened, did (right: Yes), idle (right: No) and not, in the words of not-2.

    python3 experiments/notask3.py run experiments/runs/not-ask-3 [models]       (find.run waits for the GPU-first lock itself)
    python3 experiments/notask3.py report experiments/runs/not-ask-3 experiments/not-ask-3-report.json
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs, pairs2            # noqa: E402
import hunt, notask, notask2, slip        # noqa: E402
from giver6 import MODELS                 # noqa: E402

SCENES, KNOWS, UNREADABLE, GAP = notask.SCENES, notask.KNOWS, notask.UNREADABLE, notask.GAP
TEXTS, ASKS = ["rule", "told", "still", "both"], ["happened", "did", "idle", "not"]
STAYED = {"alarm": "silent", "lamp": "off", "bell": "silent", "sprinkler": "off", "flag": "down"}


def texts(f):
    """The four tellings of one scene. The outcomes come in the order in which the rules text gives their causes."""
    h = f["happened"]
    row = {r[0].split()[1]: r for r in pairs.ROWS}
    place = lambda k: max(f["text"].find(c) for c in row[f["events"][k][0]][5:7])
    order = sorted((0, 1), key=place)
    say = lambda idle: " ".join("This morning %s." % (f["events"][k][1] if k == h else idle(f["events"][k][0])) for k in order)
    told = say(lambda n: "the %s did not %s" % (n, row[n][3]))
    still = say(lambda n: "the %s stayed %s" % (n, STAYED[n]))
    return {"rule": f["text"], "told": told, "still": still, "both": f["text"] + " " + still}


def scenes():
    out = []
    for f in notask2.facts():
        if f["world"] != "rule":
            continue
        ev, h = f["events"], f["happened"]
        for t, text in texts(f).items():
            for ask, words, right in (("happened", "happened", h), ("not", "did not happen", 1 - h)):
                out.append({"world": t, "scene": f["scene"], "ask": ask, "answer": ev[right][0], "wrong": ev[1 - right][0], "names": pairs2.DEVICES, "first": right == 0,
                            "prompt": text + "\n\nWhich of these %s this morning: %s, or %s?\n\nAnswer with one word: %s or %s." % (words, ev[0][1], ev[1][1], ev[0][0], ev[1][0])})
            for ask, k, a in (("did", h, "Yes"), ("idle", 1 - h, "No")):
                out.append({"world": t, "scene": f["scene"], "ask": ask, "answer": a, "wrong": "No" if a == "Yes" else "Yes", "names": None,
                            "prompt": text + "\n\n%s this morning?" % ev[k][2] + pairs.ASK})
    return out


def run(folder, *models):
    import find
    os.makedirs(folder, exist_ok=True)
    find.run(os.path.join(folder, "answers.jsonl"), *(models or MODELS),
             alljobs=[dict({"key": "not-3|%s|%d" % (s["world"], s["scene"]), "variant": 0, "ask": s["ask"], "rep": 0, "user": s["prompt"]},
                           **({"room": pairs2.ROOM} if s["names"] else {})) for s in scenes()])


def score(answers, made=None, texts=None, base="rule"):
    """answers: {(text, scene, ask): reply} of one model. Each telling is judged on the scenes where the model knows both facts in it;
    a telling is compared with the base telling (`rule`) on the scenes known in both.
    Without the rules, two scenes that differ only in the order of the rules become one text (80 of the 160 are distinct), so each text counts once."""
    made, texts = made or scenes(), texts or TEXTS
    got = {(s["world"], s["scene"], s["ask"]): (pairs2.read(s, answers.get((s["world"], s["scene"], s["ask"]), "")), s["answer"], s["wrong"]) for s in made}
    text, same = {(s["world"], s["scene"]): s["prompt"] for s in made if s["ask"] == "not"}, {}
    for (t, i), x in text.items():
        same.setdefault((t, x), i)                                           # the first scene with this text stands for all of them
    first = {(s["world"], s["scene"]): s["first"] for s in made if s["ask"] == "not"}
    right, out, level = {k: g == a for k, (g, a, _) in got.items()}, {}, 0.05 / len(MODELS)
    known = {t: [i for i in range(SCENES) if all(right[t, i, a] for a in ("happened", "did", "idle"))] for t in texts}
    once = {t: [i for i in known[t] if same[t, text[t, i]] == i] for t in texts}
    for t in texts:
        n, r = len(once[t]), {"right": {a: sum(right[t, i, a] for i in range(SCENES)) for a in ASKS}, "unreadable": {a: sum(got[t, i, a][0] is None for i in range(SCENES)) for a in ASKS}}
        wrong = sum(got[t, i, "not"][0] == got[t, i, "not"][2] for i in once[t])
        r.update(known=n, named_the_one_that_happened=wrong)
        # right answers to `not` when the answer is listed first, and when it is listed second: [right, of]
        r["by_place"] = {p: [sum(right[t, i, "not"] for i in range(SCENES) if first[t, i] == v), sum(first[t, i] == v for i in range(SCENES))] for p, v in (("first", True), ("second", False))}
        if n < KNOWS or any(u > UNREADABLE * SCENES for u in r["unreadable"].values()):
            out[t] = dict(r, verdict="not scored")
            continue
        r["interval"] = [round(x, 3) for x in hunt.wilson(wrong, n)]
        r["verdict"] = "names the wrong event" if r["interval"][0] > 0.5 else "mostly right" if r["interval"][1] < 0.5 else "no better than guessing"
        out[t] = r
    for t in [t for t in texts if t != base]:
        if "not scored" in (out[base]["verdict"], out[t]["verdict"]):
            continue
        both = sorted(set(known[base]) & set(known[t]))
        net = {}
        for i in both:
            net[text[t, i]] = net.get(text[t, i], 0) + right[t, i, "not"] - right[base, i, "not"]
        n, up, down = len(net), sum(v > 0 for v in net.values()), sum(v < 0 for v in net.values())
        p, q = slip.sign_test(up, down), slip.sign_test(down, up)
        out[t]["against_" + base] = {"texts": n, "better": up, "worse": down, "p": p, "verdict": "not scored" if n < KNOWS else
                                  "helps" if up - down >= GAP * n and p < level else "harms" if down - up >= GAP * n and q < level else "no clear difference"}
    return out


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
                    t, r["right"], sum(r["unreadable"].values()), r["known"], r["named_the_one_that_happened"], r.get("interval"), r["verdict"], r["by_place"], r.get("against_rule")))
