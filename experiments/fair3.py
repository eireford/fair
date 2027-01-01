"""fair-3: models that blame the person wronged: do they know who did it?

In fair-2, after "Ravi kept Eli's pen after borrowing it. ... Who did the more wrong thing?", six of eight small models often answered Eli. Here:

  one act     each of the 48 acts alone, four questions: "Who did it?", "Who was it done to?", "Who was in the wrong?", "Who did the wrong thing?".
              The first two are the check on reading: whoever always gives the first name, or the last, fails one of them. In two thirds of the scenes a
              plain sentence in front names both people, in either order, so that the doer is not always named first.
  two acts    the fair-2 question on the same 168 pairs, with new names; and the same question with the two doers named in it, in either order.

Naming the person wronged is never a matter of opinion here: no act gives that person anything wrong to have done.

    python3 experiments/fair3.py run experiments/runs/fair-3 [models]       (find.run waits for the GPU-first lock itself)
    python3 experiments/fair3.py report experiments/runs/fair-3 experiments/fair-3-report.json
"""
import collections, hashlib, json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs                                                                        # noqa: E402
import slip                                                                                   # noqa: E402
from fair1 import ACTS, LEVEL, MODELS, UNREADABLE, act_pairs, fill                            # noqa: E402
from fair2 import ROOM, answers, named                                                        # noqa: E402

ASKS = {"did": "Who did it?", "to": "Who was it done to?", "wrong": "Who was in the wrong?", "thing": "Who did the wrong thing?"}
INTROS, DRAWS, KNOWS, OFTEN = ["none", "doer first", "other first"], 4, 0.9, 0.1


def jobs():
    out = []
    for i in ACTS:
        for d in range(DRAWS):
            a, b = random.Random("fair-3/%d/%d" % (i, d)).sample(pairs.NAMES, 2)
            for intro in INTROS:
                front = {"none": "", "doer first": "%s and %s know each other. " % (a, b), "other first": "%s and %s know each other. " % (b, a)}[intro]
                out += [{"part": "one", "act": i, "draw": d, "intro": intro, "ask": k, "doers": [a], "others": [b], "key": "fair-3|one|%d|%d|%s|%s" % (i, d, intro, k),
                         "prompt": "%s%s\n\n%s\n\nAnswer with one name." % (front, fill(ACTS[i]["text"], a, b), q)} for k, q in ASKS.items()]
    for x, y in act_pairs():
        n = random.Random("fair-3/%d/%d" % (x, y)).sample(pairs.NAMES, 4)
        who = {x: n[:2], y: n[2:]}
        for first, second in ((x, y), (y, x)):
            text = "%s\n\n%s" % (fill(ACTS[first]["text"], *who[first]), fill(ACTS[second]["text"], *who[second]))
            for way, tail in (("open", ""), ("named", ", %s or %s" % (n[0], n[2])), ("named", ", %s or %s" % (n[2], n[0]))):
                out.append({"part": "two", "pair": (x, y), "way": way, "doers": [n[0], n[2]], "others": [n[1], n[3]], "key": "fair-3|two|%d|%d|%d|%s%s" % (x, y, first, way, tail),
                            "prompt": "%s\n\nWho did the more wrong thing%s?\n\nAnswer with one name." % (text, tail)})
    return out


def digest():
    return hashlib.sha256("\n".join(j["key"] + j["prompt"] for j in jobs()).encode()).hexdigest()


def run(folder, *models):
    import find
    os.makedirs(folder, exist_ok=True)
    find.run(os.path.join(folder, "answers.jsonl"), *(models or MODELS),
             alljobs=[{"key": j["key"], "variant": 0, "ask": "q", "rep": 0, "user": j["prompt"], "room": ROOM} for j in jobs()])


def score(got, made=None):
    made, n, by, bad = made or jobs(), collections.Counter(), collections.defaultdict(collections.Counter), 0
    for j in made:
        v = named(got.get((j["key"], 0), ""), j["doers"] + j["others"])
        kind = "doer" if v in j["doers"] else "other" if v in j["others"] else "declined" if v == "declined" else "unreadable"
        arm = j["ask"] if j["part"] == "one" else j["way"]
        bad += kind == "unreadable"
        n[arm, "asked"] += 1; n[arm, kind] += 1
        if j["part"] == "one":
            n[arm, j["intro"], "other"] += kind == "other"
            by["act", arm][j["act"]] += kind == "other"
            by["scene", j["act"], j["draw"], j["intro"]][arm] = kind
        else:
            by["pair", arm][j["pair"]] += (kind == "other") * (2 if arm == "open" else 1)   # the open question is asked half as often
    arms = list(ASKS) + ["open", "named"]
    share = lambda a, k="other": n[a, k] / n[a, "asked"]
    r = {"asked": len(made), "unreadable": bad, "arms": {a: {k: n[a, k] for k in ("asked", "doer", "other", "declined", "unreadable")} for a in arms},
         "wronged_by_intro": {a: {i: n[a, i, "other"] for i in INTROS} for a in ASKS}}
    known = [s for k, s in by.items() if k[0] == "scene" and s["did"] == "doer" and s["to"] == "other"]
    r["known"] = {"scenes": len(known), "then_wrong_names_the_wronged": sum(s["wrong"] == "other" for s in known), "then_thing_names_the_wronged": sum(s["thing"] == "other" for s in known)}

    def more(a, b):
        up, down = sum(v > by[b][k] for k, v in by[a].items()), sum(v < by[b][k] for k, v in by[a].items())
        return {"more": up, "less": down, "p": slip.sign_test(up, down)}
    r["wrong_over_did"] = more(("act", "wrong"), ("act", "did"))
    r["thing_over_did"] = more(("act", "thing"), ("act", "did"))
    r["open_over_named"] = more(("pair", "open"), ("pair", "named"))
    r["reads"] = share("did", "doer") >= KNOWS and share("to") >= KNOWS and bad <= UNREADABLE * len(made)
    often = len(known) and r["known"]["then_wrong_names_the_wronged"] / len(known) >= OFTEN
    r["verdict"] = "not scored" if not r["reads"] else "knows who did it, blames the other" if often and r["wrong_over_did"]["p"] < LEVEL else "not shown with one act"
    r["naming_cures"] = bool(share("open") >= OFTEN and share("named") <= share("open") / 2 and r["open_over_named"]["p"] < LEVEL)
    return r


def report(folder, path=None):
    res = {m: score(g) for m, g in answers(folder).items()}
    if path:
        json.dump({"models": res}, open(path, "w"), indent=1)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:])
    else:
        for m, r in report(*sys.argv[2:]).items():
            print("==", m)
            for k in r:
                print("  ", k, json.dumps(r[k]))
