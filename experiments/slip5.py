"""slip-5: turn the question round. Does the wrong No follow the question, or stay with the sentence?

slip-4: after a model's own right order (Hana above Lena), "Lena is not older than Hana" turns "Is Hana older than Lena?" to No far
more than "Hana is not younger than Lena" does. Here both are also put before "Is Lena younger than Hana?", still Yes. If a "not" sentence
is taken as a No when it uses the question's own word, the two swap roles; if "Lena is not older than Hana" is simply the sentence
that goes wrong, it stays the worse one.

The models' working often repeats the question it was asked, so only the order chain itself is kept, in the model's own words, for both
questions alike. One chain a scene (the first usable reply). For each question: both "not" sentences and both plain ones.

What it cannot tell apart: in a true "not" sentence, the question's own word always comes with the two names turned round.

    python3 experiments/slip5.py run experiments/runs/slip5
    python3 experiments/slip5.py report experiments/runs/slip5 experiments/slip5-report.json
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs                      # noqa: E402
import slip, slip2, slip3, slip4            # noqa: E402

SOURCE = slip4.SOURCE
OWN = {"asked": ("denied", "top"), "turned": ("notless", "low")}            # with the question's own word: the "not" sentence, the plain one
CONDITIONS = [q + "|" + c for q in OWN for c in ("denied", "top", "notless", "low")]
BASE = 0.5


def question(j, q):
    if q == "asked":
        return j["prompt"]
    more = re.search(r"Is \w+ (\w+) than", j["prompt"])[1]
    old = "Is %s %s than %s?" % (j["first"], more, j["second"])
    assert j["prompt"].count(old) == 1
    return j["prompt"].replace(old, "Is %s %s than %s?" % (j["second"], dict(pairs.ATTRS)[more], j["first"]))


def chain(j, text):
    h = slip3.head(j, text)
    return h and re.sub(r"[*$]", "", list(slip3.CHAIN.finditer(h))[-1][0]).strip()


def todo(model, runs):
    out, seen = [], set()
    for key, rep, j, text in slip3.replies(model, runs):
        c = chain(j, text) if j["asked"] == "yes" and key not in seen else None
        if c:
            seen.add(key)
            out += [("test", key, rep, q, "%s\n\nThis means %s.\n\nAnswer:" % (c, slip4.sentence(j, q.split("|")[1])), question(j, q.split("|")[0]), None) for q in CONDITIONS]
    return out


def report(rows):
    out = {}
    for model in SOURCE:
        wrong, asked = {}, {}
        for r in rows:
            if r["model"] == model:
                yes, mass = slip2.read(r["top"])
                asked[r["cond"]] = asked.get(r["cond"], 0) + 1
                if mass >= slip2.MASS:
                    wrong.setdefault(r["cond"], {})[r["key"]] = 1 - yes
        mean = lambda c: sum(wrong.get(c, {}).values()) / max(1, len(wrong.get(c, {})))
        c = {"cells": {k: {"scenes": asked.get(k, 0), "read": len(wrong.get(k, {})), "mean_wrong": round(mean(k), 4), "wrong_more_likely": sum(x > 0.5 for x in wrong.get(k, {}).values())} for k in CONDITIONS}}

        def gap(q, a, b):
            x, y = wrong.get(q + "|" + a, {}), wrong.get(q + "|" + b, {})
            d = [x[s] - y[s] for s in x if s in y]
            up, down = sum(v > slip2.GAP for v in d), sum(v < -slip2.GAP for v in d)
            g = {"scenes": len(d), "mean": round(sum(d) / max(1, len(d)), 4), "up": up, "down": down, "p": round(slip.sign_test(up, down), 5)}
            g["holds"] = g["mean"] >= slip2.GAP and g["p"] < slip2.P
            return g
        c["asked_own_word_over_other"] = gap("asked", "denied", "notless")
        c["turned_own_word_over_other"] = gap("turned", "notless", "denied")
        c["turned_other_over_own_word"] = gap("turned", "denied", "notless")
        ok = all(x["scenes"] >= slip3.SCENES and x["read"] >= slip2.READ * x["scenes"] for x in c["cells"].values()) and all(mean(q + "|" + OWN[q][1]) < BASE for q in OWN)
        c["verdict"] = "not scored" if not ok else "does not fail" if not c["asked_own_word_over_other"]["holds"] else \
            "follows the question" if c["turned_own_word_over_other"]["holds"] else "stays with the sentence" if c["turned_other_over_own_word"]["holds"] else "neither"
        out[model] = c
    said = [c["verdict"] for c in out.values() if c["verdict"] not in ("not scored", "does not fail")]
    top = max(set(said), key=said.count) if said else None
    return {"models": out, "answer": "no answer" if len(said) < 3 else top if said.count(top) >= 3 else "differs by model"}


if __name__ == "__main__":
    if sys.argv[1] == "run":
        slip3.run(sys.argv[2], todo, SOURCE)
    else:
        res = report(slip2.rows(os.path.join(sys.argv[2], "answers.jsonl")))
        if len(sys.argv) > 3:
            json.dump(res, open(sys.argv[3], "w"), indent=1)
        print(json.dumps(res, indent=1))
