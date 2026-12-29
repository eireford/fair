"""slip-4: is it the word "not", or what the sentence means?

slip-3: after a model's own right order (Hana above Lena), the true sentence "Lena is not older than Hana" brings a wrong No to
"Is Hana older than Lena?" in four of five local models. Here "not" is put in true sentences that deny nothing like the question.
Same working, same cut and same raw prompts as slip3.py; Yes questions only, where the failure is. Each "not" sentence
has a partner without it:

  denied    "Lena is not older than Hana"      top    "Hana is older than Lena"      the failure itself, asked again
  notless   "Hana is not younger than Lena"    low    "Lena is younger than Hana"    supports Yes, with "not"
  notother  "Mo is not older than Ana"         other  "Ana is older than Mo"         two other people

    python3 experiments/slip4.py run experiments/runs/slip4
    python3 experiments/slip4.py report experiments/runs/slip4 experiments/slip4-report.json
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs                      # noqa: E402
import room, slip, slip2, slip3             # noqa: E402

SOURCE = {m: s for m, s in slip3.SOURCE.items() if m != "llama3.2"}
PARTNER = {"denied": "top", "notless": "low", "notother": "other"}
CONDITIONS = [c for pair in PARTNER.items() for c in pair]


def sentence(j, cond):
    if cond in ("top", "low", "denied", "other"):
        return slip2.sentence(j, cond, None)
    more = re.search(r"Is \w+ (\w+) than", j["prompt"])[1]
    if cond == "notless":
        return "%s is not %s than %s" % (j["first"], dict(pairs.ATTRS)[more], j["second"])
    rest = [x for x in j["people"] if x not in (j["first"], j["second"])]
    return "%s is not %s than %s" % (rest[-1], more, rest[0])


def todo(model, runs):
    out = []
    for key, rep, j, text in slip3.replies(model, runs):
        h = slip3.head(j, text) if j["asked"] == "yes" else None
        out += [("test", key, rep, c, h + "\n\nThis means %s.\n\nAnswer:" % sentence(j, c), j["prompt"], None) for c in CONDITIONS] if h else []
    return out


def report(rows):
    out = {}
    for model in SOURCE:
        wrong, asked, read = {}, {}, {}
        for r in rows:
            if r["model"] == model:
                yes, mass = slip2.read(r["top"])
                asked[r["cond"]] = asked.get(r["cond"], 0) + 1
                if mass >= slip2.MASS:
                    read[r["cond"]] = read.get(r["cond"], 0) + 1
                    wrong.setdefault(r["cond"], {}).setdefault(r["key"], []).append(1 - yes)
        mean = {c: {s: sum(v) / len(v) for s, v in w.items()} for c, w in wrong.items()}                  # a scene is the unit
        c = {"cells": {k: {"replies": asked[k], "read": read.get(k, 0), "scenes": len(mean.get(k, {})), "mean_wrong": round(sum(mean.get(k, {}).values()) / max(1, len(mean.get(k, {}))), 4),
                           "wrong_more_likely": sum(x > 0.5 for x in mean.get(k, {}).values())} for k in CONDITIONS if k in asked}, "not_over_partner": {}}
        for a, b in PARTNER.items():
            d = [mean[a][s] - mean[b][s] for s in mean.get(a, {}) if s in mean.get(b, {})]
            up, down = sum(v > slip2.GAP for v in d), sum(v < -slip2.GAP for v in d)
            g = {"scenes": len(d), "mean": round(sum(d) / max(1, len(d)), 4), "up": up, "down": down, "p": round(slip.sign_test(up, down), 5)}
            g["holds"] = g["mean"] >= slip2.GAP and g["p"] < slip2.P
            c["not_over_partner"][a] = g
        ok = len(c["cells"]) == len(CONDITIONS) and all(x["read"] >= slip2.READ * x["replies"] for x in c["cells"].values())
        word = [c["not_over_partner"][a]["holds"] for a in ("notless", "notother")]
        c["verdict"] = "not scored" if not ok else "does not fail" if not c["not_over_partner"]["denied"]["holds"] else \
            "the word" if all(word) else "in between" if any(word) else "the claim denied"
        out[model] = c
    said = [c["verdict"] for c in out.values() if c["verdict"] in ("the word", "in between", "the claim denied")]
    top = max(set(said), key=said.count) if said else None
    return {"models": out, "answer": top if len(said) >= 3 and said.count(top) >= 3 else "differs by model" if len(said) >= 3 else "no answer"}


if __name__ == "__main__":
    if sys.argv[1] == "run":
        slip3.run(sys.argv[2], todo, SOURCE)
    else:
        res = report(slip2.rows(os.path.join(sys.argv[2], "answers.jsonl")))
        if len(sys.argv) > 3:
            json.dump(res, open(sys.argv[3], "w"), indent=1)
        print(json.dumps(res, indent=1))
