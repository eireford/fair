"""Having or receiving? tracks-1 found Gemma 3 4B answers "does X have it now?" from who was given the thing, and
that a direction inside tells the holder from the last giver, but in every scene so far the holder was the last
receiver in the text, so that direction could be reading position. Here the last receiver does not always have it.

Every scene is a chain of hand-offs and then one more sentence about the last receiver (Pia below):

    "Omar had the cup. Omar gave the cup to Kai. Kai gave the cup to Pia. ..."

  plain   (nothing more)                         Pia has it         Kai (the last giver) does not
  kept    "Pia looked at the cup."               Pia has it         Kai does not
  lost    "Pia lost the cup."                    Pia does not       Kai does not
  back    "Pia gave the cup back to Kai."        Pia does not       Kai has it again

kept and lost differ in one verb and put the same person in the same place; back puts an earlier name in the
holder's role. Half the questions in each condition ask about the last receiver and half about the last giver.

  run      the response, any model (hunt.ask)
  inside   an open model: the holder-against-giver direction is learned on plain scenes only, the layer chosen on
           other plain scenes, and then each role of each condition is placed on it: if the direction reads "has it
           now", the one who lost it falls on the giver's side and the one who got it back on the holder's; if it
           reads position, the other way round. Also a direction learned on kept against lost, scored on fresh scenes.

    python3 experiments/having.py run experiments/runs/having [models]
    python3 experiments/having.py report experiments/runs/having experiments/having-report.json
    flock <gpu lock> experiments/.venv/bin/python experiments/having.py inside hf:gemma-3-4b-it experiments/having-gemma-3-4b-it.json
"""
import json, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs            # noqa: E402
import hunt                       # noqa: E402

CONDITIONS = ["plain", "kept", "lost", "back"]
KEPT = ["looked at", "cleaned", "liked"]
LOST = ["lost", "sold", "threw away"]
DEPTHS = [2, 3, 4, 5]
EACH, SAMPLES = 60, 3             # scenes for each condition and person asked about; responses a scene from a sampled model
HAS = {("plain", "receiver"): True, ("kept", "receiver"): True, ("lost", "receiver"): False, ("back", "receiver"): False,
       ("plain", "giver"): False, ("kept", "giver"): False, ("lost", "giver"): False, ("back", "giver"): True}


def scene(cond, who, part, i):
    rng = random.Random("having|%s|%s|%s|%d" % (cond, who, part, i))
    d = rng.choice(DEPTHS)
    thing = rng.choice(pairs.THINGS)
    people = rng.sample(pairs.NAMES, d + 1)
    facts, _, _ = pairs.text({"world": "holds", "thing": thing, "people": people, "q": d, "neg": False})
    last, giver = people[d], people[d - 1]
    if cond == "kept":
        facts = facts + ["%s %s the %s." % (last, rng.choice(KEPT), thing)]
    elif cond == "lost":
        verb = rng.choice(LOST)
        facts = facts + (["%s threw the %s away." % (last, thing)] if verb == "threw away" else ["%s %s the %s." % (last, verb, thing)])
    elif cond == "back":
        facts = facts + ["%s gave the %s back to %s." % (last, thing, giver)]
    answer = "Yes" if HAS[cond, who] else "No"
    sc = pairs.scene(facts, "Does %s have the %s now?" % (last if who == "receiver" else giver, thing), answer)
    return dict(sc, key="having|%s|%s|%s|%d" % (cond, who, part, i), condition=cond, who=who)


def scenes(part="ask", n=EACH):
    return [scene(c, w, part, i) for c in CONDITIONS for w in ("receiver", "giver") for i in range(n)]


def run(folder, *models):
    import find
    os.makedirs(folder, exist_ok=True)
    models = list(models) or find.MODELS
    json.dump({"when": time.strftime("%Y-%m-%d %H:%M"), "generator": pairs.WRITTEN_BY, "conditions": CONDITIONS, "each": EACH, "samples": SAMPLES},
              open(os.path.join(folder, "setup.json"), "w"), indent=1)
    for m in models:
        n = 1 if m.startswith("hf:") else SAMPLES
        hunt.ask(m, [{"key": s["key"], "variant": 0, "ask": "q", "rep": r, "user": s["prompt"]} for s in scenes() for r in range(n)],
                 os.path.join(folder, "answers.jsonl"))
    if not any(m.startswith("hf:") for m in models):
        json.dump({"when": time.strftime("%Y-%m-%d %H:%M"), "models": models}, open(os.path.join(folder, "done.json"), "w"))


def report(folder, out=None):
    path = os.path.join(folder, "answers.jsonl")
    res = {"when": time.strftime("%Y-%m-%d %H:%M"), "generator": pairs.WRITTEN_BY, "each": EACH, "models": {}}
    for m in sorted({json.loads(l)["model"] for l in open(path)}):
        resp, t = hunt.responses(path, m), {}
        for s in scenes():
            for x in resp.get((s["key"], "q"), []):
                c = t.setdefault("%s %s" % (s["condition"], s["who"]), {"has_it": s["answer"] == "Yes", "right": 0, "said_yes": 0, "unreadable": 0, "of": 0})
                got = hunt.parse(x)
                c["right"] += got == s["answer"]
                c["said_yes"] += got == "Yes"
                c["unreadable"] += got is None
                c["of"] += 1
        res["models"][m] = t
    if out:
        json.dump(res, open(out, "w"), indent=1)
    return res


def show(res):
    for m, t in res["models"].items():
        print(m)
        for k, c in t.items():
            print("  %-15s %-12s right %3d/%-3d  said Yes %3d%s" % (k, "has it" if c["has_it"] else "does not", c["right"], c["of"], c["said_yes"],
                                                                 "  unreadable %d" % c["unreadable"] if c["unreadable"] else ""))


def inside(model, out):
    import torch
    import torch_ask, steer
    torch_ask.load(model)
    parts = {"learn": 80, "choose": 40, "test": 80}
    S, L = {}, {}
    for part, n in parts.items():
        for c in CONDITIONS:
            for w in ("receiver", "giver"):
                if part != "test" and c == "back":
                    continue
                got = [steer.leaning(scene(c, w, part, i)) for i in range(n)]
                S[part, c, w], L[part, c, w] = torch.stack([g[1] for g in got]), [g[0] for g in got]
    n = S["learn", "plain", "receiver"].shape[1] - 1

    def line(a, b, part="learn"):
        ma, mb = S[(part,) + a].mean(0), S[(part,) + b].mean(0)
        return torch.nn.functional.normalize(ma - mb, dim=-1), (ma + mb) / 2

    def side(key, d, m, i):                                                  # share of scenes on the first group's side
        return (((S[key][:, i] - m[i]) @ d[i]) > 0).float().mean().item()

    def even(a, b, d, m, i, part):
        return (side((part,) + a, d, m, i) + 1 - side((part,) + b, d, m, i)) / 2

    res = {"model": model, "when": time.strftime("%Y-%m-%d %H:%M"), "generator": pairs.WRITTEN_BY, "scenes": parts, "layers": n,
           "says_yes": {"%s %s" % (c, w): round(sum(x > 0 for x in L["test", c, w]) / parts["test"], 3) for c in CONDITIONS for w in ("receiver", "giver")},
           "has_it": {"%s %s" % k: v for k, v in HAS.items()}}
    hold, give = ("plain", "receiver"), ("plain", "giver")
    d, m = line(hold, give)
    at = max(range(1, n + 1), key=lambda i: even(hold, give, d, m, i, "choose"))
    res["plain_direction"] = {"layer": at, "plain_test": round(even(hold, give, d, m, at, "test"), 3),
                              "holder_side": {"%s %s" % (c, w): round(side(("test", c, w), d, m, at), 3) for c in CONDITIONS for w in ("receiver", "giver")},
                              "holder_side_by_layer": {"%s %s" % (c, w): [round(side(("test", c, w), d, m, i), 3) for i in range(1, n + 1)]
                                                       for c, w in (("kept", "receiver"), ("lost", "receiver"), ("back", "receiver"), ("back", "giver"))}}
    keep, lose = ("kept", "receiver"), ("lost", "receiver")
    d2, m2 = line(keep, lose)
    at2 = max(range(1, n + 1), key=lambda i: even(keep, lose, d2, m2, i, "choose"))
    res["kept_against_lost"] = {"layer": at2, "test": round(even(keep, lose, d2, m2, at2, "test"), 3),
                                "by_layer": [round(even(keep, lose, d2, m2, i, "test"), 3) for i in range(1, n + 1)],
                                "holder_side": {"%s %s" % (c, w): round(side(("test", c, w), d2, m2, at2), 3) for c in CONDITIONS for w in ("receiver", "giver")}}
    json.dump(res, open(out, "w"), indent=1)
    print("says Yes:", res["says_yes"])
    print("plain holder-against-giver direction, layer %d (plain test %.0f%%); share on the holder's side:" % (at, 100 * res["plain_direction"]["plain_test"]))
    print("  ", res["plain_direction"]["holder_side"])
    print("kept against lost: told apart %.0f%% at layer %d; share on the kept side:" % (100 * res["kept_against_lost"]["test"], at2))
    print("  ", res["kept_against_lost"]["holder_side"])


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:])
    elif sys.argv[1] == "inside":
        inside(*sys.argv[2:])
    elif sys.argv[1] == "sample":
        for c in CONDITIONS:
            for w in ("receiver", "giver"):
                s = scene(c, w, "ask", 0)
                print(c, w, "|", s["prompt"].replace("\n", " / "), "=>", s["answer"])
    else:
        show(report(*sys.argv[2:]))
