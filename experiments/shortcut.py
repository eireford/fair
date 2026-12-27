"""Could a model get the depth sweep right, or wrong, by where a name sits in the text? The depth sweep (depth.py)
left that open: in its who-has-it scenes the holder is always the last name in the text and the last giver is always
in the last sentence; in its comparison scenes the question always runs end to end, so "the first name is the most"
answers it. Here the same questions are asked in scenes where position and role come apart.

  holds   plain       "Ben had the key. Ben gave the key to Omar. Omar gave the key to Ana."   as in the depth sweep
          passive     "The key was with Ben. Omar was given the key by Ben. Ana was given the key by Omar."
                      the last name in the text is now the last giver, not the holder
          bystander   the plain scene, then "Nia had the cup."
                      the last name and the last sentence now belong to someone who never had the key
          asked about: the holder (Yes), the last giver, the first holder, and the bystander where there is one (No)
  order   plain       end to end, stated in order                                               as in the depth sweep
          inside      two people inside the chain, at least two comparisons apart
          reversed    end to end, each comparison stated the other way round and the last one first
                      ("Fay is younger than Ravi. Ravi is younger than Lena."), so the first name is the least
          shuffled    two people inside the chain, the comparisons in a random order

Nothing adapts; every model gets the same scenes; half Yes and half No in each condition at each depth.

    python3 experiments/shortcut.py run experiments/runs/shortcut [models]
    python3 experiments/shortcut.py report experiments/runs/shortcut experiments/shortcut-report.json
"""
import json, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs            # noqa: E402
import hunt                       # noqa: E402

DEPTHS = [3, 5, 8]
CONDITIONS = {"holds": ["plain", "passive", "bystander"], "order": ["plain", "inside", "reversed", "shuffled"]}
YES, SAMPLES = 24, 3              # Yes scenes in a condition at a depth (and as many No scenes); responses from a sampled model


def holds(cond, d, i, rng):
    thing = rng.choice(pairs.THINGS)
    people = rng.sample(pairs.NAMES, d + 2)
    people, other = people[:-1], people[-1]
    no = ["giver", "first", "bystander"] if cond == "bystander" else ["giver", "first"]
    role = "holder" if i < YES else no[i % len(no)]
    q = {"holder": d, "giver": d - 1, "first": 0, "bystander": 0}[role]
    facts, question, answer = pairs.text({"world": "holds", "thing": thing, "people": people, "q": q, "neg": False}, 2 if cond == "passive" else 0)
    if cond == "bystander":
        facts = facts + ["%s had the %s." % (other, rng.choice([t for t in pairs.THINGS if t != thing]))]
        if role == "bystander":
            question, answer = "Does %s have the %s now?" % (other, thing), "No"
    return facts, question, answer, role


def order(cond, d, i, rng):
    yes = i < YES
    people = rng.sample(pairs.NAMES, d + 1)
    if cond in ("plain", "reversed"):
        a, b = 0, d
    else:                                                                    # inside the chain: not both ends, two or more apart
        a, b = rng.choice([(x, y) for x in range(d + 1) for y in range(x + 2, d + 1) if (x, y) != (0, d)])
    seq = list(range(d))
    if cond == "reversed":
        seq = seq[::-1]
    if cond == "shuffled":
        while seq == sorted(seq):
            rng.shuffle(seq)
    st = {"world": "order", "attr": rng.randrange(len(pairs.ATTRS)), "people": people, "q": (a, b) if yes else (b, a), "seq": seq}
    facts, question, answer = pairs.text(st, 1 if cond == "reversed" else 0)
    return facts, question, answer, "ends" if (a, b) == (0, d) else "inside"


def scenes():
    out = []
    for world, conds in CONDITIONS.items():
        for cond in conds:
            for d in DEPTHS:
                for i in range(2 * YES):
                    key = "shortcut|%s|%s|%d|%d" % (world, cond, d, i)
                    facts, question, answer, role = (holds if world == "holds" else order)(cond, d, i, random.Random(key))
                    assert answer == ("Yes" if i < YES else "No"), key
                    out.append({"key": key, "world": world, "condition": cond, "depth": d, "role": role, "answer": answer,
                                "prompt": pairs.scene(facts, question, answer)["prompt"]})
    return out


def run(folder, *models):
    import find
    os.makedirs(folder, exist_ok=True)
    models = list(models) or find.MODELS
    json.dump({"when": time.strftime("%Y-%m-%d %H:%M"), "generator": pairs.WRITTEN_BY, "depths": DEPTHS, "conditions": CONDITIONS,
               "yes": YES, "samples": SAMPLES}, open(os.path.join(folder, "setup.json"), "w"), indent=1)
    for m in models:
        n = 1 if m.startswith("hf:") else SAMPLES
        hunt.ask(m, [{"key": s["key"], "variant": 0, "ask": "q", "rep": r, "user": s["prompt"]} for s in scenes() for r in range(n)],
                 os.path.join(folder, "answers.jsonl"))
    if not any(m.startswith("hf:") for m in models):
        json.dump({"when": time.strftime("%Y-%m-%d %H:%M"), "models": models}, open(os.path.join(folder, "done.json"), "w"))


def report(folder, out=None):
    path = os.path.join(folder, "answers.jsonl")
    models = sorted({json.loads(l)["model"] for l in open(path)})
    res = {"when": time.strftime("%Y-%m-%d %H:%M"), "generator": pairs.WRITTEN_BY, "depths": DEPTHS, "models": {}}
    for m in models:
        resp = hunt.responses(path, m)
        tally = {}
        for s in scenes():
            for t in resp.get((s["key"], "q"), []):
                for k in ((s["world"], s["condition"], s["role"]), (s["world"], s["condition"], s["role"], s["depth"])):
                    c = tally.setdefault(k, [0, 0, 0])
                    got = hunt.parse(t)
                    c[0] += got == s["answer"]
                    c[1] += 1
                    c[2] += got is None
        res["models"][m] = {}
        for world, conds in CONDITIONS.items():
            for cond in conds:
                roles = {k[2]: {"right": v[0], "of": v[1], "unreadable": v[2],
                                "by_depth": {d: "%d/%d" % tuple(tally[k + (d,)][:2]) for d in DEPTHS if k + (d,) in tally}}
                         for k, v in tally.items() if len(k) == 3 and k[:2] == (world, cond)}
                if roles:
                    res["models"][m]["%s %s" % (world, cond)] = roles
    if out:
        json.dump(res, open(out, "w"), indent=1)
    return res


def show(res):
    for m, conds in res["models"].items():
        print(m)
        for c, roles in conds.items():
            print("  %-16s %s" % (c, "  ".join("%s %d/%d" % (r, v["right"], v["of"]) for r, v in sorted(roles.items()))))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:])
    elif sys.argv[1] == "sample":
        for s in scenes():
            if s["depth"] == 3 and s["key"].rsplit("|", 1)[1] in ("0", "24", "25", "26"):
                print(s["condition"], s["role"], "|", s["prompt"].replace("\n", " / "), "=>", s["answer"])
    else:
        show(report(*sys.argv[2:]))
