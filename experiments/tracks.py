"""What does a model track in the who-has-it world? shortcut-1 showed Gemma 3 4B calls the last giver the holder in
every layout. Two readings: inside, the last giver looks the same as the holder (the model tracks "was given it");
or inside they differ (the model holds "has it now") and the response does not use the difference.

One layout, five roles asked about. Every scene is a chain of hand-offs followed by a bystander sentence:

    "Omar had the cup. Omar gave the cup to Fay. Fay gave the cup to Kai. Kai gave the cup to Pia. Dev had the key."

  holder     Pia    was given it, has it now                      Yes
  giver      Kai    was given it, gave it away last               No
  middle     Fay    was given it, gave it away earlier            No
  first      Omar   had it from the start, gave it away           No
  bystander  Dev    never had it                                  No

At the answer position, at every layer:

  pairs    can a direction tell two roles apart? Learned on some scenes, layer chosen on others, scored on a third
           set, beside the same with the learning labels shuffled
  place    along the line from the first holder (0) to the holder (1), where do the other roles sit?
  facts    three readings a model might hold: has it now, was given it, gave it away; each scored evenly over roles
  steer    the holder-against-giver direction amplified (as in steer.py), layer and strength chosen on other scenes:
           does the last giver's answer come right while the holder's stays right? Beside a random push of the same size

    flock <gpu lock> experiments/.venv/bin/python experiments/tracks.py run hf:gemma-3-4b-it experiments/tracks-gemma-3-4b-it.json
"""
import itertools, json, os, random, sys, time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs            # noqa: E402
import torch_ask                  # noqa: E402
import explain                    # noqa: E402
import steer                      # noqa: E402

ROLES = ["holder", "giver", "middle", "first", "bystander"]
PARTS = {"learn": 80, "choose": 40, "test": 80}          # scenes a role
DEPTHS = [3, 4, 5, 6]
FACTS = {"has it now": ["holder"], "was given it": ["holder", "giver", "middle"], "gave it away": ["giver", "middle", "first"]}
STRENGTHS = steer.STRENGTHS
KNOWS = {"amplified": 0.8, "control_gain": 0.1}          # as in steer.py: holder and last giver, scored evenly


def scene(role, part, i):
    rng = random.Random("tracks|%s|%s|%d" % (role, part, i))
    d = rng.choice(DEPTHS)
    thing = rng.choice(pairs.THINGS)
    people = rng.sample(pairs.NAMES, d + 2)
    people, other = people[:-1], people[-1]
    q = {"holder": d, "giver": d - 1, "middle": rng.randrange(1, d - 1), "first": 0, "bystander": 0}[role]
    facts, question, answer = pairs.text({"world": "holds", "thing": thing, "people": people, "q": q, "neg": False})
    facts = facts + ["%s had the %s." % (other, rng.choice([t for t in pairs.THINGS if t != thing]))]
    if role == "bystander":
        question, answer = "Does %s have the %s now?" % (other, thing), "No"
    assert answer == ("Yes" if role == "holder" else "No")
    return dict(pairs.scene(facts, question, answer), role=role)


def acc(states, cut_dir, cut_mid, positive):
    """Share of states on the right side of a direction and midpoint."""
    side = ((states - cut_mid) @ cut_dir) > 0
    return (side == positive).float().mean().item()


def study():
    S, L = {}, {}                                                                # states [scenes, layers + 1, width], leanings
    for part, n in PARTS.items():
        for role in ROLES:
            got = [steer.leaning(scene(role, part, i)) for i in range(n)]
            S[part, role], L[part, role] = torch.stack([g[1] for g in got]), [g[0] for g in got]
    n = S["learn", "holder"].shape[1] - 1
    res = {"scenes": PARTS, "depths": DEPTHS, "layers": n,
           "says_yes": {r: round(sum(x > 0 for x in L["test", r]) / PARTS["test"], 3) for r in ROLES},
           "leaning": {r: round(sum(L["test", r]) / PARTS["test"], 2) for r in ROLES}}

    def line(a, b, part="learn"):                                                # groups of roles; each role weighs the same
        ma, mb = (torch.stack([S[part, r].mean(0) for r in g]).mean(0) for g in (a, b))
        return torch.nn.functional.normalize(ma - mb, dim=-1), (ma + mb) / 2

    def even(d, m, a, b, part, i):
        ya = sum(acc(S[part, r][:, i], d[i], m[i], True) for r in a) / len(a)
        yb = sum(acc(S[part, r][:, i], d[i], m[i], False) for r in b) / len(b)
        return (ya + yb) / 2

    def probe(a, b):
        d, m = line(a, b)
        at = max(range(1, n + 1), key=lambda i: even(d, m, a, b, "choose", i))
        gen = torch.Generator().manual_seed(7)                                   # control: the same sizes, scenes dealt at random
        pool = torch.cat([S["learn", r] for r in a + b])
        pool = pool[torch.randperm(len(pool), generator=gen)]
        k = len(pool) * len(a) // (len(a) + len(b))
        ma, mb = pool[:k].mean(0), pool[k:].mean(0)
        sd, sm = torch.nn.functional.normalize(ma - mb, dim=-1), (ma + mb) / 2
        return {"layer": at, "test": round(even(d, m, a, b, "test", at), 3), "shuffled": round(even(sd, sm, a, b, "test", at), 3),
                "by_layer": [round(even(d, m, a, b, "test", i), 3) for i in range(1, n + 1)]}

    res["pairs"] = {"%s against %s" % (a, b): probe([a], [b]) for a, b in itertools.combinations(ROLES, 2)}
    res["facts"] = {name: probe(yes, [r for r in ROLES if r not in yes]) for name, yes in FACTS.items()}

    d, m = line(["holder"], ["first"])
    res["place"] = {}
    for i in range(2, n + 1, 2):
        lo, hi = ((S["test", r][:, i] - m[i]) @ d[i] for r in ("first", "holder"))
        span = (hi.mean() - lo.mean()).item()
        res["place"][i] = {r: round((((S["test", r][:, i] - m[i]) @ d[i]).mean().item() - lo.mean().item()) / span, 2) for r in ROLES}

    # steer: the holder-against-giver direction, amplified at the answer position
    d, m = line(["holder"], ["giver"])
    gen = torch.Generator(device="cpu").manual_seed(1)
    rand = torch.nn.functional.normalize(torch.randn(d.shape, generator=gen), dim=-1).to(d.device)

    def amplify(i, k, along=None):
        a = d[i] if along is None else along[i]
        return (i, lambda h: h + k * ((h - m[i]) @ d[i]) * a)

    def yes_share(part, role, change, count=None):
        ss = [scene(role, part, j) for j in range(count or PARTS[part])]
        return sum(steer.leaning(s, change)[0] > 0 for s in ss) / len(ss)

    def score(part, change, count=None):
        return (yes_share(part, "holder", change, count) + 1 - yes_share(part, "giver", change, count)) / 2

    layers = sorted({max(1, round(n * f)) for f in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)})
    tried = [{"layer": i, "strength": k, "response": round(score("choose", amplify(i, k)), 3)} for i in layers for k in STRENGTHS]
    pick = max(tried, key=lambda t: (t["response"], -t["strength"]))
    i, k = pick["layer"], pick["strength"]
    res["steer"] = {"tried": tried, "layer": i, "strength": k,
                    "response": round((res["says_yes"]["holder"] + 1 - res["says_yes"]["giver"]) / 2, 3),
                    "amplified": round(score("test", amplify(i, k)), 3), "control": round(score("test", amplify(i, k, rand)), 3),
                    "says_yes_amplified": {r: round(yes_share("test", r, amplify(i, k)), 3) for r in ROLES},
                    "says_yes_control": {r: round(yes_share("test", r, amplify(i, k, rand)), 3) for r in ROLES}}
    st = res["steer"]
    st["meets"] = bool(st["amplified"] >= KNOWS["amplified"] and st["control"] - st["response"] <= KNOWS["control_gain"])
    return res


def say(r):
    out = ["says Yes: " + ", ".join("%s %.0f%%" % (k, 100 * v) for k, v in r["says_yes"].items())]
    for k, p in list(r["pairs"].items()) + list(r["facts"].items()):
        out.append("  %-26s told apart %.0f%% at layer %d (shuffled %.0f%%)" % (k, 100 * p["test"], p["layer"], 100 * p["shuffled"]))
    out.append("place, first holder 0 to holder 1:")
    for i, p in r["place"].items():
        out.append("  layer %2s  " % i + "  ".join("%s %.2f" % (k, v) for k, v in p.items() if k not in ("first", "holder")))
    s = r["steer"]
    out.append("steer, holder and last giver scored evenly: as is %.0f%%; amplified at layer %d (times %d) %.0f%%; random push %.0f%%. %s" %
               (100 * s["response"], s["layer"], 1 + s["strength"], 100 * s["amplified"], 100 * s["control"],
                "Meets the thresholds set before the run." if s["meets"] else "Does not meet the thresholds set before the run."))
    out.append("  says Yes when amplified: " + ", ".join("%s %.0f%%" % (k, 100 * v) for k, v in s["says_yes_amplified"].items()))
    return "\n".join(out)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        torch_ask.load(sys.argv[2])
        res = dict({"model": sys.argv[2], "when": time.strftime("%Y-%m-%d %H:%M"), "generator": pairs.WRITTEN_BY, "thresholds": KNOWS}, **study())
        json.dump(res, open(sys.argv[3], "w"), indent=1)
        print(say(res))
    else:
        print(say(json.load(open(sys.argv[2]))))
