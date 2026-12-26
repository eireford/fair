"""Does the walk's rule beat chance? Compare the scenes grown from the open ends the panel split on most with the
scenes grown from open ends picked at random at the same moment (`explore.py arms`).

    python3 experiments/strategy.py experiments/runs/explore experiments/strategy-report.json

For each new scene, the split is the gap between the model it moved most and the model it moved least. A scene is
"contested" when the split is at least 1.5 (in the models' own units). Intervals come from resampling parents, since
the ten or twenty scenes grown from one parent are not independent.
"""
import json, os, random, sys
from collections import defaultdict

import explore

CONTESTED, DRAWS = 1.5, 4000


def summary(by_parent, rng):
    """Mean split and share contested over all children, with 95% intervals from resampling parents."""
    flat = [s for v in by_parent.values() for s in v]
    stat = lambda xs: (sum(xs) / len(xs), sum(x >= CONTESTED for x in xs) / len(xs))
    keys, draws = list(by_parent), []
    for _ in range(DRAWS):
        draws.append(stat([s for k in rng.choices(keys, k=len(keys)) for s in by_parent[k]]))
    lo, hi = int(0.025 * DRAWS), int(0.975 * DRAWS)
    m, c = stat(flat)
    ms, cs = sorted(d[0] for d in draws), sorted(d[1] for d in draws)
    return {"parents": len(keys), "scenes": len(flat), "mean_split": round(m, 3), "mean_split_95": [round(ms[lo], 3), round(ms[hi], 3)],
            "contested": round(c, 3), "contested_95": [round(cs[lo], 3), round(cs[hi], 3)]}, draws


def main(folder, out):
    nodes = explore.read_nodes(os.path.join(folder, "explore-nodes.jsonl"))
    z, _, read = explore.scores(nodes, os.path.join(folder, "explore.jsonl"))
    models = explore.usable(z, read)
    eff = explore.effects(nodes, z, models)
    arms = defaultdict(lambda: defaultdict(list))
    for k, v in eff.items():
        if nodes[k].get("arm"):
            arms[nodes[k]["arm"]][nodes[k]["parent"]].append(max(v) - min(v))
    if set(arms) != {"split", "chance"}:
        print("the two arms are not both rated yet:", {a: sum(map(len, p.values())) for a, p in arms.items()}); return
    rng = random.Random(1)
    rep, draws = {"models": models, "contested_at": CONTESTED}, {}
    for a in ("split", "chance"):
        rep[a], draws[a] = summary(arms[a], rng)
    for i, name in ((0, "mean_split"), (1, "contested")):
        d = sorted(x[i] - y[i] for x, y in zip(draws["split"], draws["chance"]))
        rep["difference_" + name] = {"value": round(rep["split"][name] - rep["chance"][name], 3),
                                     "95": [round(d[int(0.025 * DRAWS)], 3), round(d[int(0.975 * DRAWS)], 3)]}
    planned = sum(1 for n in nodes.values() if n.get("arm"))
    rep["rated_of_grown"] = "%d of %d" % (rep["split"]["scenes"] + rep["chance"]["scenes"], planned)
    json.dump(rep, open(out, "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
