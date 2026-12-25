"""Put result files from different places side by side: the PC and Colab write the same small JSON files.

    python3 experiments/merge.py experiments/results [another folder ...]

Copy the files from the Drive folder `fair-results` into `experiments/results/` (they are small and are committed),
or point this at a synced Drive folder. Runs of the same study on the same model are compared across places.
"""
import glob, json, os, sys
from collections import defaultdict


def first_at(xs, level):
    """The first layer from which the value stays at or above the level; None if it never does."""
    for i in range(len(xs)):
        if all(x >= level for x in xs[i:]):
            return i
    return None


def row(r):
    b, p = r["behaviour"], r["probe"]
    pf = r.get("patchFact", {})
    last = pf["moved"][3] if pf else []
    return {"model": r["model"].split("/")[-1], "where": r["where"], "when": r["when"], "ending": r["ending"], "kept": "%d of %d" % (b["kept"], b["pairs"]),
            "fact right": "%.0f%% / %.0f%%" % (b["factRightAccident"], b["factRightPurpose"]),
            "rating": "%.2f / %.2f" % (b["ratingAccident"], b["ratingPurpose"]),
            "probe 100% from layer": first_at(p["fact"]["last"], 99.9),
            "answer position carries the fact from layer": first_at(last[:-1], 0.5) if last else None}


def main(folders):
    runs = [json.load(open(f)) for d in folders for f in sorted(glob.glob(os.path.join(d, "*.json")))]
    adds = [r for r in runs if r.get("study") == "explore-add"]
    if adds:
        seen, fresh = set(), 0
        for r in sorted(adds, key=lambda r: r["when"]):
            new = [a for a in r["additions"] if (a["scene"], a["added"]) not in seen]
            seen |= {(a["scene"], a["added"]) for a in r["additions"]}
            fresh += len(new)
            print("explore-add  %-10s %-8s %s  %d additions, %d not seen in an earlier file" % (r["model"].split("/")[-1], r["where"], r["when"], len(r["additions"]), len(new)))
        print("explore-add total: %d different additions from %d files\n" % (fresh, len(adds)))
    runs = [r for r in runs if r.get("study") == "inside-intent"]
    if not runs:
        print("no inside-study result files found"); return
    rows = [row(r) for r in runs]
    cols = list(rows[0])
    width = {c: max(len(c), *(len(str(x[c])) for x in rows)) for c in cols}
    print("  ".join(c.ljust(width[c]) for c in cols))
    for x in sorted(rows, key=lambda x: (x["model"], x["ending"], x["when"])):
        print("  ".join(str(x[c]).ljust(width[c]) for c in cols))
    by = defaultdict(list)
    for x in rows:
        by[(x["model"], x["ending"])].append(x)
    for (m, e), xs in by.items():
        places = {x["where"] for x in xs}
        if len(places) > 1:
            same = len({(x["probe 100% from layer"], x["answer position carries the fact from layer"]) for x in xs}) == 1
            print("\n%s, ending %r, run in %s: %s" % (m, e, " and ".join(sorted(places)), "the layers agree" if same else "THE LAYERS DIFFER"))


if __name__ == "__main__":
    main(sys.argv[1:] or [os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")])
