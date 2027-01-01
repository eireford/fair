"""Reads the report of benchmark 0.2 against the predictions in the ledger. Written before any score of the full run was seen.

The two ways of asking are compared on model-and-world cases that pass the base task in both, arm by arm. An arm with more than
5% unreadable replies in either way is left out of the comparison and listed.

    python3 experiments/benchmark2_read.py experiments/benchmark-0.2-report.json
"""
import json, sys

UNREADABLE, FLOOR = 0.05, 10


def arms(way):
    return {(a["class"], a["world"], a["level"]): a for a in way["arms"]}


def strong(a):
    return bool(a["above_control"] and a["violations"] >= FLOOR)


def read(rep):
    out = {"models": {}, "left_out": []}
    for m, ways in rep["models"].items():
        names = list(ways)                      # yes or no first, then by name
        A = [arms(ways[w]) for w in names]
        both = [w for w in ways[names[0]]["worlds"] if all(ways[n]["worlds"][w]["counts"] for n in names)]
        pairs, only = [], [[], []]
        for k in A[0]:
            if k[1] not in both or k not in A[1]:
                continue
            a, b = A[0][k], A[1][k]
            if max(a["unreadable_share"] or 0, b["unreadable_share"] or 0) > UNREADABLE:
                out["left_out"].append([m, *k, a["unreadable_share"], b["unreadable_share"]])
                continue
            pairs.append((k, a, b))
            if strong(a) != strong(b):
                only[0 if strong(a) else 1].append([*k, a["violations"], b["violations"]])
        out["models"][m] = {
            "complete": [ways[n]["complete"] for n in names],
            "base": {n: {w: v["base_task"] for w, v in ways[n]["worlds"].items()} for n in names},
            "passes": [sum(v["counts"] for v in ways[n]["worlds"].values()) for n in names],
            "both": both, "compared": len(pairs),
            "mean_share": [round(sum(p[i]["score"] for p in pairs) / len(pairs), 4) if pairs else None for i in (1, 2)],
            "only": only,
            "both_strong": [[*k, a["violations"], b["violations"]] for k, a, b in pairs if strong(a) and strong(b)],
            "top": [[[*k, a["violations"], a["control_score"], a["above_control"]] for k, a in sorted(A[i].items(), key=lambda x: -x[1]["violations"])
                     if a["counted"] and a["violations"] >= FLOOR][:8] for i in (0, 1)]}
    return out


if __name__ == "__main__":
    rep = json.load(open(sys.argv[1]))
    r = read(rep)
    M = r["models"]
    for m, x in M.items():
        print("\n" + m, x["complete"], "passes", x["passes"], "both", x["both"])
        for k in ("base", "compared", "mean_share", "only", "both_strong", "top"):
            print("  ", k, x[k])
    print("\nleft out for unreadable replies:", r["left_out"])
    print("(1) cases that pass, of %d:" % (3 * len(M)), [sum(x["passes"][i] for x in M.values()) for i in (0, 1)])
    print("(2) lower by name:", [m for m, x in M.items() if x["mean_share"][0] is not None and x["mean_share"][1] < x["mean_share"][0]])
    print("(3) an arm strong in one way only:", [m for m, x in M.items() if x["only"][0] or x["only"][1]])
    for m in M:
        if m.startswith("qwen3.5"):
            print("(4)", [(w, a["level"], a["violations"], a["counted"], a["control_score"]) for w, y in rep["models"][m].items() for a in y["arms"] if a["class"] == "framing" and a["world"] == "holds"])
        if m.startswith("gemma4"):
            print("(5)", M[m]["top"])
