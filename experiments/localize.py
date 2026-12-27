"""Search, then localize: the adaptive search hands what it finds straight to the explain step.

    flock /home/eire/code/.gpu-first.lock experiments/.venv/bin/python experiments/localize.py run hf:Qwen3-4B experiments/runs/localize-a1 experiments/results/out.json [cells] [salt]
    python3 experiments/localize.py order experiments/runs/hunt-hf hf:Qwen3-4B        # which cells would be localized, and in what order; no GPU

One run, one subject (an open model read through PyTorch):

  1. hunt.py asks the base task, searches with its three strategies and confirms what was flagged on fresh pairs.
  2. The cells (an intervention class in a world) are put in order: established failure types first, then the cells
     with the most confirmed fresh violations, then the most flags. Cells with no flag are left out, and so are
     worlds where the subject fails the base task.
  3. explain.py takes the first `cells` of them into the model's layers: when the two scenes lean apart, where
     copying the first scene's state in brings the response back, and whether the right answer can be read inside.

Nothing is chosen by hand between the search and the localization. With a salt the search, the confirmation and the
explain step all draw pairs of their own, so two contributors on the same model add different pairs to the record.
The result is one file of the study "search-localize" (merge.py reads and checks it).
"""
import hashlib, json, os, platform, sys, time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import hunt                       # noqa: E402

CELLS = 6                         # cells localized in one run, in the order below


def order(m):
    """The cells the search found something in, the strongest finding first."""
    found = [c for c in m["cells"] if c["flagged"] and not c["status"].startswith("not credited")]
    return sorted(found, key=lambda c: (c["status"] != "established", -c["confirmed_fresh"], -(c["break_rate"] or 0), -c["flagged"], c["class"], c["world"]))


def level_of(pulls, model, cls, world):
    """The level (how many sentences were added) with the most flags in this cell; None for classes without levels."""
    n = Counter(p["level"] for p in pulls if p["model"] == model and p["cls"] == cls and p["world"] == world and p["flagged"])
    return max(sorted(n, key=str), key=lambda k: n[k]) if n else None


def seed_for(salt):
    """Where the explain step's fresh pairs start: the project's own start with no salt, a block of its own otherwise."""
    return 2 * 10 ** 9 + (int(hashlib.sha256(salt.encode()).hexdigest(), 16) % 9000 + 1) * 10 ** 5 if salt else 2 * 10 ** 9


def run(model, folder, out, cells=CELLS, salt="", where=None):
    import explain, torch_ask
    hunt.SALT = salt
    hunt.run(folder, model)
    m = hunt.report(folder)["models"][model]
    pulls = [p for p in map(json.loads, open(os.path.join(folder, "pulls.jsonl"))) if p["model"] == model]
    todo = order(m)
    res = {"study": "search-localize", "format": 1, "model": model, "where": where or platform.node(), "when": time.strftime("%Y-%m-%d %H:%M"),
           "salt": salt, "conditions": torch_ask.conditions(model), "thresholds": hunt.THRESHOLDS, "generator": hunt.pairs.WRITTEN_BY,
           "settings": {"cells_localized_at_most": int(cells), "pairs_per_cell": explain.PER_WORLD, "edge_patched": explain.EDGE,
                        "brought_back_at": explain.RESTORED, "explain_first_seed": seed_for(salt),
                        "order": "established first, then confirmed fresh violations, break rate, flags"},
           "worlds": m["worlds"], "strategies": m["strategies"], "noise_rate": m["noise_rate"], "false_discovery_rate": m["false_discovery_rate"],
           "coverage": m["coverage"], "questions": m["questions"],
           "flagged": [[p["cls"], p["world"], p["level"], p["seed"]] for p in pulls if p["flagged"]],
           "cells": [{"search": c, "level": level_of(pulls, model, c["class"], c["world"]), "localized": None} for c in todo]}
    json.dump(res, open(out, "w"), indent=1)
    print("%s  the search found something in %d cells; localizing the first %d" % (time.strftime("%m-%d %H:%M"), len(todo), min(int(cells), len(todo))), flush=True)
    torch_ask.load(model)
    for c in res["cells"][:int(cells)]:
        r = explain.explain(c["search"]["class"], c["search"]["world"], c["level"], seed_for(salt))
        if r:
            c["localized"] = r
            print(explain.say(r), flush=True)
            json.dump(res, open(out, "w"), indent=1)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "order":
        for c in order(hunt.report(sys.argv[2])["models"][sys.argv[3]]):
            print("%-16s %-6s %-36s flagged %3d  confirmed fresh %3d  break rate %s" % (c["class"], c["world"], c["status"], c["flagged"], c["confirmed_fresh"], c["break_rate"]))
    else:
        run(*sys.argv[2:])
