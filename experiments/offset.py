"""Signal and offset by layer. For plain first scenes of each world, the leaning each layer's state would give if the
model stopped there (logit lens, at the answer position), split into two numbers:

  gap     the mean leaning of Yes scenes minus that of No scenes: the signal
  offset  the midpoint between the two means: what a constant answer is made of

A world answered right has a gap larger than twice the size of its offset at the end. Where a world gets a constant
answer, this shows from which layer the offset outgrows the gap. Exploratory: it places the layers, nothing more.

    flock <gpu lock> experiments/.venv/bin/python experiments/offset.py hf:gemma-3-4b-it experiments/offset-gemma-3-4b-it.json
"""
import json, os, sys, time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs            # noqa: E402
import torch_ask                  # noqa: E402
import explain                    # noqa: E402

SCENES, SEED = 200, 10 * 10 ** 9


@torch.no_grad()
def world(w):
    rows = {"Yes": [], "No": []}
    for i in range(SCENES):
        sc = pairs.make(w, "irrelevant-fact", SEED + i)["scenes"][0]
        o = explain.forward(explain.encode(sc["prompt"]))
        rows[sc["answer"]].append(explain.lens(torch.stack([h[0, -1] for h in o.hidden_states])))
    yes, no = explain.mean(rows["Yes"]), explain.mean(rows["No"])
    gap = [round(a - b, 2) for a, b in zip(yes, no)]
    off = [round((a + b) / 2, 2) for a, b in zip(yes, no)]
    return {"world": w, "scenes": {k: len(v) for k, v in rows.items()}, "gap_by_layer": gap, "offset_by_layer": off}


if __name__ == "__main__":
    torch_ask.load(sys.argv[1])
    res = {"model": sys.argv[1], "conditions": torch_ask.conditions(sys.argv[1]), "when": time.strftime("%Y-%m-%d %H:%M"),
           "generator": pairs.WRITTEN_BY, "worlds": []}
    for w in pairs.WORLDS:
        r = world(w)
        res["worlds"].append(r)
        print(w, "\n  gap   ", r["gap_by_layer"], "\n  offset", r["offset_by_layer"], flush=True)
        json.dump(res, open(sys.argv[2], "w"), indent=1)
