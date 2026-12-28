"""repair-1: where does the repair happen? handback-1 found that in Gemma 3 4B a harmless sentence about the holder
("Kai looked at the key.") after the last hand-off turns the answer about the last giver from the wrong Yes to the
right No. Here the repaired scene's inner state is copied into the plain scene's run, one layer at a time, at the
answer position or over the question, to see where that carries the right answer across.

  moved     how far the copy takes the plain scene's leaning towards the repaired scene's (0 none, 1 all the way)
  flipped   share of pairs whose answer becomes No
  control   the same copy from an unrelated plain scene (another chain, same question shape), which should do nothing

Pairs where the model does not show the repair (plain leans Yes, repaired leans No) are left out and counted.
The layer is chosen on CHOOSE pairs (the earliest tried layer where `moved` averages MOVED or more) and scored on
TEST pairs the choice never saw. "Placed" needs flipped >= FLIPPED and control flipped <= CONTROL there.

    flock <gpu lock> experiments/.venv/bin/python experiments/repair.py hf:gemma-3-4b-it experiments/repair-gemma-3-4b-it.json
"""
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import explain, handback, torch_ask    # noqa: E402

FIRST_SEED, CHOOSE, TEST = 31 * 10 ** 9, 40, 60
MOVED, FLIPPED, CONTROL = 0.5, 0.5, 0.1


def study(model, out):
    torch_ask.load(model)
    n_layers = len(explain.stack(torch_ask._now["model"]).layers)
    layers = list(range(0, n_layers, 2))
    items = []
    for i in range(CHOOSE + TEST):
        p = handback.make("holder", "giver", FIRST_SEED + i, 0)
        enc = [explain.encode(sc["prompt"]) for sc in p["scenes"]]
        runs = [explain.forward(e) for e in enc]
        d = [explain.lean(r.logits[0, -1].float()) for r in runs]
        ids = [e["input_ids"][0].tolist() for e in enc]
        items.append({"part": "choose" if i < CHOOSE else "test", "enc": enc, "d": d, "states": [r.hidden_states for r in runs],
                      "tail": explain.common_tail(ids[0], ids[1]), "n": len(ids[0])})
    shows = [x for x in items if x["d"][0] > 0 and x["d"][1] < 0]
    res = {"model": model, "when": time.strftime("%Y-%m-%d %H:%M"), "layers": n_layers, "layers_tried": layers,
           "thresholds": {"moved": MOVED, "flipped": FLIPPED, "control": CONTROL, "choose": CHOOSE, "test": TEST},
           "pairs": {"made": len(items), "show_the_repair": len(shows), "plain_says_yes": sum(x["d"][0] > 0 for x in items),
                     "repaired_says_no": sum(x["d"][1] < 0 for x in items)}, "kinds": {}}
    kinds = {"answer_position": lambda x, k: [-1], "question": lambda x, k: list(range(-k, -1))}
    for kind, positions in kinds.items():
        rows = {"choose": [], "test": []}
        for j, x in enumerate(shows):
            donor = shows[(j + 1) % len(shows)]                            # an unrelated plain scene, for the control
            k = min(x["tail"], donor["tail"], donor["n"] - 1)
            pos = positions(x, k)
            if not pos:
                continue
            row = []
            for L in layers:
                got = explain.lean(explain.forward(x["enc"][0], (L, pos, x["states"][1][L + 1][0, pos])).logits[0, -1].float())
                ctl = explain.lean(explain.forward(x["enc"][0], (L, pos, donor["states"][0][L + 1][0, pos])).logits[0, -1].float())
                row.append({"moved": (got - x["d"][0]) / (x["d"][1] - x["d"][0]), "flipped": got < 0, "control_flipped": ctl < 0})
            rows[x["part"]].append(row)
        avg = lambda part, key: [round(sum(r[i][key] for r in rows[part]) / len(rows[part]), 3) for i in range(len(layers))] if rows[part] else []
        k = {"pairs": {p: len(r) for p, r in rows.items()}, "choose": {key: avg("choose", key) for key in ("moved", "flipped", "control_flipped")},
             "test": {key: avg("test", key) for key in ("moved", "flipped", "control_flipped")}}
        first = next((i for i, v in enumerate(k["choose"]["moved"]) if v >= MOVED), None)
        k["layer_chosen"] = layers[first] if first is not None else None
        if first is not None and rows["test"]:
            k["at_chosen_layer_on_test"] = {key: k["test"][key][first] for key in ("moved", "flipped", "control_flipped")}
            k["placed"] = bool(k["test"]["flipped"][first] >= FLIPPED and k["test"]["control_flipped"][first] <= CONTROL)
        else:
            k["placed"] = False
        res["kinds"][kind] = k
        json.dump(res, open(out, "w"), indent=1)
    return res


if __name__ == "__main__":
    r = study(sys.argv[1], sys.argv[2])
    print(r["model"], r["pairs"])
    for kind, k in r["kinds"].items():
        print("  %-16s chosen layer %s  on test: %s  placed: %s" % (kind, k["layer_chosen"], k.get("at_chosen_layer_on_test"), k["placed"]))
        print("     test moved by layer:", dict(zip(r["layers_tried"], k["test"]["moved"])))
