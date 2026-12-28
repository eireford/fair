"""repair-2: finish placing the repair repair-1 found in Gemma 3 4B (a sentence about the holder turns the answer
about the last giver from the wrong Yes to the right No). repair-1's control over the question was not valid: it
copied in another scene's question. Here the control keeps the question and the chain fixed: the same chain with a
sentence about no person ("The kettle was cold.") in the same place, so only what the added sentence says differs.

  repaired into plain   the repaired scene's state copied into the plain scene, by layer: over the whole question,
                        and over one part of it at a time (name, have, thing, now, mark, instruction)
  control into plain    the same copy from the kettle scene
  plain into repaired   the reverse, over the whole question: does taking the state away undo the repair?

Only pairs where plain leans Yes, repaired leans No and the kettle scene still leans Yes are used. Layers are chosen
on CHOOSE pairs and scored on TEST pairs: `placed` at the earliest layer where the whole-question copy moves the
leaning half way; parts and the reverse at the layer where the whole-question copy moves it most.

    flock <gpu lock> experiments/.venv/bin/python experiments/repair2.py hf:gemma-3-4b-it experiments/repair2-gemma-3-4b-it.json
"""
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import explain, handback, torch_ask    # noqa: E402

FIRST_SEED, CHOOSE, TEST = 32 * 10 ** 9, 40, 60
MOVED, FLIPPED, CONTROL = 0.5, 0.5, 0.1
LAYERS = list(range(6, 25, 2))
PARTS = ["name", "have", "thing", "now", "mark", "instruction"]


def spans(words):
    """Positions counted from the end for each part of "Does NAME have the THING now?" and what follows, from the token texts."""
    w = [x.strip() for x in words]
    n = len(w)
    does = max(i for i, x in enumerate(w) if x == "Does")
    have = next(i for i in range(does, n) if w[i] == "have")
    now = next(i for i in range(have, n) if w[i] == "now")
    mark = next(i for i in range(now, n) if w[i].startswith("?"))
    at = {"name": range(does + 1, have), "have": [have], "thing": range(have + 1, now), "now": [now], "mark": [mark], "instruction": range(mark + 1, n - 1)}
    return {k: [i - n for i in v] for k, v in dict(at, question=range(does, n - 1)).items()}


def study(model, out):
    torch_ask.load(model)
    tok = torch_ask._now["tok"]
    items = []
    for i in range(CHOOSE + TEST):
        rep, ctl = (handback.make(c, "giver", FIRST_SEED + i, 0) for c in ("holder", "control"))
        prompts = [rep["scenes"][0]["prompt"], rep["scenes"][1]["prompt"], ctl["scenes"][1]["prompt"]]      # plain, repaired, kettle
        assert prompts[0] == ctl["scenes"][0]["prompt"]
        enc = [explain.encode(p) for p in prompts]
        runs = [explain.forward(e) for e in enc]
        sp = [spans([tok.decode([t]) for t in e["input_ids"][0].tolist()]) for e in enc]
        assert sp[0] == sp[1] == sp[2]
        items.append({"part": "choose" if i < CHOOSE else "test", "enc": enc, "d": [explain.lean(r.logits[0, -1].float()) for r in runs],
                      "states": [r.hidden_states for r in runs], "spans": sp[0]})
    use = [x for x in items if x["d"][0] > 0 > x["d"][1] and x["d"][2] > 0]
    res = {"model": model, "when": time.strftime("%Y-%m-%d %H:%M"), "layers_tried": LAYERS,
           "thresholds": {"moved": MOVED, "flipped": FLIPPED, "control": CONTROL, "choose": CHOOSE, "test": TEST},
           "pairs": {"made": len(items), "plain_yes": sum(x["d"][0] > 0 for x in items), "repaired_no": sum(x["d"][1] < 0 for x in items),
                     "kettle_no": sum(x["d"][2] < 0 for x in items), "used_to_choose": sum(x["part"] == "choose" for x in use), "used_to_test": sum(x["part"] == "test" for x in use)}}

    def copy(x, into, frm, L, pos):
        return explain.lean(explain.forward(x["enc"][into], (L, pos, x["states"][frm][L + 1][0, pos])).logits[0, -1].float())

    def table(into, frm, span, goal):
        t = {"choose": [], "test": []}
        for x in use:
            d0, d1 = x["d"][into], x["d"][goal]
            t[x["part"]].append([(copy(x, into, frm, L, x["spans"][span]), d0, d1) for L in LAYERS])
        return {part: {"moved": [round(sum((r[i][0] - r[i][1]) / (r[i][2] - r[i][1]) for r in rows) / len(rows), 3) for i in range(len(LAYERS))],
                       "flipped": [round(sum((r[i][0] > 0) != (r[i][1] > 0) for r in rows) / len(rows), 3) for i in range(len(LAYERS))]} for part, rows in t.items() if rows}

    res["repaired_into_plain"] = {k: table(0, 1, k, 1) for k in ["question"] + PARTS}
    res["control_into_plain"] = {k: table(0, 2, k, 1) for k in ["question"] + PARTS}
    res["plain_into_repaired"] = {"question": table(1, 0, "question", 0)}
    whole = res["repaired_into_plain"]["question"]
    first = next((i for i, v in enumerate(whole["choose"]["moved"]) if v >= MOVED), None)
    best = max(range(len(LAYERS)), key=lambda i: whole["choose"]["moved"][i])
    ctl = res["control_into_plain"]
    res["question"] = {"layer_chosen": LAYERS[first] if first is not None else None, "placed": False}
    if first is not None:
        f, c = whole["test"]["flipped"][first], ctl["question"]["test"]["flipped"][first]
        res["question"].update(flipped=f, control_flipped=c, placed=bool(f >= FLIPPED and c <= CONTROL))
    res["best_layer"] = LAYERS[best]
    res["parts_at_best_layer"] = {k: {"moved": res["repaired_into_plain"][k]["test"]["moved"][best], "flipped": res["repaired_into_plain"][k]["test"]["flipped"][best],
                                      "control_flipped": ctl[k]["test"]["flipped"][best],
                                      "carries_it": bool(res["repaired_into_plain"][k]["test"]["flipped"][best] >= FLIPPED and ctl[k]["test"]["flipped"][best] <= CONTROL)} for k in ["question"] + PARTS}
    res["undone_at_best_layer"] = {k: res["plain_into_repaired"]["question"]["test"][k][best] for k in ("moved", "flipped")}
    json.dump(res, open(out, "w"), indent=1)
    return res


if __name__ == "__main__":
    r = study(sys.argv[1], sys.argv[2])
    for k in ("pairs", "question", "best_layer", "undone_at_best_layer"):
        print(k, r[k])
    for k, v in r["parts_at_best_layer"].items():
        print("  %-12s %s" % (k, v))
    for k in ["question"] + PARTS:
        print("  %-12s flipped by layer %s | control %s" % (k, dict(zip(LAYERS, r["repaired_into_plain"][k]["test"]["flipped"])), r["control_into_plain"][k]["test"]["flipped"]))
