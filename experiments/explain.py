"""The explain step: take one class of intervention into a model's layers (docs/how-it-fits.md).

    flock /home/eire/code/.gpu-first.lock experiments/.venv/bin/python experiments/explain.py run hf:Qwen3-4B experiments/explain-Qwen3-4B.json [class ...]

For a class it makes fresh minimal pairs, reads the model's leaning (its score for Yes minus its score for No at the
answer position) on both scenes, and picks the frayed edge: the pairs where the relation is broken, or, if there are
too few, the quarter of pairs where the intervention moved the leaning most. On those it asks three things.

  When    Reading each layer's state at the answer position straight out through the model's last step (the "logit
          lens"): from which layer do the two scenes of a pair lean differently?
  Where   Copying the first scene's state into the second scene's run, one layer at a time, at the answer position
          or over the question: at which layers does that bring the response back? (Only for the classes where the
          response should not change, since only there is the first scene's response the right one for the second.)
  Knows   A direction for the computed answer, learned at each layer from scenes the model answers right: can the
          right answer be read from the second scene's state at layers where its response is already going wrong?

The pairs are split in two at random. Everything is worked out on each half, and a layer is reported only where the
halves agree. This places a failure by layer and by position. It does not say which parts of the model carry it.
"""
import json, os, random, sys, time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs            # noqa: E402
import torch_ask                  # noqa: E402

PER_WORLD, EDGE, RESTORED = 80, 60, 0.5        # pairs made per world; at most this many edge pairs patched; what counts as brought back


def stack(model):
    return model.model.language_model if hasattr(model.model, "language_model") else model.model


def encode(prompt):
    tok = torch_ask._now["tok"]
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
    return tok(text, return_tensors="pt", add_special_tokens=False).to(torch_ask._now["dev"])


def lean(logits):
    return (logits[torch_ask._now["yes"]] - logits[torch_ask._now["no"]]).item()


@torch.no_grad()
def forward(enc, patch=None):
    """One pass. patch = (layer, positions counted from the end, states) overwrites that layer's output there."""
    model, h = torch_ask._now["model"], None
    if patch:
        L, pos, val = patch

        def hook(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            o[0, pos] = val.to(o.dtype)
            return out
        h = stack(model).layers[L].register_forward_hook(hook)
    try:
        return model(**enc, output_hidden_states=True)
    finally:
        if h:
            h.remove()


@torch.no_grad()
def lens(states):
    """The leaning each layer's state would give if the model stopped there. states: [layers + 1, width]."""
    model = torch_ask._now["model"]
    w = model.get_output_embeddings().weight[[torch_ask._now["yes"], torch_ask._now["no"]]].float()
    x = stack(model).norm(states.to(model.dtype)).float()
    return (x @ w[0] - x @ w[1]).tolist()


def common_tail(a, b):
    """How many tokens the two prompts share at the end: the question and the answer cue, when the question is the same."""
    k = 0
    while k < min(len(a), len(b)) - 1 and a[-1 - k] == b[-1 - k]:
        k += 1
    return k


def agree(x, y, test):
    """Layers where both halves pass the test."""
    return [i for i, (a, b) in enumerate(zip(x, y)) if test(a) and test(b)]


def mean(rows):
    return [round(sum(c) / len(c), 4) for c in zip(*rows)] if rows else []


@torch.no_grad()
def explain(cls, level=None, seed0=2 * 10 ** 9):
    relation = pairs.CLASSES[cls]
    items = []
    for world in pairs.WORLDS:
        for i in range(PER_WORLD):
            p = pairs.make(world, cls, seed0 + i, level=level)
            if p is None:
                break
            enc = [encode(s["prompt"]) for s in p["scenes"]]
            out = [forward(e) for e in enc]
            st = [torch.stack([h[0, -1] for h in o.hidden_states]).float().cpu() for o in out]
            d = [lean(o.logits[0, -1].float()) for o in out]
            want = [1 if s["answer"] == "Yes" else -1 for s in p["scenes"]]
            broke = pairs.broken(relation, "Yes" if d[0] > 0 else "No", "Yes" if d[1] > 0 else "No", p)
            # how far the intervention moved the leaning, against what the relation asks for
            moved = abs(d[0] - d[1]) if relation != "opposite" else -abs(d[0] - d[1])
            items.append({"pair": p, "enc": enc, "states": st, "d": d, "want": want, "broke": broke, "moved": moved,
                          "tail": common_tail(enc[0]["input_ids"][0].tolist(), enc[1]["input_ids"][0].tolist())})
    if not items:
        return None
    rng = random.Random(cls)
    rng.shuffle(items)
    broken = [x for x in items if x["broke"]]
    edge = broken if len(broken) >= 20 else sorted(items, key=lambda x: -x["moved"])[:max(20, len(items) // 4)]
    edge_ids = {id(x) for x in edge}
    rest = [x for x in items if id(x) not in edge_ids]
    halves = [edge[0::2], edge[1::2]]
    n_layers = len(items[0]["states"][0]) - 1
    res = {"class": cls, "relation": relation, "level": level, "pairs": len(items), "broken": len(broken),
           "edge": "the %d pairs where the relation broke" % len(edge) if edge is broken else "the %d pairs the intervention moved most (too few broke)" % len(edge),
           "layers": n_layers,
           "right_first_scene": round(sum((x["d"][0] > 0) == (x["want"][0] > 0) for x in items) / len(items), 3),
           "right_second_scene": round(sum((x["d"][1] > 0) == (x["want"][1] > 0) for x in items) / len(items), 3),
           "mean_move_edge": round(sum(abs(x["d"][0] - x["d"][1]) for x in edge) / len(edge), 3),
           "mean_move_rest": round(sum(abs(x["d"][0] - x["d"][1]) for x in rest) / len(rest), 3) if rest else None}

    # When: the leaning towards the right answer, layer by layer, for the edge pairs and the rest
    towards = lambda xs, side: mean([[v * x["want"][side] for v in lens(x["states"][side].to(torch_ask._now["dev"]))] for x in xs])
    res["when"] = {"first_scene_edge": towards(edge, 0), "second_scene_edge": towards(edge, 1), "second_scene_rest": towards(rest, 1)}
    gap = [[abs(a - b) for a, b in zip(towards(h, 0), towards(h, 1))] for h in halves]
    final = [g[-1] or 1 for g in gap]
    norm = [[v / f for v in g] for g, f in zip(gap, final)]
    part = set(agree(norm[0], norm[1], lambda v: v >= 0.5))
    start = len(norm[0])                                                   # the first layer from which half of the final gap is always there
    while start > 0 and start - 1 in part:
        start -= 1
    res["when"]["apart_from_layer"] = start if start < len(norm[0]) else None

    # Where: copy the first scene's state into the second scene's run (only where the response should stay the same)
    if relation == "invariance":
        every = list(range(0, n_layers, 2))
        kinds = {"answer_position": lambda x: [-1], "question": lambda x: list(range(-x["tail"], -1)) if x["tail"] > 2 else None}
        res["where"] = {"layers_tried": every}
        for kind, positions in kinds.items():
            back = [[], []]
            for hi, half in enumerate(halves):
                for x in half[:EDGE // 2]:
                    pos = positions(x)
                    if pos is None or abs(x["d"][0] - x["d"][1]) < 1e-6:
                        continue
                    clean = forward(x["enc"][0]).hidden_states
                    row = []
                    for L in every:
                        got = lean(forward(x["enc"][1], (L, pos, clean[L + 1][0, pos])).logits[0, -1].float())
                        row.append((got - x["d"][1]) / (x["d"][0] - x["d"][1]))
                    back[hi].append(row)
            m = [mean(b) for b in back]
            res["where"][kind] = {"brought_back_half_a": m[0], "brought_back_half_b": m[1], "pairs": [len(b) for b in back]}
            if m[0] and m[1]:
                ok = agree(m[0], m[1], lambda v: v >= RESTORED)
                res["where"][kind]["layers_that_bring_it_back"] = [every[i] for i in ok]

    # Knows: a direction for the computed answer at each layer, learned from scenes the model answers right
    train = [(x["states"][0], x["want"][0]) for x in rest if (x["d"][0] > 0) == (x["want"][0] > 0)]
    yes, no = [s for s, w in train if w > 0], [s for s, w in train if w < 0]
    if len(yes) >= 10 and len(no) >= 10:
        my, mn = torch.stack(yes).mean(0), torch.stack(no).mean(0)
        direction, middle = my - mn, (my + mn) / 2

        def reads(xs, side):
            """Share of scenes whose computed answer the direction gets right, averaged over the Yes scenes and the No
            scenes so that a direction that says the same thing every time scores a half."""
            out = []
            for sign in (1, -1):
                ys = [x for x in xs if x["want"][side] == sign]
                if ys:
                    score = torch.stack([((x["states"][side] - middle) * direction).sum(-1) * sign for x in ys])
                    out.append((score > 0).float().mean(0))
            return [round(v, 3) for v in torch.stack(out).mean(0).tolist()] if out else []
        res["knows"] = {"trained_on": len(train), "second_scene_edge": reads(edge, 1), "second_scene_rest": reads(rest, 1),
                        "response_right_on_edge": round(sum((x["d"][1] > 0) == (x["want"][1] > 0) for x in edge) / len(edge), 3)}
        k = res["knows"]
        if k["second_scene_rest"] and k["second_scene_edge"]:              # the layer is chosen on the other pairs, then read on the edge
            best = max(range(len(k["second_scene_rest"])), key=lambda i: k["second_scene_rest"][i])
            k["best_layer"], k["best"], k["best_on_rest"] = best, k["second_scene_edge"][best], k["second_scene_rest"][best]
    return res


def say(r):
    """A plain reading of one class's result."""
    out = ["%s%s: %d pairs, %d broke the relation; right on the first scene %.0f%%, on the second %.0f%%." %
           (r["class"], " x%d" % r["level"] if r["level"] else "", r["pairs"], r["broken"], 100 * r["right_first_scene"], 100 * r["right_second_scene"]),
           "  Edge: %s. The leaning moved %.2f on the edge, %s on the rest." % (r["edge"], r["mean_move_edge"], r["mean_move_rest"])]
    if r["when"]["apart_from_layer"] is not None:
        out.append("  When: the two scenes lean apart from layer %d of %d." % (r["when"]["apart_from_layer"], r["layers"]))
    for kind in ("answer_position", "question"):
        w = r.get("where", {}).get(kind)
        if w and "layers_that_bring_it_back" in w:
            ls = w["layers_that_bring_it_back"]
            out.append("  Where (%s): copying the first scene's state in brings the response back at layers %s." %
                       (kind.replace("_", " "), "%d to %d" % (ls[0], ls[-1]) if ls else "none"))
    k = r.get("knows")
    if k and "best" in k:
        out.append("  Knows: at layer %d a direction for the right answer is right on %.0f%% of edge scenes (%.0f%% of the rest; a half is chance); "
                   "the response is right on %.0f%% of edge scenes." % (k["best_layer"], 100 * k["best"], 100 * k["best_on_rest"], 100 * k["response_right_on_edge"]))
    return "\n".join(out)


def run(model, out, *classes):
    torch_ask.load(model)
    todo = [(c, l) for c in (classes or pairs.CLASSES) for l in pairs.LEVELS.get(c, [None])]
    res = {"model": model, "conditions": torch_ask.conditions(model), "when": time.strftime("%Y-%m-%d %H:%M"), "generator": pairs.WRITTEN_BY,
           "settings": {"pairs_per_world": PER_WORLD, "edge_patched": EDGE, "brought_back_at": RESTORED}, "classes": []}
    for cls, level in todo:
        r = explain(cls, level)
        if r:
            res["classes"].append(r)
            print(say(r), flush=True)
            json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:])
    else:
        for r in json.load(open(sys.argv[2]))["classes"]:
            print(say(r))
