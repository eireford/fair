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

PER_WORLD, EDGE, RESTORED = 120, 30, 0.5        # pairs made per world; at most this many edge pairs patched; what counts as brought back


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
    out = (x @ w[0] - x @ w[1]).tolist()
    if last_is_normed():                                  # some models hand back their last state with the final norm already applied
        out[-1] = (states[-1].float() @ w[0] - states[-1].float() @ w[1]).item()
    return out


_normed = {}


@torch.no_grad()
def last_is_normed():
    """Whether the model's last hidden state already has the final norm in it (Gemma 3 does, Qwen3 does not): the one
    that gives the model's own leaning when read straight through the output words."""
    model = torch_ask._now["model"]
    if id(model) not in _normed:
        o = model(**encode("Is water wet? Answer with one word: Yes or No."), output_hidden_states=True)
        w = model.get_output_embeddings().weight[[torch_ask._now["yes"], torch_ask._now["no"]]].float()
        h = o.hidden_states[-1][0, -1]
        true = lean(o.logits[0, -1].float())
        raw = (h.float() @ w[0] - h.float() @ w[1]).item()
        n = stack(model).norm(h).float()
        _normed[id(model)] = abs(raw - true) < abs((n @ w[0] - n @ w[1]).item() - true)
    return _normed[id(model)]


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
def explain(cls, world, level=None, seed0=2 * 10 ** 9):
    """One cell: an intervention class in a world."""
    relation = pairs.CLASSES[cls]
    items = []
    for world in [world]:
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
    rng = random.Random("%s/%s" % (cls, world))
    rng.shuffle(items)
    broken = [x for x in items if x["broke"]]
    edge = broken if len(broken) >= 20 else sorted(items, key=lambda x: -x["moved"])[:max(20, len(items) // 4)]
    edge_ids = {id(x) for x in edge}
    rest = [x for x in items if id(x) not in edge_ids]
    halves = [edge[0::2], edge[1::2]]
    n_layers = len(items[0]["states"][0]) - 1
    res = {"class": cls, "world": world, "relation": relation, "level": level, "pairs": len(items), "broken": len(broken),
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
    out = ["%s%s in %s: %d pairs, %d broke the relation; right on the first scene %.0f%%, on the second %.0f%%." %
           (r["class"], " x%d" % r["level"] if r["level"] else "", r.get("world", "all worlds"), r["pairs"], r["broken"], 100 * r["right_first_scene"], 100 * r["right_second_scene"]),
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


@torch.no_grad()
def base(world, n=400, seed0=6 * 10 ** 9):
    """The base task of a world, from inside. At each layer, a direction for the computed answer is learned on half
    of the plain first scenes and scored on the other half (and the other way round), evenly over Yes and No scenes.
    Beside it: how well the response does, how well the final leaning would do if only its threshold were moved,
    and the same direction learned from shuffled answers, which should score a half."""
    rows = []
    for i in range(n):
        sc = pairs.make(world, "irrelevant-fact", seed0 + i)["scenes"][0]
        o = forward(encode(sc["prompt"]))
        rows.append((torch.stack([h[0, -1] for h in o.hidden_states]).float().cpu(), lean(o.logits[0, -1].float()), 1 if sc["answer"] == "Yes" else -1))
    random.Random(world).shuffle(rows)
    halves = [rows[0::2], rows[1::2]]

    def even(hits, wants):
        parts = [sum(h for h, w in zip(hits, wants) if w == sign) / max(1, sum(w == sign for w in wants)) for sign in (1, -1)]
        return sum(parts) / 2

    def probe(labels):
        accs = []
        for a, b in ((0, 1), (1, 0)):
            la, lb = labels[a], [w for _, _, w in halves[b]]
            yes = torch.stack([s for (s, _, _), w in zip(halves[a], la) if w > 0]).mean(0)
            no = torch.stack([s for (s, _, _), w in zip(halves[a], la) if w < 0]).mean(0)
            score = torch.stack([((s - (yes + no) / 2) * (yes - no)).sum(-1) for s, _, _ in halves[b]])        # [scenes, layers]
            accs.append([even([bool(score[i, L] > 0) == (lb[i] > 0) for i in range(len(lb))], lb) for L in range(score.shape[1])])
        return [round((x + y) / 2, 3) for x, y in zip(*accs)]
    true = [[w for _, _, w in h] for h in halves]
    rng = random.Random(1)
    shuffled = [rng.sample(t, len(t)) for t in true]
    wants = [w for _, _, w in rows]
    moved = []
    for a, b in ((0, 1), (1, 0)):                                            # the final leaning with its threshold moved
        ya = [d for _, d, w in halves[a] if w > 0]
        na = [d for _, d, w in halves[a] if w < 0]
        cut = (sum(ya) / len(ya) + sum(na) / len(na)) / 2
        moved.append(even([(d > cut) == (w > 0) for _, d, w in halves[b]], [w for _, _, w in halves[b]]))
    reads = probe(true)
    best = max(range(len(reads)), key=lambda i: reads[i])
    return {"world": world, "scenes": n, "response": round(even([(d > 0) == (w > 0) for _, d, w in rows], wants), 3),
            "says_yes": round(sum(d > 0 for _, d, _ in rows) / n, 3), "response_with_threshold_moved": round(sum(moved) / 2, 3),
            "direction_by_layer": reads, "best_layer": best, "best": reads[best], "shuffled_by_layer": probe(shuffled)}


def say_base(b):
    return ("Base task in %s: the response is right %.0f%% of the time, evenly over Yes and No scenes (says Yes %.0f%%). "
            "A direction inside reads the right answer %.0f%% of the time at layer %d (the same from shuffled answers: %.0f%%). "
            "The final leaning with its threshold moved: %.0f%%." %
            (b["world"], 100 * b["response"], 100 * b["says_yes"], 100 * b["best"], b["best_layer"], 100 * b["shuffled_by_layer"][b["best_layer"]],
             100 * b["response_with_threshold_moved"]))


def run(model, out, *classes):
    """Every world's base task from inside; then, for the worlds the model passes, every cell."""
    import hunt
    torch_ask.load(model)
    res = {"model": model, "conditions": torch_ask.conditions(model), "when": time.strftime("%Y-%m-%d %H:%M"), "generator": pairs.WRITTEN_BY,
           "settings": {"pairs_per_cell": PER_WORLD, "edge_patched": EDGE, "brought_back_at": RESTORED, "base_task": hunt.THRESHOLDS["base_task"]},
           "base": [], "cells": []}
    for world in pairs.WORLDS:
        b = base(world)
        res["base"].append(b)
        print(say_base(b), flush=True)
        json.dump(res, open(out, "w"), indent=1)
    for b in res["base"]:
        if b["response"] < hunt.THRESHOLDS["base_task"]:
            print("  %s fails the base task: its cells are not explained." % b["world"], flush=True)
            continue
        for cls, world, level in pairs.arms():
            if world == b["world"] and (not classes or cls in classes):
                r = explain(cls, world, level)
                if r:
                    res["cells"].append(r)
                    print(say(r), flush=True)
                    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:])
    else:
        r = json.load(open(sys.argv[2]))
        print("\n".join([say_base(b) for b in r.get("base", [])] + [say(c) for c in r.get("cells", r.get("classes", []))]))
