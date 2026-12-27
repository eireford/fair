"""What carries the answer? steer-1 removed the computed-answer direction at one layer at the answer position and the
answer was still there. This removes it over windows of layers and over groups of positions, to find the smallest
removal that takes the answer away.

A direction and a midpoint are learned for every layer and every one of the last T positions (T = the shortest
question-and-instruction tail, so position k from the end is the same word in every scene). Removing means setting
the state's component along the direction to the midpoint's. Positions are grouped: answer (the last), instruction
("Answer with one word..." and the chat template after it) and question ("Does X have the Y now?").

Scored on fresh scenes, evenly over Yes and No, as the final leaning with its threshold moved (the cut learned on one
half of the scenes and scored on the other), since the plain response is a constant. Beside every removal that takes
the answer away, the same removal along random directions is run as a control. Also reported: after removal at one
layer, how well each later layer's direction reads the answer again at the answer position (re-entry).

This run is exploratory: it places what carries the answer; it sets no threshold for "explained".

    flock <gpu lock> experiments/.venv/bin/python experiments/carry.py run hf:gemma-3-4b-it experiments/carry-gemma-3-4b-it.json holds
"""
import json, os, sys, time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs            # noqa: E402
import torch_ask                  # noqa: E402
import explain                    # noqa: E402
import steer                      # noqa: E402

LEARN, TEST = 300, 200
GONE, KEPT = 0.65, 0.85           # taken away at or under GONE; a control should stay at or over KEPT


def tail(sc):
    """(tokens from the start of the question to the end, tokens after the question's end)."""
    tok = torch_ask._now["tok"]
    text = tok.apply_chat_template([{"role": "user", "content": sc["prompt"]}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
    off = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    a = text.index(sc["question"])
    b = a + len(sc["question"])
    return sum(1 for s, e in off if e > a), sum(1 for s, e in off if s >= b)


@torch.no_grad()
def passes(sc, T, layers=(), mask=None, mid=None, unit=None, keep=False):
    """One run. In the layers given (state indices), at the masked ones of the last T positions, the component along
    unit is set to the midpoint's. Returns the final leaning and, if keep, every layer's state at the last T positions."""
    model, hooks = torch_ask._now["model"], []
    for i in layers:
        def hook(mod, inp, out, i=i):
            o = out[0] if isinstance(out, tuple) else out
            h = o[0, -T:].float()
            comp = ((h - mid[i]) * unit[i]).sum(-1, keepdim=True)
            o[0, -T:] = (h - mask[:, None] * comp * unit[i]).to(o.dtype)
            return out
        hooks.append(explain.stack(model).layers[i - 1].register_forward_hook(hook))
    try:
        o = model(**explain.encode(sc["prompt"]), output_hidden_states=keep)
    finally:
        for h in hooks:
            h.remove()
    return explain.lean(o.logits[0, -1].float()), (torch.stack([s[0, -T:] for s in o.hidden_states]).float() if keep else None)


def study(world):
    want = lambda ss: [1 if s["answer"] == "Yes" else -1 for s in ss]
    learn = [pairs.make(world, "irrelevant-fact", 6 * 10 ** 9 + i)["scenes"][0] for i in range(LEARN)]
    test = [pairs.make(world, "irrelevant-fact", 8 * 10 ** 9 + i)["scenes"][0] for i in range(TEST)]
    tails = [tail(s) for s in learn + test]
    T, after = min(t for t, _ in tails), min(a for _, a in tails)
    dev = torch_ask._now["dev"]
    sums, counts = {1: 0, -1: 0}, {1: 0, -1: 0}
    for s, w in zip(learn, want(learn)):
        sums[w] = sums[w] + passes(s, T, keep=True)[1]
        counts[w] += 1
    yes, no = sums[1] / counts[1], sums[-1] / counts[-1]                        # [layers + 1, T, width]
    mid, unit = (yes + no) / 2, torch.nn.functional.normalize(yes - no, dim=-1)
    gen = torch.Generator(device="cpu").manual_seed(1)
    rand = torch.nn.functional.normalize(torch.randn(unit.shape, generator=gen), dim=-1).to(dev)
    n = unit.shape[0] - 1
    groups = {"answer": [T - 1], "instruction": list(range(T - after, T - 1)), "question": list(range(0, T - after)),
              "all": list(range(T))}
    masks = {}
    for g, idx in groups.items():
        m = torch.zeros(T, device=dev)
        m[idx] = 1
        masks[g] = m
    wt = want(test)
    halves = [list(range(0, TEST, 2)), list(range(1, TEST, 2))]

    def moved(ls):
        out = []
        for a, b in ((0, 1), (1, 0)):
            c = steer.cut_of([ls[j] for j in halves[a]], [wt[j] for j in halves[a]])
            out.append(steer.even([(ls[j] > c) == (wt[j] > 0) for j in halves[b]], [wt[j] for j in halves[b]]))
        return round(sum(out) / 2, 3)

    def remove(group, lo, hi, along=None):
        ls = [passes(s, T, range(lo, hi + 1), masks[group], mid, unit if along is None else along)[0] for s in test]
        return moved(ls)
    rows = []

    def add(kind, group, lo, hi):
        r = {"kind": kind, "positions": group, "from": lo, "to": hi, "left": remove(group, lo, hi)}
        if r["left"] <= GONE:
            r["control"] = remove(group, lo, hi, rand)
        rows.append(r)
        print("  %-8s %-11s layers %2d to %2d: %.0f%% left%s" % (kind, group, lo, hi, 100 * r["left"],
              "; random directions %.0f%%" % (100 * r["control"]) if "control" in r else ""), flush=True)
    res = {"world": world, "scenes": {"learn": LEARN, "test": TEST}, "layers": n, "tail": T, "tail_range": [T, max(t for t, _ in tails)],
           "positions": {g: len(i) for g, i in groups.items()}, "untouched": moved([passes(s, T)[0] for s in test]), "rows": rows}
    print("%s: %d layers, tail %d tokens (%s); untouched %.0f%%" % (world, n, T, res["positions"], 100 * res["untouched"]), flush=True)
    step = max(1, n // 17)
    for i in range(step, n + 1, step):                                          # one layer at a time
        for g in ("answer", "all"):
            add("single", g, i, i)
    for g in ("answer", "instruction", "question", "all"):                      # from a layer to the end
        for lo in range(1, n + 1, max(1, n // 8)):
            add("onward", g, lo, n)
    for g in ("answer", "instruction", "question", "all"):                      # from the start to a layer
        for hi in range(max(1, n // 8), n + 1, max(1, n // 8)):
            add("until", g, 1, hi)
    # Re-entry: remove at the answer position at one layer; how well does each later layer read the answer there again?
    L0 = round(n * 0.6)
    hits = None
    for s, w in zip(test, wt):
        st = passes(s, T, [L0], masks["answer"], mid, unit, keep=True)[1][:, -1]          # [layers + 1, width]
        score = ((st - mid[:, -1]) * unit[:, -1]).sum(-1)                                  # [layers + 1]
        h = torch.stack([(score > 0) == (w > 0), torch.full_like(score, w) > 0]).cpu()
        hits = h[None] if hits is None else torch.cat([hits, h[None]])
    ok, isyes = hits[:, 0], hits[:, 1, 0]
    res["reentry"] = {"removed_at": L0, "read_by_layer": [round(((ok[isyes, L].float().mean() + ok[~isyes, L].float().mean()) / 2).item(), 3)
                                                          for L in range(n + 1)]}
    print("  re-entry after removal at layer %d: %s" % (L0, res["reentry"]["read_by_layer"][L0:]), flush=True)
    return res


def run(model, out, *worlds):
    torch_ask.load(model)
    res = {"model": model, "conditions": torch_ask.conditions(model), "when": time.strftime("%Y-%m-%d %H:%M"), "generator": pairs.WRITTEN_BY,
           "settings": {"taken_away_at": GONE, "control_kept_at": KEPT}, "worlds": []}
    for w in worlds or pairs.WORLDS:
        res["worlds"].append(study(w))
        json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    run(*sys.argv[2:])
