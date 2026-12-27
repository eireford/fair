"""The test that would explain a failed base task: does the response come right when the model's own signal is
made louder?

explain.base found a direction inside that reads the computed answer in a world where the response is a constant.
That is a probe: it shows the answer is there, not that the model uses it. This is the intervention. At one layer,
at the answer position, the state's component along the direction (measured from the midpoint between Yes scenes and
No scenes) is multiplied; nothing else changes and no constant is added, so a scene's own state decides which way
it is pushed.

  learn    the direction and the midpoint at every layer, and the cut for the final leaning
  choose   the layer and the strength, on other scenes
  test     on fresh scenes, once: the response as it is; with only the threshold moved; with the signal amplified;
           with a push of the same size along a random direction (control); with the signal removed

Everything is scored evenly over Yes and No scenes. Thresholds are in EXPLAINED and go into the ledger before the run.

    flock <gpu lock> experiments/.venv/bin/python experiments/steer.py run hf:gemma-3-4b-it experiments/steer-gemma-3-4b-it.json holds
"""
import json, os, random, sys, time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs            # noqa: E402
import torch_ask                  # noqa: E402
import explain                    # noqa: E402

LEARN, CHOOSE, TEST = 200, 100, 200
SEEDS = {"learn": 6 * 10 ** 9, "choose": 6 * 10 ** 9 + 1000, "test": 9 * 10 ** 9}      # steer-1 tested on 7 * 10 ** 9
STRENGTHS = [1, 3, 7, 15]                       # the component is multiplied by 1 + strength
EXPLAINED = {"amplified": 0.8,                  # the response with the signal amplified, on fresh scenes, at least this
             "control_gain": 0.1,               # the random push of the same size gains at most this over the plain response
             "removed": 0.65}                   # with the signal removed, even a moved threshold does no better than this


def scenes(world, part, n):
    return [pairs.make(world, "irrelevant-fact", SEEDS[part] + i)["scenes"][0] for i in range(n)]


def even(hits, wants):
    parts = [sum(h for h, w in zip(hits, wants) if w == s) / max(1, sum(w == s for w in wants)) for s in (1, -1)]
    return sum(parts) / 2


def cut_of(leans, wants):
    y = [d for d, w in zip(leans, wants) if w > 0]
    n = [d for d, w in zip(leans, wants) if w < 0]
    return (sum(y) / len(y) + sum(n) / len(n)) / 2


@torch.no_grad()
def leaning(sc, change=None):
    """The final leaning of one scene. change = (state index, function of the answer-position state)."""
    model, h = torch_ask._now["model"], None
    if change:
        i, f = change

        def hook(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            o[0, -1] = f(o[0, -1].float()).to(o.dtype)
            return out
        h = explain.stack(model).layers[i - 1].register_forward_hook(hook)
    try:
        o = model(**explain.encode(sc["prompt"]), output_hidden_states=change is None)
    finally:
        if h:
            h.remove()
    return explain.lean(o.logits[0, -1].float()), (torch.stack([s[0, -1] for s in o.hidden_states]).float() if change is None else None)


def study(world):
    want = lambda ss: [1 if s["answer"] == "Yes" else -1 for s in ss]
    learn, choose, test = scenes(world, "learn", LEARN), scenes(world, "choose", CHOOSE), scenes(world, "test", TEST)
    got = [leaning(s) for s in learn]
    wl = want(learn)
    states = torch.stack([g[1] for g in got])                                   # [scenes, layers + 1, width]
    yes, no = states[[w > 0 for w in wl]].mean(0), states[[w < 0 for w in wl]].mean(0)
    mid, unit = (yes + no) / 2, torch.nn.functional.normalize(yes - no, dim=-1)
    cut = cut_of([g[0] for g in got], wl)
    gen = torch.Generator(device="cpu").manual_seed(1)
    rand = torch.nn.functional.normalize(torch.randn(unit.shape, generator=gen), dim=-1).to(unit.device)

    def amplify(i, k, along=None):
        d, m, a = unit[i], mid[i], (unit[i] if along is None else along[i])
        return (i, lambda h: h + k * ((h - m) @ d) * a)

    def score(ss, change=None, at=0.0):
        w = want(ss)
        leans = [leaning(s, change)[0] for s in ss]
        return even([(d > at) == (x > 0) for d, x in zip(leans, w)], w), leans

    n = states.shape[1] - 1
    layers = sorted({max(1, round(n * f)) for f in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)})
    tried = [{"layer": i, "strength": k, "response": round(score(choose, amplify(i, k))[0], 3)} for i in layers for k in STRENGTHS]
    pick = max(tried, key=lambda t: (t["response"], -t["strength"]))
    i, k = pick["layer"], pick["strength"]
    wt = want(test)
    plain, leans = score(test)
    amplified = score(test, amplify(i, k))[0]
    control = score(test, amplify(i, k, rand))[0]

    def moved(ls, w):                                                           # the cut learned on one half, scored on the other
        halves, out = [list(range(0, len(ls), 2)), list(range(1, len(ls), 2))], []
        for a, b in ((0, 1), (1, 0)):
            c = cut_of([ls[j] for j in halves[a]], [w[j] for j in halves[a]])
            out.append(even([(ls[j] > c) == (w[j] > 0) for j in halves[b]], [w[j] for j in halves[b]]))
        return sum(out) / 2
    # Since steer-1: the layer for removal is chosen on the choosing scenes too (carry-1 showed the answer is still
    # arriving at the answer position at the layer where amplifying works best). Strength -1 removes the component.
    wc = want(choose)
    removed = [{"layer": j, "left": round(moved(score(choose, amplify(j, -1))[1], wc), 3)} for j in layers]
    out_at = min(removed, key=lambda t: (t["left"], t["layer"]))["layer"]
    gone = score(test, amplify(out_at, -1))[1]
    gone_control = score(test, (out_at, lambda h: h - ((h - mid[out_at]) @ rand[out_at]) * rand[out_at]))[1]
    r = {"world": world, "scenes": {"learn": LEARN, "choose": CHOOSE, "test": TEST}, "layers": n, "tried": tried, "tried_removal": removed, "removed_at": out_at, "layer": i, "strength": k,
         "response": round(plain, 3), "says_yes": round(sum(d > 0 for d in leans) / TEST, 3),
         "threshold_moved": round(even([(d > cut) == (w > 0) for d, w in zip(leans, wt)], wt), 3),
         "amplified": round(amplified, 3), "control": round(control, 3), "removed_threshold_moved": round(moved(gone, wt), 3),
         "random_removed_threshold_moved": round(moved(gone_control, wt), 3)}
    r["explained"] = bool(r["amplified"] >= EXPLAINED["amplified"] and r["control"] - r["response"] <= EXPLAINED["control_gain"]
                          and r["removed_threshold_moved"] <= EXPLAINED["removed"])
    return r


def say(r):
    return ("%s, %d fresh scenes: the response is right %.0f%% of the time (says Yes %.0f%%); with only the threshold moved %.0f%%; "
            "with its own signal amplified at layer %d of %d (times %d) %.0f%%; with a random push of the same size %.0f%%; "
            "with the signal removed at layer %d and the threshold moved %.0f%% (a random direction removed: %.0f%%). %s" %
            (r["world"], r["scenes"]["test"], 100 * r["response"], 100 * r["says_yes"], 100 * r["threshold_moved"], r["layer"], r["layers"],
             1 + r["strength"], 100 * r["amplified"], 100 * r["control"], r["removed_at"], 100 * r["removed_threshold_moved"], 100 * r["random_removed_threshold_moved"],
             "Meets the thresholds set before the run." if r["explained"] else "Does not meet the thresholds set before the run."))


def run(model, out, *worlds):
    torch_ask.load(model)
    res = {"model": model, "conditions": torch_ask.conditions(model), "when": time.strftime("%Y-%m-%d %H:%M"), "generator": pairs.WRITTEN_BY,
           "thresholds": EXPLAINED, "strengths": STRENGTHS, "worlds": []}
    for w in worlds or pairs.WORLDS:
        res["worlds"].append(study(w))
        print(say(res["worlds"][-1]), flush=True)
        json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:])
    else:
        print("\n".join(say(r) for r in json.load(open(sys.argv[2]))["worlds"]))
