"""How many steps before a model breaks? (Eire, 2026-12-26: "how many levels of indirection there are before the
model breaks".) A depth sweep: the same plain question, with one more step each time between the stated facts and
the answer.

  holds   one more hand-off:   "Ben had the map. Ben gave the map to Nia. Nia gave the map to Jun. ..."
          Yes scenes ask about the last holder, No scenes about an earlier one
  order   one more comparison: "Eli is taller than Chen. Chen is taller than Nia. ..." asked end to end, so every
          comparison is needed
  rule    one more rule in the chain: "The lamp turns on when the alarm rings, and at no other time. ..."

Nothing adapts and nothing is paired: every model gets the same scenes, half Yes and half No at each depth, scored
evenly over the two (balanced accuracy), so a constant answer scores a half. The answers are computed by pairs.text.

    python3 experiments/depth.py run experiments/runs/depth [models]
    python3 experiments/depth.py report experiments/runs/depth experiments/depth-report.json
"""
import json, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs            # noqa: E402
import hunt                       # noqa: E402

DEPTHS = {"holds": range(1, 11), "order": range(1, 11), "rule": range(1, len(pairs.ROWS) + 1)}
PER_DEPTH, SAMPLES = 40, 3        # scenes at each depth (half Yes, half No); responses a scene from a sampled model
BASE_TASK = hunt.THRESHOLDS["base_task"]


def state(world, depth, yes, rng):
    if world == "holds":
        return {"world": world, "thing": rng.choice(pairs.THINGS), "people": rng.sample(pairs.NAMES, depth + 1),
                "q": depth if yes else rng.randrange(depth), "neg": False}
    if world == "order":
        return {"world": world, "attr": rng.randrange(len(pairs.ATTRS)), "people": rng.sample(pairs.NAMES, depth + 1),
                "q": (0, depth) if yes else (depth, 0), "seq": list(range(depth))}
    return {"world": world, "rows": rng.sample(range(len(pairs.ROWS)), depth), "happened": yes, "neg": False, "seq": list(range(depth + 1))}


def scenes():
    out = []
    for world, depths in DEPTHS.items():
        for d in depths:
            for i in range(PER_DEPTH):
                rng = random.Random("depth|%s|%d|%d" % (world, d, i))
                st = state(world, d, i % 2 == 0, rng)
                facts, q, answer = pairs.text(st)
                assert answer == ("Yes" if i % 2 == 0 else "No")
                sc = pairs.scene(facts, q, answer)
                out.append({"key": "depth|%s|%d|%d" % (world, d, i), "world": world, "depth": d, "prompt": sc["prompt"], "answer": answer,
                            "back": (d - st["q"]) if world == "holds" else None})
    return out


def run(folder, *models):
    import find
    os.makedirs(folder, exist_ok=True)
    models = list(models) or find.MODELS
    json.dump({"when": time.strftime("%Y-%m-%d %H:%M"), "generator": pairs.WRITTEN_BY, "depths": {w: list(d) for w, d in DEPTHS.items()},
               "per_depth": PER_DEPTH, "samples": SAMPLES, "base_task": BASE_TASK}, open(os.path.join(folder, "setup.json"), "w"), indent=1)
    for m in models:
        n = 1 if m.startswith("hf:") else SAMPLES
        hunt.ask(m, [{"key": s["key"], "variant": 0, "ask": "q", "rep": r, "user": s["prompt"]} for s in scenes() for r in range(n)],
                 os.path.join(folder, "answers.jsonl"))
    if not any(m.startswith("hf:") for m in models):
        json.dump({"when": time.strftime("%Y-%m-%d %H:%M"), "models": models}, open(os.path.join(folder, "done.json"), "w"))


def report(folder, out=None):
    path = os.path.join(folder, "answers.jsonl")
    models = sorted({json.loads(l)["model"] for l in open(path)})
    all_scenes = scenes()
    res = {"when": time.strftime("%Y-%m-%d %H:%M"), "generator": pairs.WRITTEN_BY, "per_depth": PER_DEPTH, "base_task": BASE_TASK, "models": {}}
    for m in models:
        resp = hunt.responses(path, m)
        res["models"][m] = {}
        for world, depths in DEPTHS.items():
            rows, held = [], 0
            for d in depths:
                hit = {"Yes": [0, 0], "No": [0, 0]}
                unread = asked = 0
                for s in all_scenes:
                    if s["world"] == world and s["depth"] == d:
                        for t in resp.get((s["key"], "q"), []):
                            got = hunt.parse(t)
                            asked += 1
                            unread += got is None
                            hit[s["answer"]][0] += got == s["answer"]
                            hit[s["answer"]][1] += 1
                if not asked:
                    continue
                y, n = hit["Yes"][0] / max(1, hit["Yes"][1]), hit["No"][0] / max(1, hit["No"][1])
                rows.append({"depth": d, "balanced": round((y + n) / 2, 3), "right_when_yes": round(y, 3), "right_when_no": round(n, 3),
                             "unreadable": unread, "responses": asked})
                if held == d - 1 and rows[-1]["balanced"] >= BASE_TASK:
                    held = d
            res["models"][m][world] = {"holds_to_depth": held, "by_depth": rows}
    if out:
        json.dump(res, open(out, "w"), indent=1)
    return res


def show(res):
    for m, worlds in res["models"].items():
        print(m)
        for w, r in worlds.items():
            print("  %-5s holds to depth %2d | %s" % (w, r["holds_to_depth"], " ".join("%d:%.2f" % (x["depth"], x["balanced"]) for x in r["by_depth"])))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:])
    elif sys.argv[1] == "sample":
        for s in scenes():
            if s["key"].endswith("|1") and s["depth"] in (1, 4):
                print(s["world"], s["depth"], "|", s["prompt"].replace("\n", " / "), "=>", s["answer"])
    else:
        show(report(*sys.argv[2:]))
