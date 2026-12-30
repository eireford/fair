"""precision-1: how much of a benchmark score belongs to the way the model was loaded?

sizes-1 found, after the run, that Qwen3 4B broke 63 of 2,200 pairs at full precision and 157 in 4 bits. But the first ran on our own card
one question at a time and the second on Colab in batches. So two runs at full precision (bfloat16) on Colab, same questions, same batches:
4B, the control (does the move to Colab change anything?), and 8B, the test (is 4 bits worse there too?).

    python3 precision.py ask <folder> Qwen/Qwen3-4B Qwen/Qwen3-8B       on a GPU with at least 20 GB
    python3 experiments/precision.py report experiments/runs/precision experiments/precision-report.json
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import benchmark, hunt, sizes, slip         # noqa: E402

BASE, READ, SAME, CONTROL, TIMES, P = 0.8, 95, 0.95, 0.99, 1.5, 0.05


def units(answers):
    """Broken pairs, by arm and by unit. A unit is a world and a first scene: rule scenes repeat between seeds, and a repeat is not new evidence."""
    spec, resp, arms, seen, by = benchmark.load(), sizes.responses(answers), {}, {}, {}
    for arm, versions in sizes.plan():
        v, k = hunt.judge(versions, resp, 1), "|".join(map(str, arm))
        bad = bool(v["n"] and v["checks"] and v["breaks"] / v["n"] >= spec["thresholds"]["confirm_share"] and hunt.wilson(v["breaks"], v["n"])[0] > 0)
        a = arms.setdefault(k, {"pairs": 0, "violations": 0})
        a["pairs"] += v["n"] > 0
        a["violations"] += bad
        u = (arm[1], versions[0]["scenes"][0]["prompt"])
        by[u] = by.get(u, 0) + bad
        seen[u] = seen.get(u, 0) + 1
    return arms, {u: by[u] / seen[u] for u in by}


def score(answers, single):
    spec = benchmark.load()
    seeds = range(spec["first_seed"], spec["first_seed"] + spec["pairs_per_arm"])
    resp, (arms, by) = sizes.responses(answers), units(answers)
    base = {w: hunt.world_score(resp, w, seeds)["base_task"] for w in sizes.WORLDS}
    batch = sum(single[u] == answers[u] for u in single) / len(single)
    return {"base": base, "by_wording": {w: benchmark.by_wording(resp, w, seeds, spec["wordings"]) for w in sizes.WORLDS}, "arms": arms,
            "violations": sum(a["violations"] for a in arms.values()), "unreadable": sum(x == "UNREADABLE" for x in answers.values()),
            "batch_as_single": round(batch, 4),
            "ok": all(b is not None and b >= BASE for b in base.values()) and all(a["pairs"] >= READ for a in arms.values()) and batch >= SAME}, by


def compare(full, four):
    """full and four: (score, units) of one size at full precision and in 4 bits."""
    (a, x), (b, y) = full, four
    more, fewer = sum(y[u] > x[u] for u in x), sum(y[u] < x[u] for u in x)
    p, q = slip.sign_test(more, fewer), slip.sign_test(fewer, more)
    u, v = a["violations"], b["violations"]
    return {"full": u, "four_bit": v, "units": len(x), "units_more_in_4bit": more, "units_fewer_in_4bit": fewer, "p_more": round(p, 5), "p_fewer": round(q, 5),
            "verdict": "4 bits fails more" if v >= TIMES * u and v > u and p < P else "4 bits fails less" if u >= TIMES * v and u > v and q < P else "no clear change"}


def report(full, full_single, four, four_single, pc):
    """Each of the first four: size -> {prompt: Yes, No or UNREADABLE}. pc: the project's own full-precision 4B run on its own card."""
    f = {s: score(full[s], full_single[s]) for s in full}
    q = {s: score(four[s], four_single[s]) for s in full}
    home = sum(full["Qwen3-4B"][u] == pc[u] for u in pc) / len(pc)
    same = {s: round(sum(full[s][u] == four[s][u] for u in full[s]) / len(full[s]), 4) for s in full}
    return {"control_4B_colab_as_own_card": round(home, 4), "control_ok": home >= CONTROL, "same_answers_full_and_4bit": same,
            "full": {s: f[s][0] for s in f}, "four_bit": {s: q[s][0] for s in q},
            "counts": {s: home >= CONTROL and f[s][0]["ok"] and q[s][0]["ok"] for s in f}, "compare": {s: compare(f[s], q[s]) for s in f}}


def load(folder, names=("Qwen3-4B", "Qwen3-8B")):
    rows = lambda p: [json.loads(l) for l in open(p)]
    answers = {s: {r["user"]: sizes.said(r) for r in rows(os.path.join(folder, s + ".jsonl"))} for s in names}
    single = {s: {r["user"]: sizes.said(r) for r in json.load(open(os.path.join(folder, s + "-conditions.json")))["single"]} for s in names}
    return answers, single


if __name__ == "__main__":
    if sys.argv[1] == "ask":
        sizes.name = lambda size: "hf:" + size                       # the same reading as sizes-1, without the 4-bit loading
        for repo in sys.argv[3:]:
            sizes.ask(sys.argv[2], repo)
    else:
        four, four_single, pc = sizes.load(os.path.join(HERE, "runs", "sizes"))
        res = report(*load(sys.argv[2]), four, four_single, pc)
        if len(sys.argv) > 3:
            json.dump(res, open(sys.argv[3], "w"), indent=1)
        print(json.dumps(res, indent=1))
