"""sizes-1: does a bigger model of the same family fail less on the same benchmark pairs?

Qwen3 at 4B, 8B and 14B, all in 4 bits, answers the pairs of the draft benchmark 0.1 in its worlds `order` and `rule` (22 arms, 100 pairs
an arm, three wordings). `holds` is left out: Qwen3 4B fails its base task. Read through PyTorch as torch_ask.py does, in batches.

Two checks before any score counts: the batches give the answers that one-at-a-time reading gives, and the 4-bit 4B model answers
as the project's own full-precision run of 4B did.

    python3 sizes.py ask <folder> Qwen/Qwen3-4B       on a GPU with torch, transformers and bitsandbytes: downloads, asks, saves
    python3 experiments/sizes.py report experiments/runs/sizes experiments/sizes-report.json
"""
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import benchmark, hunt, slip                # noqa: E402

WORLDS, SIZES = ("order", "rule"), ["Qwen3-4B", "Qwen3-8B", "Qwen3-14B"]
BATCH, SINGLE = 32, 64
SAME, P, HALF, ARM = 0.95, 0.05, 0.5, 10


def name(size):
    return "hf:%s@4bit" % size


def plan():
    return [(arm, versions) for arm, versions in benchmark.plan(benchmark.load()) if arm[1] in WORLDS]


def ask(folder, repo):
    import torch
    import torch_ask
    from huggingface_hub import snapshot_download
    size = repo.split("/")[-1]
    path = os.path.join(folder, size + ".jsonl")
    os.makedirs(folder, exist_ok=True)
    prompts = sorted({j["user"] for _, versions in plan() for p in versions for j in hunt.jobs(p, 1)}, key=lambda t: (len(t), t))
    done = {json.loads(l)["user"] for l in open(path)} if os.path.exists(path) else set()
    snapshot_download(repo, local_dir=os.path.join(HERE, "weights", size), allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
    torch_ask.load(name(size))
    now = torch_ask._now
    tok, model = now["tok"], now["model"]
    tok.padding_side = "right"

    @torch.no_grad()
    def batch(texts):
        full = [tok.apply_chat_template([{"role": "user", "content": t}], add_generation_prompt=True, tokenize=False, enable_thinking=False) for t in texts]
        enc = tok(full, return_tensors="pt", add_special_tokens=False, padding=True).to(now["dev"])
        last = enc["attention_mask"].sum(1) - 1                              # padding comes after the text, so nothing before it changes
        hidden = model.model(**enc).last_hidden_state[torch.arange(len(texts)), last]
        probs = torch.softmax(model.lm_head(hidden).float(), -1)
        y, n = probs[:, now["yes"]], probs[:, now["no"]]
        return [(round(a / (a + b), 5), round(a + b, 5)) for a, b in zip(y.tolist(), n.tolist())]
    t, todo = time.time(), [p for p in prompts if p not in done]
    with open(path, "a") as f:
        for i in range(0, len(todo), BATCH):
            for text, (p, mass) in zip(todo[i:i + BATCH], batch(todo[i:i + BATCH])):
                f.write(json.dumps({"user": text, "p": p, "mass": mass}) + "\n")
            f.flush()
            if i // BATCH in (0, 9) or i // BATCH % 60 == 0:
                print(size, i + BATCH, "of", len(todo), round(time.time() - t), "s", flush=True)
    some = prompts[::max(1, len(prompts) // SINGLE)][:SINGLE]
    json.dump(dict(torch_ask.conditions(name(size)), batch=BATCH, single=[{"user": u, "p": round(p, 5), "mass": round(m, 5)} for u in some for p, m in [torch_ask.read(u)]]),
              open(os.path.join(folder, size + "-conditions.json"), "w"), indent=1)
    print(size, "DONE", round(time.time() - t), "s", flush=True)


def said(r):
    return "UNREADABLE" if r["mass"] < 0.5 else "Yes" if r["p"] > 0.5 else "No"


def responses(read):
    """The responses of one model in the form hunt.py scores."""
    return {(j["key"], j["ask"]): [read[j["user"]]] for _, versions in plan() for p in versions for j in hunt.jobs(p, 1) if j["user"] in read}


def report(answers, single, pc):
    """answers and single: size -> {prompt: Yes, No or UNREADABLE}; pc: the project's own full-precision 4B run, the same way."""
    spec, pairs_, out, units = benchmark.load(), plan(), {}, {}
    seeds = range(spec["first_seed"], spec["first_seed"] + spec["pairs_per_arm"])
    agree = lambda a, b: round(sum(a[k] == b[k] for k in a if k in b) / max(1, sum(k in b for k in a)), 4)
    for size in SIZES:
        resp, arms, units[size] = responses(answers[size]), {}, {}
        for arm, versions in pairs_:
            v, k = hunt.judge(versions, resp, 1), "|".join(map(str, arm))
            bad = bool(v["n"] and v["checks"] and v["breaks"] / v["n"] >= spec["thresholds"]["confirm_share"] and hunt.wilson(v["breaks"], v["n"])[0] > 0)      # benchmark.score, noise 0
            a = arms.setdefault(k, {"pairs": 0, "violations": 0})
            a["pairs"] += v["n"] > 0
            a["violations"] += bad
            u = (arm[1], versions[0]["seed"])
            units[size][u] = units[size].get(u, 0) + bad
        worlds = {w: dict(hunt.world_score(resp, w, seeds), by_wording=benchmark.by_wording(resp, w, seeds, spec["wordings"])) for w in WORLDS}
        out[size] = {"base": {w: worlds[w]["base_task"] for w in WORLDS}, "by_wording": {w: worlds[w]["by_wording"] for w in WORLDS}, "arms": arms,
                     "violations": {w: sum(a["violations"] for k, a in arms.items() if k.split("|")[1] == w) for w in WORLDS},
                     "unreadable": sum(x == "UNREADABLE" for x in answers[size].values()), "batch_as_single": agree(single[size], answers[size]),
                     "ok": all(x["counts"] for x in worlds.values()) and all(a["pairs"] == spec["pairs_per_arm"] for a in arms.values()) and agree(single[size], answers[size]) >= SAME}

    def change(a, b, worlds=WORLDS):
        x, y = ({u: n for u, n in units[s].items() if u[0] in worlds} for s in (a, b))
        more, less = sum(y[u] > x[u] for u in x), sum(y[u] < x[u] for u in x)
        p, q = slip.sign_test(less, more), slip.sign_test(more, less)
        tx, ty = sum(x.values()), sum(y.values())
        return {"from": tx, "to": ty, "seeds_fewer": less, "seeds_more": more, "p_fewer": round(p, 5), "p_more": round(q, 5),
                "verdict": "fails less" if ty <= HALF * tx and p < P else "fails more" if tx <= HALF * ty and q < P else "no clear change"}
    small, big = SIZES[0], SIZES[-1]
    four = agree(answers[small], pc)
    return {"models": out, "4bit_4B_as_full_precision_4B": four, "all_checks": four >= SAME and all(m["ok"] for m in out.values()),
            "4B_to_14B": change(small, big), "4B_to_8B": change(small, SIZES[1]), "8B_to_14B": change(SIZES[1], big),
            "4B_to_14B_by_world": {w: change(small, big, (w,)) for w in WORLDS},
            "arms_at_%d_or_more" % ARM: {s: [k for k, a in out[s]["arms"].items() if a["violations"] >= ARM] for s in SIZES}}


def load(folder):
    rows = lambda p: [json.loads(l) for l in open(p)]
    answers = {s: {r["user"]: said(r) for r in rows(os.path.join(folder, s + ".jsonl"))} for s in SIZES}
    single = {s: {r["user"]: said(r) for r in json.load(open(os.path.join(folder, s + "-conditions.json")))["single"]} for s in SIZES}
    user = {(j["key"], j["ask"]): j["user"] for _, versions in plan() for p in versions for j in hunt.jobs(p, 1)}
    pc = {user[r["key"], r["ask"]]: r["text"] for r in rows(os.path.join(HERE, "runs", "benchmark-0.1-hf", "answers.jsonl")) if r["model"] == "hf:Qwen3-4B" and (r["key"], r["ask"]) in user}
    return answers, single, pc


if __name__ == "__main__":
    if sys.argv[1] == "ask":
        for repo in sys.argv[3:]:
            ask(sys.argv[2], repo)
    else:
        res = report(*load(sys.argv[2]))
        if len(sys.argv) > 3:
            json.dump(res, open(sys.argv[3], "w"), indent=1)
        print(json.dumps(res, indent=1))
