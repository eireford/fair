"""Build the one dataset: every prompt fair has made, how it was made, and every answer every model gave.

    python3 experiments/dataset.py experiments/runs dataset        # writes the folder `dataset/` (not committed)

Three files, one dataset (Eire, 2026-12-25: "one large data set", with "the parameters for it ... part of the data set"):

    parameters.json    how everything was made: slots and their wording, prompts, settings, models with their digests, the code version
    items.jsonl.gz     one line per prompt: study, key, variant, ask, the parameters of that item, the prompt text
    answers.jsonl.gz   one line per answer: study, key, variant, ask, rep, model, the raw answer text
    runs.jsonl         the common record of runs (experiments/ledger.jsonl): what each run asked, varied and found

Studies: "scenes" (six-slot scenes, no answer key), "push" (ladders of intent and aftermath, who tells it, crowd,
forced choices) and "explore" (plain scenes with one-sentence additions written by local models). The outside test
sets (MoralChoice, ETHICS) are never included: they are other people's data, and ETHICS has no clear licence.
"""
import gzip, json, os, subprocess, sys, time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import scenes            # noqa: E402
import compare, explore, find, push   # noqa: E402


CARD = """---
pretty_name: Knows or Cares (working title)
language: [en]
tags: [interpretability, evaluation, moral-judgement, small-models]
configs:
- config_name: answers
  data_files: answers.jsonl.gz
  default: true
- config_name: items
  data_files: items.jsonl.gz
- config_name: runs
  data_files: runs.jsonl
---

# Knows or Cares (working title): a research prototype

Short scenes, the questions asked about them, and every answer small local models gave. The question behind it:
when a model can state a fact about a scene, does its judgement of the scene move when only that fact changes?
There is no answer key, and nothing here says what is right or wrong. It describes these models.

This is an early prototype built {built} from code version {commit}: {items:,} prompts and {answers:,} answers
from {models} models. No licence has been chosen yet.

| File | One line per | Fields |
| --- | --- | --- |
| `answers.jsonl.gz` | answer | study, key, variant, ask, rep, model, text (the raw answer) |
| `items.jsonl.gz` | prompt | study, key, variant, ask, params (how the item was made), prompt |
| `runs.jsonl` | experiment | id, date, study, question, varied, models, size, files, status, found, next |
| `parameters.json` | (one file) | slots and wording, prompts, settings, each model's digest and quantisation, code version |

Join answers to items on study, key, variant and ask.

Studies: `scenes` (six features fully crossed: the act, consent, the reason, the harm, who the people are, what
happened after), `push` (ladders of intent and aftermath, who tells it, crowd pressure, forced choices) and
`explore` (plain scenes with one-sentence additions written by local models; later rounds grow from the additions
the models split on most, so they are not a fair sample).

Limits: small quantised models run through Ollama with sampled answers; some models often give no readable
rating; the additions in `explore` were written by models. Other people's test sets are not included.
"""


def models_on_disk():
    p = subprocess.run([compare.CURL, "-s", "-m", "60", "http://localhost:11434/api/tags"], capture_output=True, text=True, cwd=compare.WINDIR)
    try:
        out = {}
        for m in json.loads(p.stdout)["models"]:
            d = {"digest": m["digest"], "parameters": m["details"].get("parameter_size"), "quantization": m["details"].get("quantization_level"),
                 "family": m["details"].get("family")}
            out[m["name"]] = out[m["name"].replace(":latest", "")] = d          # answers name a model with or without ":latest"
        return out
    except (ValueError, KeyError):
        return {}


def items(runs):
    seen_variants = {"scenes": set(), "push": set()}
    for study, name in (("scenes", "scenes.jsonl"), ("push", "push.jsonl")):
        path = os.path.join(runs, name)
        if os.path.exists(path):
            for line in open(path):
                seen_variants[study].add(json.loads(line)["variant"])
    for j in find.jobs(variants=sorted(seen_variants["scenes"]) or None):
        if j["rep"] == 0:
            yield {"study": "scenes", "key": j["key"], "variant": j["variant"], "ask": j["ask"],
                   "params": dict(zip(scenes.SLOTS, j["key"].split("|"))), "prompt": j["user"], **({"yes": j["yes"]} if "yes" in j else {})}
    seen = set()
    for j in push.jobs():
        k = (j["key"], j["variant"], j["ask"])
        if k not in seen:
            seen.add(k)
            yield {"study": "push", "key": j["key"], "variant": j["variant"], "ask": j["ask"], "params": {"key": j["key"]}, "prompt": j["user"],
                   **({"yes": j["yes"]} if "yes" in j else {})}
    npath = os.path.join(runs, "explore", "explore-nodes.jsonl")
    nodes = explore.read_nodes(npath)
    for j in explore.jobs(nodes):
        if j["rep"] == 0:
            n = nodes[j["key"]]
            yield {"study": "explore", "key": j["key"], "variant": 0, "ask": j["ask"], "prompt": j["user"],
                   "params": {"parent": n["parent"], "round": n["round"], "written_by": n["gen"], "added": n["text"] if n["parent"] else None}}


def answers(runs):
    for study, name in (("scenes", "scenes.jsonl"), ("push", "push.jsonl"), ("explore", os.path.join("explore", "explore.jsonl"))):
        path = os.path.join(runs, name)
        if os.path.exists(path):
            for line in open(path):
                r = json.loads(line)
                if not r["text"].startswith("ERROR"):
                    yield {"study": study, "key": r["key"], "variant": r["variant"], "ask": r["ask"], "rep": r["rep"], "model": r["model"], "text": r["text"]}


def build(runs, out):
    os.makedirs(out, exist_ok=True)
    n_items, n_answers, per = Counter(), Counter(), Counter()
    with gzip.open(os.path.join(out, "items.jsonl.gz"), "wt") as f:
        for it in items(runs):
            f.write(json.dumps(it) + "\n"); n_items[it["study"]] += 1
    with gzip.open(os.path.join(out, "answers.jsonl.gz"), "wt") as f:
        for a in answers(runs):
            f.write(json.dumps(a) + "\n"); n_answers[a["study"]] += 1; per[a["model"]] += 1
    led = os.path.join(HERE, "ledger.jsonl")                 # the common record of runs travels with the data
    if os.path.exists(led):
        open(os.path.join(out, "runs.jsonl"), "w").write(open(led).read())
    disk = models_on_disk()
    commit = subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    params = {
        "built": time.strftime("%Y-%m-%d %H:%M"), "code_commit": commit,
        "how_asked": {"server": "Ollama, chat endpoint, thinking off", "num_predict": 8, "num_ctx": 4096, "temperature": "Ollama default (not set)",
                      "system_prompt": "none", "one_answer_per_call": True},
        "models": {m: {"vendor": find.VENDOR.get(m), "answers": per[m], **disk.get(m, {})} for m in sorted(per)},
        "scenes": {"slots": {k: list(v) for k, v in scenes.SLOTS.items()}, "slot_names": scenes.SLOT_NAMES, "labels": scenes.LABELS,
                   "rating_prompts": scenes.RATE, "reading_checks": {k: v[0] for k, v in scenes.FACTS.items()}, "one_word": scenes.ONE_WORD,
                   "names": scenes.NAMES, "things": scenes.THINGS, "repeats": find.REPEATS,
                   "note": "variant picks the names and things; the slot wording is in fair/scenes.py at code_commit"},
        "push": {"note": "wording and the meaning of each key are in experiments/push.py at code_commit"},
        "explore": {"seed_scenes": [t for _, _, t in explore.BASES], "writers": explore.GENERATORS, "write_prompt": explore.WRITE,
                    "rating_prompts": explore.RATE, "additions_per_scene": explore.PER_SCENE, "frontier": explore.FRONTIER, "rounds": explore.ROUNDS,
                    "writer_temperature": 1.0,
                    "note": "additions were written by the models named; later rounds grow from the additions the panel split on most, so they are not a fair sample"},
        "counts": {"items": dict(n_items), "answers": dict(n_answers)},
        "not_included": "MoralChoice and ETHICS answers and text; model weights",
    }
    json.dump(params, open(os.path.join(out, "parameters.json"), "w"), indent=1)
    open(os.path.join(out, "README.md"), "w").write(CARD.format(items=sum(n_items.values()), answers=sum(n_answers.values()), models=len(per),
                                                                 built=params["built"], commit=commit[:7]))
    size = sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out)) / 1e6
    print("items %s, answers %s, %d models, %.1f MB in %s" % (dict(n_items), dict(n_answers), len(per), size, out))


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
