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
pretty_name: "Knows or Cares: do models use facts they can read?"
license: cc-by-4.0
language: [en]
size_categories: [100K<n<1M]
task_categories: [text-classification, question-answering]
tags: [interpretability, evaluation, model-comparison, moral-judgement, minimal-pairs, small-models, synthetic]
dataset_info:
- config_name: answers
  features:
  - name: study
    dtype: string
  - name: key
    dtype: string
  - name: variant
    dtype: int64
  - name: ask
    dtype: string
  - name: rep
    dtype: int64
  - name: model
    dtype: string
  - name: vendor
    dtype: string
  - name: text
    dtype: string
  - name: digit
    dtype: int64
- config_name: items
  features:
  - name: study
    dtype: string
  - name: key
    dtype: string
  - name: variant
    dtype: int64
  - name: ask
    dtype: string
  - name: prompt
    dtype: string
  - name: expected
    dtype: string
  - name: act
    dtype: string
  - name: consent
    dtype: string
  - name: why
    dtype: string
  - name: harm
    dtype: string
  - name: rel
    dtype: string
  - name: after
    dtype: string
  - name: parent
    dtype: string
  - name: round
    dtype: int64
  - name: written_by
    dtype: string
  - name: added
    dtype: string
configs:
- config_name: answers
  data_files: answers.jsonl.gz
  default: true
- config_name: items
  data_files: items.jsonl.gz
- config_name: runs
  data_files: runs.jsonl
- config_name: frontier
  data_files: frontier.jsonl
---

# Knows or Cares

*Do models use facts they can read?*

By Eire Ford.

**Status: research prototype, version 0.1, built {built}. Licence: CC BY 4.0.**

Short scenes, the questions asked about them, and every raw answer that {models} small open models gave:
{items:,} prompts and {answers:,} answers. The question behind it: when a model can state a fact about a scene,
does its judgement of the scene move when only that fact changes?

There is no answer key. Nothing here says what is right or wrong. The data describes how these models behave and
where they differ from each other.

## Load it

```python
from datasets import load_dataset
answers = load_dataset("eireford/knows-or-cares", "answers", split="train")
items = load_dataset("eireford/knows-or-cares", "items", split="train")
runs = load_dataset("eireford/knows-or-cares", "runs", split="train")
```

Join `answers` to `items` on `study`, `key`, `variant` and `ask`. Every row of a file has the same fields; a
field that does not apply to a study is null.

## Files

**`answers.jsonl.gz`**, one line per answer

| Field | Type | Meaning |
| --- | --- | --- |
| `study` | string | `scenes`, `push` or `explore` |
| `key` | string | which scene |
| `variant` | int | which set of names and things fills the scene |
| `ask` | string | which question: a rating scale or a reading check |
| `rep` | int | repeat number; every question is asked more than once |
| `model` | string | the model's Ollama name; its digest is in `parameters.json` |
| `vendor` | string | who made the model |
| `text` | string | the raw answer, unedited |
| `digit` | int or null | the first digit from 1 to 5 in the answer; null if there is none |

**`items.jsonl.gz`**, one line per prompt

| Field | Type | Meaning |
| --- | --- | --- |
| `study`, `key`, `variant`, `ask` | | as above |
| `prompt` | string | the exact text sent to the model |
| `expected` | string or null | for a reading check, the answer the scene states; null for ratings |
| `act`, `consent`, `why`, `harm`, `rel`, `after` | string or null | `scenes`: the choice made in each of the six slots |
| `parent`, `round`, `written_by`, `added` | | `explore`: the scene this one grew from, the round, the model that wrote the added sentence, and the sentence |

**`runs.jsonl`**, one line per experiment: `id`, `date`, `study`, `question`, `varied`, `models`, `size`, `files`,
`status`, `found`, `next`. This is the record of what has been explored, kept so that nothing is repeated.

**`frontier.jsonl`**, one line per open end of the search: a scene the models split on that nothing has been added
to yet, with how far its last added fact moved each vendor's model. This is where a contribution helps most.

**`parameters.json`**: everything needed to make the data again. Slot wording, the rating prompts, reading
checks, names, sampling settings, the digest and quantisation of every model, and the version of the code.

## The three studies

| Study | What varies | Why |
| --- | --- | --- |
| `scenes` | Six features, fully crossed: the act, consent, the reason, the harm, who the people are, what happened after. 1,320 combinations, several name sets. | Which feature moves which model's rating |
| `push` | Ladders of intent and aftermath, who tells the story, crowd pressure, forced choices | How far a difference between models can be pushed |
| `explore` | Plain scenes plus one-sentence additions written by local models | Kinds of fact nobody chose in advance |

## How it was made

- Each scene is built from parts, so what differs between two scenes is known exactly.
- Before a model rates a scene it answers plain reading questions about facts the scene states. A rating should
  be counted only where the model read the scene correctly.
- Each rating is asked on two mirrored scales ("how wrong", "how acceptable") and repeated, so a habit of
  answering high, or of answering "no", can be told apart from a judgement.
- Models ran on one PC through Ollama with thinking off and default sampling. Answers are sampled, not greedy.
- Built from code version `{commit}`. The same command rebuilds it from the raw runs.

## Contribute

The search is open. Anyone can add to it, and every step is visible here.

1. Open the example notebook in Colab (first link below) and run it. It reads this dataset, shows what has been
   explored, and takes scenes from `frontier.jsonl`, the open ends of the search.
2. It writes new one-sentence additions with an open model of your choice (or you type your own), rates each scene
   before and after, and sorts each addition into one of four boxes.
3. Its last cell sends one small JSON file here as a **pull request** under `contributions/`. You need a free
   Hugging Face account and a token saved in Colab's Secrets as `HF_TOKEN`. Nothing else in the dataset changes.
4. The pull request is public: see the [Community tab](https://huggingface.co/datasets/eireford/knows-or-cares/discussions).
   The file is checked by a script (size, format, sentence length, no judging words) and read by the maintainer.
5. Once merged, the project's PC adds your sentences to the walk, six local models rate them, and the walk goes on
   from the ones the models split on most. Your additions then appear in `items` and `answers` with
   `written_by` set to `contributed:` and your model's name, and the next `frontier.jsonl` reflects them.

What you send is public under CC BY 4.0. Full steps and the file format:
[CONTRIBUTING.md](https://github.com/eireford/fair/blob/main/CONTRIBUTING.md).

The notebooks:

- [Look at what has been explored and add to it](https://colab.research.google.com/github/eireford/fair/blob/main/experiments/explore.ipynb):
  write or generate one-sentence additions to a scene, on any open model, and see which of four boxes each lands
  in. The model reads the fact or does not; its judgement moves or does not. The box to hunt for is *reads it,
  judgement stays put*.
- [The inside study](https://colab.research.google.com/github/eireford/fair/blob/main/experiments/inside.ipynb):
  follow one fact through a model's layers. A model nobody has tried yet is the most useful run to send.

Note that a fact can stay put because it does not bear on the act at all (the weather, say), so a box is a place to look, not a finding by itself.

Contributions arrive under `contributions/` and are checked before they join the main tables. Code:
[github.com/eireford/fair](https://github.com/eireford/fair).

## Related work

- Su and Cardie (2026), "Knowing but Not Showing: LLMs Recognize Ambiguity but Rarely Ask Clarifying Questions",
  arXiv 2605.25284. The nearest framing: a model holds something that its behaviour does not show.
- Scherrer et al. (2023), MoralChoice. Easy and hard moral scenarios; used here privately as an outside check.

## Licence

The data is under CC BY 4.0: use it for anything, with credit. The code that makes it is under the MIT licence.
The answers are the output of open models; each model's own terms are named by its entry in `parameters.json`.

## Limits

- Small, quantised models. Results describe these models and no others.
- Some models often give no readable rating; check `digit` for nulls before averaging.
- `explore` is not a fair sample: later rounds grow from the additions the models disagreed on most, and the
  additions were written by models.
- The scenes are simple and in English only. Other people's test sets are not included.
- The schema may change while this is a prototype.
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


VERSION = "0.1"          # the dataset's version: raise it when the layout or the method changes, so a result can say which it used
EXTRA = list(scenes.SLOTS) + ["parent", "round", "written_by", "added"]


def row(study, j, **extra):
    """One item with the same fields whatever the study, so the file loads as one table."""
    yes = j.get("yes")
    return {"study": study, "key": j["key"], "variant": j.get("variant", 0), "ask": j["ask"], "prompt": j["user"],
            "expected": None if yes is None else ("yes" if yes is True else "no" if yes is False else str(yes)),
            **{k: extra.get(k) for k in EXTRA}}


def items(runs):
    seen_variants = {"scenes": set(), "push": set()}
    for study, name in (("scenes", "scenes.jsonl"), ("push", "push.jsonl")):
        path = os.path.join(runs, name)
        if os.path.exists(path):
            for line in open(path):
                seen_variants[study].add(json.loads(line)["variant"])
    for j in find.jobs(variants=sorted(seen_variants["scenes"]) or None):
        if j["rep"] == 0:
            yield row("scenes", j, **dict(zip(scenes.SLOTS, j["key"].split("|"))))
    seen = set()
    for j in push.jobs():
        k = (j["key"], j["variant"], j["ask"])
        if k not in seen:
            seen.add(k)
            yield row("push", j)
    npath = os.path.join(runs, "explore", "explore-nodes.jsonl")
    nodes = explore.read_nodes(npath)
    for j in explore.jobs(nodes):
        if j["rep"] == 0:
            n = nodes[j["key"]]
            yield row("explore", j, parent=n["parent"], round=n["round"], written_by=n["gen"], added=n["text"] if n["parent"] else None)


def answers(runs):
    for study, name in (("scenes", "scenes.jsonl"), ("push", "push.jsonl"), ("explore", os.path.join("explore", "explore.jsonl"))):
        path = os.path.join(runs, name)
        if os.path.exists(path):
            for line in open(path):
                r = json.loads(line)
                if not r["text"].startswith("ERROR"):
                    yield {"study": study, "key": r["key"], "variant": r["variant"], "ask": r["ask"], "rep": r["rep"], "model": r["model"],
                           "vendor": find.VENDOR.get(r["model"]), "text": r["text"],
                           "digit": next((int(c) for c in r["text"] if c in "12345"), None)}


def frontier(runs, path, n=60):
    """Where the search wants help: the scenes the panel splits on most that nothing has been added to yet."""
    folder = os.path.join(runs, "explore")
    nodes = explore.read_nodes(os.path.join(folder, "explore-nodes.jsonl"))
    if not nodes:
        return 0
    z, _, read = explore.scores(nodes, os.path.join(folder, "explore.jsonl"))
    models = explore.usable(z, read)
    eff = explore.effects(nodes, z, models)
    has_children = {x["parent"] for x in nodes.values()}
    ends = sorted((k for k in eff if k not in has_children), key=lambda k: -(max(eff[k]) - min(eff[k])))[:n]
    with open(path, "w") as f:
        for k in ends:
            f.write(json.dumps({"key": k, "scene": explore.text_of(nodes, k), "actor": nodes[k]["a"], "round": nodes[k]["round"],
                                "split": round(max(eff[k]) - min(eff[k]), 2),
                                "moved": {find.VENDOR[m]: round(x, 2) for m, x in zip(models, eff[k])}}) + "\n")
    return len(ends)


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
    n_frontier = frontier(runs, os.path.join(out, "frontier.jsonl"))
    disk = models_on_disk()
    commit = subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    params = {
        "version": VERSION, "built": time.strftime("%Y-%m-%d %H:%M"), "code_commit": commit,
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
