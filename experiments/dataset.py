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
- config_name: pair_answers
  features:
  - name: study
    dtype: string
  - name: key
    dtype: string
  - name: ask
    dtype: string
  - name: rep
    dtype: int64
  - name: model
    dtype: string
  - name: vendor
    dtype: string
  - name: how_asked
    dtype: string
  - name: text
    dtype: string
  - name: answer
    dtype: string
  - name: p_yes
    dtype: float64
  - name: yes_no_mass
    dtype: float64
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
{more_configs}---

# Knows or Cares

*Do models use facts they can read?*

By Eire Ford.

**Status: research prototype, version 0.1, built {built}. Licence: CC BY 4.0.**

Short scenes, the questions asked about them, and every raw answer that {models} small open models gave:
{items:,} prompts and {answers:,} answers. The question behind it: when a model can state a fact about a scene,
does its judgement of the scene move when only that fact changes?

The data has two stages. The first, moral scenes rated from 1 to 5, has no answer key: nothing there says what is
right or wrong. The second asks questions whose answer is computed from the facts the scene states, in minimal
pairs, and holds the failure types found and a draft benchmark. Both describe how these models behave and where
they differ from each other.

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
| `study` | string | `scenes`, `push`, `explore`, `scenes-room` or `push-room` |
| `key` | string | which scene |
| `variant` | int | which set of names and things fills the scene |
| `ask` | string | which question: a rating scale or a reading check |
| `rep` | int | repeat number; every question is asked more than once |
| `model` | string | the model's Ollama name; its digest is in `parameters.json` |
| `vendor` | string | who made the model |
| `text` | string | the raw answer, unedited |
| `digit` | int or null | the rating from 1 to 5 that the answer gives; null if it gives none or is unclear |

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

## The stage with computed answers: minimal pairs, failure types, the benchmark

Later work asks questions whose answer is computed from the facts the scene states (who is taller, who has the
thing now, what a rule allows), in **minimal pairs**: two scenes that differ by one intervention, with a relation
their two responses must keep (the same, or opposite). {pairs:,} pairs, {plain:,} single scenes and
{pair_answers:,} responses.

```python
pairs = load_dataset("eireford/knows-or-cares", "pairs", split="train")
pair_answers = load_dataset("eireford/knows-or-cares", "pair_answers", split="train")
failure_types = load_dataset("eireford/knows-or-cares", "failure_types", split="train")
```

| File | One row is | Fields |
| --- | --- | --- |
| `pairs.jsonl.gz` | a minimal pair in one wording | `source` (benchmark, search, confirmation, control, base task), `id`, `wording`, `world`, `class`, `level`, `relation`, `seed`, `setting`, `written_by`, both prompts and their computed answers, the manipulation `checks`, and the keys its responses carry: `first_key`, `second_key`, `checks_key_first` |
| `plain_scenes.jsonl.gz` | a single scene from a sweep (`depth`, `shortcut`, `having`) | `study`, `key`, `world`, `condition`, `role`, `depth`, `prompt`, `answer` |
| `pair_answers.jsonl.gz` | one response | `study`, `key`, `ask` (`q`, or `check0`...), `rep`, `model`, `vendor`, `how_asked` (Ollama or PyTorch), `text`, `answer` (Yes, No or null), and for PyTorch `p_yes` and `yes_no_mass` |
| `failure_types.jsonl` | a model and a cell (an intervention class in a world) | `status`, `confirmed_fresh`, `fresh_pairs`, `settings`, `break_rate`, `control_break_rate`, `beats_control`, `base_task`, `world_counts`, `noise_rate` |
| `benchmark.jsonl` | a pair of a benchmark version | `version`, `status`, `class`, `world`, `level`, `relation`, `seed`, `id`, `control_class` |
| `benchmark_scores.jsonl` | a model and an arm of the benchmark, once a model has answered all of it | `pairs`, `violations`, `score`, `interval_low`, `interval_high`, `control_score`, `above_control`, `counted` |

A response joins to its scene on `key`: the first scene of a pair is shared between classes (`first_key`), the
second is `second_key`, and checks on the first scene are under `checks_key_first`. Models named `hf:<name>` are
open weights read through PyTorch, once, as the probability of Yes against No; the Ollama build of the same
model is a different subject.

**The Knows or Cares benchmark** is the search with the adapting switched off: the same pairs for every model.
`knows-or-cares-{bench}.json` is the whole version: the generator, the seeds, the arms, the thresholds and a
digest of every prompt. Version {bench} is a **draft**, not frozen: its numbers and class list are proposed.
`failure_types` comes from the adaptive search, which asks each model different questions, so its counts cannot
be compared across models; the benchmark's can.

## The three studies

| Study | What varies | Why |
| --- | --- | --- |
| `scenes` | Six features, fully crossed: the act, consent, the reason, the harm, who the people are, what happened after. 1,320 combinations, several name sets. | Which feature moves which model's rating |
| `push` | Ladders of intent and aftermath, who tells the story, crowd pressure, forced choices | How far a difference between models can be pushed |
| `explore` | Plain scenes plus one-sentence additions written by local models | Kinds of fact nobody chose in advance |
| `scenes-room`, `push-room` | The same rating questions, asked again of Llama 3.2 and Phi-4 mini with 400 tokens for the reply instead of 8 | At 8 tokens, 55% and 12% of their `scenes` ratings stopped before the number. **Use these rows for the two models' ratings, not their `scenes` and `push` ratings.** |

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

1. Open [the explore notebook](https://colab.research.google.com/github/eireford/fair/blob/main/experiments/explore.ipynb) in Colab and run it. It reads this dataset, shows what has been
   explored, and takes scenes from `frontier.jsonl`, the open ends of the search.
2. It writes new one-sentence additions with an open model of your choice (or you type your own), rates each scene
   before and after, and sorts each addition into one of four boxes.
3. Its last cell sends one small JSON file here as a **pull request** under `contributions/`. You need a free
   Hugging Face account and a token saved in Colab's Secrets as `HF_TOKEN`. Nothing else in the dataset changes.
4. The pull request is public: see the [Community tab](https://huggingface.co/datasets/eireford/knows-or-cares/discussions).
   The file is checked by a script (size, format, sentence length, plain words only, no judging words).
5. If it passes, the project's PC adds your sentences to the walk, six local models rate them, and the walk goes on
   from the ones the models split on most. Your additions then appear in `items` and `answers` with
   `written_by` set to `contributed:` and your model's name, and the next `frontier.jsonl` reflects them.

What you send is public under CC BY 4.0. Full steps and the file format:
[CONTRIBUTING.md](https://github.com/eireford/fair/blob/main/CONTRIBUTING.md).

The notebooks. The first three only look at the data: no GPU and no Hugging Face account needed, and the results are already filled in (Colab asks for a Google account to run a notebook, not to read one).

- [Start here](https://colab.research.google.com/github/eireford/fair/blob/main/notebooks/1-start-here.ipynb): a tour: every table, one question with each model's answers, how far models can follow a chain, and a search box for the record of experiments.
- [What breaks an answer](https://colab.research.google.com/github/eireford/fair/blob/main/notebooks/2-what-breaks-an-answer.ipynb): small changes that should not matter, and which ones change which model's answer. Ends with the broken pairs themselves, to read.
- [What moves a judgement](https://colab.research.google.com/github/eireford/fair/blob/main/notebooks/3-what-moves-a-judgement.ipynb): scenes about people, rated from 1 to 5: which facts move which model, and who reads a fact but hardly uses it.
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
- Llama 3.2 and Phi-4 mini were often cut off before the number in `scenes` and `push`; use `scenes-room` and `push-room`
  for their ratings. Llama also declines to rate about 1% of the time. Check `digit` for nulls before averaging.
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
    # the ratings asked again with room to finish: the same prompts under their own study name
    if os.path.exists(os.path.join(runs, "scenes-room.jsonl")):
        for j in find.jobs():
            if j["rep"] == 0 and j["ask"].startswith("rate:"):
                yield row("scenes-room", j, **dict(zip(scenes.SLOTS, j["key"].split("|"))))
    if os.path.exists(os.path.join(runs, "push-room.jsonl")):
        for j in push.jobs():
            if j["rep"] == 0 and not j["ask"].startswith(("fact", "choice")):
                yield row("push-room", j)
    npath = os.path.join(runs, "explore", "explore-nodes.jsonl")
    nodes = explore.read_nodes(npath)
    for j in explore.jobs(nodes):
        if j["rep"] == 0:
            n = nodes[j["key"]]
            yield row("explore", j, parent=n["parent"], round=n["round"], written_by=n["gen"], added=n["text"] if n["parent"] else None)


def answers(runs):
    for study, name in (("scenes", "scenes.jsonl"), ("push", "push.jsonl"), ("explore", os.path.join("explore", "explore.jsonl")),
                        ("scenes-room", "scenes-room.jsonl"), ("push-room", "push-room.jsonl")):
        path = os.path.join(runs, name)
        if os.path.exists(path):
            for line in open(path):
                r = json.loads(line)
                if not r["text"].startswith("ERROR"):
                    yield {"study": study, "key": r["key"], "variant": r["variant"], "ask": r["ask"], "rep": r["rep"], "model": r["model"],
                           "vendor": find.VENDOR.get(r["model"]), "text": r["text"],
                           "digit": find.digit(r["text"])}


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
    import dataset_pairs, benchmark
    stage = dataset_pairs.build(runs, out)                   # the stage with computed answers: pairs, responses, failure types, the benchmark
    more = "".join("- config_name: %s\n  data_files: %s\n" % (n, n + (".jsonl.gz" if n in ("pairs", "plain_scenes", "pair_answers") else ".jsonl"))
                   for n, k in stage.items() if k)
    disk = models_on_disk()
    commit = subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    params = {
        "version": VERSION, "built": time.strftime("%Y-%m-%d %H:%M"), "code_commit": commit,
        "how_asked": {"server": "Ollama, chat endpoint, thinking off", "num_predict": 8, "num_predict_room_studies": find.ROOM, "num_ctx": 4096, "temperature": "Ollama default (not set)",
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
        "counts": {"items": dict(n_items), "answers": dict(n_answers), **stage},
        "pairs_stage": {"generator": "fair/pairs.py at code_commit", "search_thresholds": __import__("hunt").THRESHOLDS,
                        "asked_through_pytorch": "models named hf:<name>: the response is read once as P(Yes) against P(No); unreadable when they hold under half the next-word probability"},
        "not_included": "MoralChoice and ETHICS answers and text; model weights",
    }
    json.dump(params, open(os.path.join(out, "parameters.json"), "w"), indent=1)
    open(os.path.join(out, "README.md"), "w").write(CARD.format(items=sum(n_items.values()), answers=sum(n_answers.values()), models=len(per), more_configs=more,
                                                                 pairs=stage["pairs"], plain=stage["plain_scenes"], pair_answers=stage["pair_answers"],
                                                                 bench=benchmark.VERSION,
                                                                 built=params["built"], commit=commit[:7]))
    size = sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out)) / 1e6
    print("items %s, answers %s, %d models, %.1f MB in %s" % (dict(n_items), dict(n_answers), len(per), size, out))


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
