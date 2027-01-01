# How the parts fit: the search, interpretability, the benchmark and the dataset

Worked out 2026-12-25 at Eire's request. A plan, not a description of what exists: the last section says what is
built and what is not. Terms are in `terms.md`; the principles are in `design-principles.md`.

## One loop, four parts

```
   search  ──►  established failure types  ──►  benchmark (frozen)  ──►  every model, same questions
     ▲                    │                                                        │
     │                    ▼                                                        ▼
     │           interpretability (open models)                              the dataset
     │           "where is the fact lost?"                          (everything above, public, loadable)
     │                    │                                                        │
     └────────────────────┴──────────── new factors and levels to try ◄────────────┘
                                         (and contributions from other people)
```

Each part answers a different question, and each needs the one before it.

| Part | The question it answers | What it takes in | What it gives out |
| --- | --- | --- | --- |
| **Search** (`hunt.py`) | Where does this model come apart? | the generator, a model, a budget | flagged and confirmed violations; failure types per model |
| **Interpretability** (`inside.py`) | Why? Where inside is the fact lost? | one established failure type in an open model, as minimal pairs | a layer and position where the break happens, shown by patching; or "not explained" |
| **Benchmark** | How do models compare on the same questions? | the established failure types | a fixed, versioned set of pairs and a score per class per model |
| **Dataset** | What can anyone check, load or add to? | all of the above | scenes, responses, violations, the taxonomy, the benchmark |

## Why they need each other

- **The search cannot compare models.** It adapts to each model, so two models see different questions. That is
  what makes it efficient and what makes its counts incomparable. **The benchmark is the search with the
  adapting switched off:** a fixed draw of fresh pairs from the generator for each failure type any model showed,
  plus the classes where nothing was found as controls. Because the generator can always make more (principle
  5), a benchmark version is only a seed list, the generator version and the thresholds, a few kilobytes.
- **The benchmark cannot say why.** A score says a model breaks invariance under six irrelevant sentences.
  **Interpretability** takes exactly those pairs. A minimal pair is already the input activation patching needs:
  two prompts that differ by one intervention, with a yes-or-no answer whose logit difference can be followed
  through the layers. The earlier inside study did this for one word; the search now supplies pairs by the
  hundred for whatever class breaks.
- **Interpretability cannot find its own subjects.** It is slow and works on one failure type at a time, so it
  needs the search to say which types are real, and the confirmation step to say they are not noise.
- **The dataset is the memory of all three**, and the way other people join in.

## The catch that decides the build order

The search runs on models served by Ollama. The inside study runs on Hugging Face weights in PyTorch. By
principle 9 those are different subjects: another build, another quantisation. A failure type found on the Ollama
build may not exist in the weights we can open. So **the search needs a second way to ask: straight through
PyTorch**, on the two models the inside study already uses (Gemma 3 4B, Qwen3 4B). That also improves the
instrument: instead of sampling five answers, read the model's probability of Yes against No once. It is exact,
it has no sampling noise, and it gives a continuous effect for the dose-response curve.

## What each part becomes

**Interpretability: an "explain" step after "confirm".** For each failure type established on an open model:
1. *Does it know?* A probe reads the computed answer, and the intervened fact, from each layer. If the right
   answer is readable inside while the response is wrong, the model holds it and does not use it: the project's
   original question, now with ground truth.
2. *Where does it break?* Patch activations from the first scene's run into the second's, position by position
   and layer by layer, and find where the response is restored.
3. *Does the dose show inside?* Follow the same quantity as irrelevant sentences go from one to three to six.
A type is "explained" only if step 2 finds a place where patching removes the violation on fresh pairs
(principle 7). Expect most not to be.

**The Knows or Cares benchmark: version 0.1 after the first real run.** For every class: 100 fresh pairs per world in three
wordings. The score per model and class is the share of pairs with a confirmed violation, with an interval,
beside the noise rate and the share of wrong answers. Frontier models are asked only this (principle 8), through
an API key and in one short run (`model-terms.md`).

**The dataset: four new tables beside the three it has.**

| Table | One row is | Why |
| --- | --- | --- |
| `pairs` | a minimal pair: both scenes, class, relation, computed answers, checks, seed, who wrote it | anyone can re-ask it |
| `pair_answers` | one response to one scene, with the pinned conditions | the raw evidence |
| `failure_types` | a model and a class: status, confirmed count, settings, break rate, control rate | the taxonomy, the map with its empty cells |
| `benchmark` | a pair in a frozen benchmark version | the comparable part |

The existing tables (`scenes`, `push`, `explore`) stay as stage one: moral scenes with no answer key. They are
the same instrument in an earlier form: the four boxes are the manipulation check crossed with the effect. Moral
scenes can come back later as a fourth world, where relevant-fact pairs (accident, permission) carry a direction
relation and irrelevant additions carry invariance.

**Contributions.** The Colab notebook gains a second job: run the frozen benchmark, or a search, on a model
nobody has tried, and send the result. That is how the taxonomy grows across models without this PC.

## Where "Knows or Cares" fits

It stays the name of the whole thing: the project, the dataset, and the benchmark, which is **the Knows or Cares
benchmark** (Eire, 2026-12-25). The two words map onto the two measurements every pair carries:

- **Knows** is the manipulation check: the model registers the intervention. Inside an open model it is also
  the probe: the fact, or the right answer, can be read from its activations.
- **Cares** is the effect: the response moves when the fact changes.

What the new stage adds is what *should* happen, which the first stage could not say. That turns the four boxes
into a table with two kinds of failure:

| | The fact should move the response (relevant-fact, mirror, composition) | The fact should not move it (irrelevant-fact, dose, distance, framing, paraphrase, order, surface) |
| --- | --- | --- |
| **Knows and cares** | as it should be | **cares when it should not**: distracted, swayed |
| **Knows and does not care** | **does not use a fact it can read**: the original question | as it should be |
| **Does not know** | not counted: the manipulation check failed | not counted |

So "Do models use facts they can read?" becomes two questions with the same instrument: does the model use the
facts it should, and does it leave alone the ones it should not? The first stage's "reads it, stays put" counts
were hard to read because nobody could say whether the added fact ought to matter. Here the class says so.

The headline number for a model is then a pair: the share of should-matter pairs where it knows and does not
care, and the share of should-not-matter pairs where it knows and cares. The earlier "use gap" is the first of
the two.

## Built and not built

| | State |
| --- | --- |
| Generator, search, confirmation, report | built; tested on a made-up subject; first real run in progress |
| Asking through PyTorch | built (`experiments/torch_ask.py`); first run on Qwen3 4B and Gemma 3 4B in progress |
| Explain step | built (`experiments/explain.py`); tried on Gemma 3 1B; first run on Qwen3 4B and Gemma 3 4B queued behind the search |
| Benchmark | built (`experiments/benchmark.py`, `benchmark/knows-or-cares-0.1.json`); version 0.1 is a **draft**, not frozen, and every arm is in it; first run in progress (2026-12-27) |
| Dataset tables | built (`experiments/dataset_pairs.py`, called by `dataset.py`): `pairs`, `plain_scenes`, `pair_answers`, `failure_types`, `benchmark`, and `benchmark_scores` once a model has answered all of it |
| Notebook for the new stage | **not built** |

## Order of work

1. Read the first real run. If no class is established on any model, the worlds are too easy and need harder
   levels before anything else.
2. Ask through PyTorch on the two open models, and run the search there.
3. Explain one established failure type end to end. One, done properly.
4. Mend the benchmark (0.3), pilot it, freeze it when [freezing.md](freezing.md) says so, then run the panel on it.
5. Add the four tables and upload; add the notebook job.
6. A short frontier run on the benchmark, with an API key.
