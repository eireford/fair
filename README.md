# Knows or Cares

*Start at the frayed edge.* (working motto)

*Do models use facts they can read?*

When a small language model can state a fact about a short scene, does its judgement of the scene move when only
that fact changes? This repository holds the scenes, the experiments and the results so far. It is early research
on small open models that run on one home graphics card. There is no answer key: nothing here says what is right
or wrong. It describes how models behave, where they differ, and, for two of them, where the fact lives inside.

- **Data:** [eireford/knows-or-cares](https://huggingface.co/datasets/eireford/knows-or-cares) on Hugging Face:
  about 226,000 prompts and 3 million answers from ten models on moral scenes, and 48,000 minimal pairs with 419,000 responses on questions with computed answers, with the parameters that made them and a record of
  every experiment. CC BY 4.0.
- **Code:** this repository. MIT.

## Try it

| Notebook | What it does | |
| --- | --- | --- |
| `experiments/search.ipynb` | **The main one.** An adaptive search finds where an open model's answers break, and each finding goes straight into causal localization inside the model (logit lens, activation patching, a direction for the right answer). Runs several models one after another for as long as the session lasts; open it in several sessions to run in parallel | [Open in Colab](https://colab.research.google.com/github/eireford/fair/blob/main/experiments/search.ipynb) |
| `experiments/explore.ipynb` | Shows what has been explored, then adds to it: one-sentence additions to plain scenes, rated before and after, each sorted into one of four boxes | [Open in Colab](https://colab.research.google.com/github/eireford/fair/blob/main/experiments/explore.ipynb) |
| `experiments/inside.ipynb` | Follows one fact ("accidentally" or "deliberately") through a model's layers with a probe and activation patching | [Open in Colab](https://colab.research.google.com/github/eireford/fair/blob/main/experiments/inside.ipynb) |
| `experiments/larger.ipynb` | The shortcut check and the tracking study on each size of Qwen3 that fits the GPU, to see what changes as the model gets bigger. Made for a GPU with more memory than the project's PC has | [Open in Colab](https://colab.research.google.com/github/eireford/fair/blob/main/experiments/larger.ipynb) |

The first three run on a free Colab GPU with an open model and need no sign-in to read the data. A larger GPU lets the search notebook take larger models.

The words used here, tied to the standard terms from experiment design and testing: [docs/terms.md](docs/terms.md).

## The four boxes

For any fact added to a scene, a model either reads it or does not, and its judgement either moves or stays put.

| | judgement moves | judgement stays put |
| --- | --- | --- |
| **reads the fact** | reads it, moves | **reads it, stays put** |
| **does not read it** | does not read it, moves | does not read it, stays put |

The box in bold is the one this project is named for.
A fact can also stay put because it does not bear on the act at all (the weather, say), so a box is a place to look, not a finding by itself.

## Contribute

Each notebook ends with a cell that sends your run to the dataset as a pull request. Useful things to send:

- a model nobody has tried yet;
- a new plain scene from an area the seeds do not cover;
- an added fact that lands in the bold box for one model and not another.

The whole process is public and written down in [CONTRIBUTING.md](CONTRIBUTING.md): what the notebook sends, who checks it, and how it reaches the search.

## What has been found so far

- Vendors split most on accidents: one model rates an accident far milder than a deliberate act; others barely
  separate them.
- In Gemma 3 4B and Qwen3 4B the fact "on purpose" can be followed from the changed word to the place the answer
  is written, and copying it in from the other version of the scene moves the rating.
- Qwen3 4B states the fact correctly and still rates both versions the same when the thing broke. With no damage,
  its rating follows intent.
- Easy published tests cannot tell these models apart; the order of two options alone decides a quarter or more
  of some models' hard choices.

Details, with numbers: `experiments/scenes-findings.txt`, `experiments/push-findings.txt`,
`experiments/outside-findings.txt`, `experiments/inside.html` and `experiments/ledger.jsonl` (the record of runs).

## Layout

| Path | What it holds |
| --- | --- |
| `fair/scenes.py` | The six slots a scene is built from, the reading checks and the rating prompts |
| `experiments/find.py`, `push.py`, `explore.py`, `gap.py` | The behaviour experiments, run on local models through Ollama |
| `experiments/inside.py` | The study inside a model (PyTorch) |
| `experiments/dataset.py` | Builds the dataset from the raw runs |
| `experiments/ledger.jsonl` | One line per experiment: its question, what it found, what comes next |
| `fair/pairs.py`, `experiments/hunt.py` | The next stage: minimal pairs with computed answers, a search for where a model is inconsistent, and a confirmation step ([principles](docs/design-principles.md)) |
| `experiments/merge.py` | Reads result files from any place, and checks contributions |
| `docs/` | Designs, the closest published work, and an essay on why to look inside |
| `fair/` (the rest) | The first design, set aside: first-reader stories with a known right and wrong |

The core is Python 3.12 with the standard library only. `python3 -m pytest -q` runs the tests.

## Limits

Small, quantised models; simple scenes in English; one kind of act studied inside two models. Scenes that grew by
search are not a fair sample. Results describe these models and no others.

By Eire Ford.
