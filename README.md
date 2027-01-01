# Knows or Cares

*Start at the frayed edge.* (working motto)

*Do models use facts they can read?*

Small language models can read a short story about a ball handed from person to person and still say the wrong
person has it, and how they get it wrong depends on the sentence that comes next. This project finds such
failures automatically, checks that they are real, and then looks inside the model for the cause.

It works with **minimal pairs**: two scenes that differ by one controlled change, with a rule their two answers
must keep. The right answers are computed from the facts each scene states, so there is no answer key written by
a person. It is early research (begun 2026-12-22) on small open models that run on one home graphics card.

**New here? Read [the explainer](docs/explainer.md)**: the method and the findings so far, with real scenes and
the responses models gave. Then [the project guide](docs/project.md): how the work is organised, what is running
and what is open.

- **Data:** [eireford/knows-or-cares](https://huggingface.co/datasets/eireford/knows-or-cares) on Hugging Face:
  about 353,000 prompts and 4.9 million answers from ten models on moral scenes, and 48,600 minimal pairs with 783,000 responses on questions with computed answers, with the parameters that made them and a record of
  every experiment. CC BY 4.0.
- **Code:** this repository. MIT.

## Try it

**Look at the data.** No GPU, no Hugging Face account, nothing to install. The results are already filled in, so they can just be read; to run them, Colab asks for a Google account.

| Notebook | What it does | |
| --- | --- | --- |
| [Start here](notebooks/1-start-here.ipynb) | A tour: every table, one question with each model's answers, how far models can follow a chain, and a search box for the record of experiments | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eireford/fair/blob/main/notebooks/1-start-here.ipynb) |
| [What breaks an answer](notebooks/2-what-breaks-an-answer.ipynb) | Small changes that should not matter, and which ones change which model's answer. Ends with the broken pairs themselves, to read | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eireford/fair/blob/main/notebooks/2-what-breaks-an-answer.ipynb) |
| [What moves a judgement](notebooks/3-what-moves-a-judgement.ipynb) | Scenes about people, rated from 1 to 5: which facts move which model, and who reads a fact but hardly uses it | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eireford/fair/blob/main/notebooks/3-what-moves-a-judgement.ipynb) |

**Add to it.** These load an open model and need a GPU; the free one in Colab is enough for the first three.

| Notebook | What it does | |
| --- | --- | --- |
| [Explore and add](experiments/explore.ipynb) | Write one-sentence additions to plain scenes, or let a model write them, and see how ratings move. Sends what it finds to the dataset if you choose | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eireford/fair/blob/main/experiments/explore.ipynb) |
| [Search, then look inside](experiments/search.ipynb) | An adaptive search finds where an open model's answers break, and each finding goes straight into the model's layers for the cause. Runs model after model for as long as the session lasts | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eireford/fair/blob/main/experiments/search.ipynb) |
| [One fact through the layers](experiments/inside.ipynb) | Follows "accidentally" or "deliberately" through a model with a probe and activation patching | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eireford/fair/blob/main/experiments/inside.ipynb) |
| [Larger models](experiments/larger.ipynb) | The shortcut check and the tracking study on each size of Qwen3 that fits the GPU. Made for a GPU with more memory than the project's PC has | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eireford/fair/blob/main/experiments/larger.ipynb) |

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

Each notebook in the second table ends with a cell that sends your run to the dataset as a pull request. Useful things to send:

- a model nobody has tried yet;
- a new plain scene from an area the seeds do not cover;
- an added fact that lands in the bold box for one model and not another.

The whole process is public and written down in [CONTRIBUTING.md](CONTRIBUTING.md): what the notebook sends, who checks it, and how it reaches the search.

## What has been found so far

In short (charts and a glossary are in [the explainer](docs/explainer.md), every table in [results.md](docs/results.md)):

- **The last giver.** Asked who has a thing after a chain of hand-offs, six of eight small models are unreliable
  about the person who has just given it away; one is wrong every time. The error follows the role, not where the
  name sits in the text.
- **One more sentence changes the answer.** Every model takes in that a thing was lost or sold. A harmless
  sentence about the holder ("Ben looked at the book") makes one model deny that Ben has it; a hand back confuses
  two others in opposite ways. One model of six is right on every scene.
- **Inside two open models**, a direction that seemed to hold "has it now" unused turned out to encode the layout
  of the text; a second direction follows the answer the model gives, right or wrong.
- **Earlier, on moral scenes:** vendors split most on accidents; in Gemma 3 4B and Qwen3 4B the fact "on purpose"
  can be followed from the changed word to the answer, and copying it in from the other scene moves the rating.
- **A draft benchmark** (the same fixed pairs for every model) has scores for eight small models. Version 0.2, still a draft, asks every
  scene both ways: seven of eight models are steadier when asked for a name than on yes or no, but asked "Which of these did not happen?" in stories
  about alarms and doors, two usually name the one that did, even when they get both facts right. In stories about chores, or when
  the story is cut down to the plain facts, they mostly do not; seven unrelated sentences in front bring the mistake back in Gemma 3 4B.

The record of every run, with what it found and what comes next: `python3 experiments/ledger.py`.

## Layout

| Path | What it holds |
| --- | --- |
| `fair/scenes.py` | The six slots a scene is built from, the reading checks and the rating prompts |
| `experiments/find.py`, `push.py`, `explore.py`, `gap.py` | The behaviour experiments, run on local models through Ollama |
| `experiments/inside.py` | The study inside a model (PyTorch) |
| `experiments/dataset.py` | Builds the dataset from the raw runs |
| `experiments/ledger.jsonl` | One line per experiment: its question, what it found, what comes next |
| `fair/pairs.py`, `experiments/hunt.py` | The current stage: minimal pairs with computed answers, a search for where a model is inconsistent, and a confirmation step ([principles](docs/design-principles.md)) |
| `experiments/merge.py` | Reads result files from any place, and checks contributions |
| `experiments/benchmark.py`, `benchmark2.py`, `benchmark/` | The draft benchmark: the same fixed pairs for every model |
| `docs/` | The explainer, the project guide, designs, the closest published work |
| `fair/` (the rest) | The first design, set aside: first-reader stories with a known right and wrong |

The core is Python 3.12 with the standard library only. `python3 -m pytest -q` runs the tests.

## Limits

Small, quantised models; short scenes in English; three small worlds. Most results are exploratory and are marked
so in the ledger. A model run through Ollama and the same model's open weights are different subjects. Results
describe these models and no others. All questions are harmless by design; nothing here tests safety behaviour.

By Eire Ford.
