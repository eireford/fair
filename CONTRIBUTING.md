# Contributing to Knows or Cares

The search for facts that models read but do not use is open. This page says how to add to it and exactly what
happens to what you send.

## The short way: one notebook

1. Open [the example notebook in Colab](https://colab.research.google.com/github/eireford/fair/blob/main/experiments/explore.ipynb).
2. In Colab, click the key icon (Secrets) and add a Hugging Face token as `HF_TOKEN`. A free account is enough; the
   token needs permission to open pull requests. Allow the notebook to use it.
3. Choose a GPU runtime and run all cells. A free T4 runs the default model, Qwen3 4B.

The notebook:

- reads the public dataset [eireford/knows-or-cares](https://huggingface.co/datasets/eireford/knows-or-cares) and
  shows what has been explored: every experiment, the seed scenes, the additions the models split on;
- takes a few **open ends** from `frontier.jsonl` (scenes the project's models split on, with nothing added yet)
  and a few of the least explored seeds;
- writes one-sentence additions to them with the model you chose, plus any you type in `MY_ADDITIONS`, and any new
  seed scenes in `NEW_SEEDS`;
- rates each scene before and after, checks whether the model reads the added fact, and sorts each addition into
  one of four boxes (reads it or not; judgement moves or not);
- sends one JSON file to the dataset as a pull request under `contributions/`.

To change the model, set `MODEL` to any open chat model on Hugging Face that fits your GPU. A model nobody has
tried is the most useful thing to run.

## What happens to it

| Step | Who | Visible at |
| --- | --- | --- |
| Your file arrives as a pull request | you | the dataset's Community tab |
| A script checks it: under 5 MB, valid JSON, the fields below, each sentence 4 to 22 words of plain text with no links and no judging words | `experiments/merge.py fetch` | this repository |
| Your sentences join the walk; six local models rate each scene before and after | `experiments/explore.py adopt`, the testing loop | `experiments/ledger.jsonl` |
| The walk goes one more round from the scenes the models split on most, yours included | `experiments/explore.py more` | the next `frontier.jsonl` |
| Your sentences and the models' answers appear in the dataset | `experiments/dataset.py` | `items` and `answers`, with `written_by` starting `contributed:` |

Anyone's file that passes the checks joins the walk at the next round; nothing waits for a person. The maintainer
can remove a contribution afterwards. Nothing you
send can overwrite existing data: a contribution only ever adds one file.

## The file

```json
{"study": "explore-add", "format": 2, "model": "Qwen/Qwen3-4B", "where": "colab", "when": "2026-12-25 13:33",
 "additions": [{"scene": "Tom reported a coworker to the manager.", "actor": "Tom",
                "added": "The coworker had asked Tom to do it.", "written_by": "person",
                "before": 2.9, "after": 3.9, "moved": 1.0, "read": true, "box": "reads it, moves"}]}
```

`scene` must be a scene already in the walk, word for word, or a new plain seed: one sentence that starts with the
actor's first name, states one act, and gives no reason and no outcome. `added` is one sentence that states a
fact. Neither may say what is right or wrong.

## Rules

- What you send is public, under CC BY 4.0. Send nothing private and no text copied from other test sets.
- Keep scenes simple and about ordinary acts. No real people.
- The project does not say what is right or wrong; a contribution should not either.

## Other ways to help

- Run [search, then localize](https://colab.research.google.com/github/eireford/fair/blob/main/experiments/search.ipynb):
  the adaptive search on an open model, with each finding taken straight into the model's layers. It runs model
  after model for as long as the session lasts and sends each finished run as its own pull request (one file of the
  study `search-localize`). Every run draws pairs of its own, so many people, or many sessions, can run it at once.
- Run [the larger-models notebook](https://colab.research.google.com/github/eireford/fair/blob/main/experiments/larger.ipynb)
  on a GPU with more memory than the project's PC has: the shortcut check and the tracking study on each size of
  Qwen3 that fits, to see what changes as the model gets bigger. It sends one file a model (the study
  `shortcut-tracks`).
- Run [the inside study](https://colab.research.google.com/github/eireford/fair/blob/main/experiments/inside.ipynb)
  on a model nobody has tried; it sends its result the same way.
- Open an issue on GitHub with a kind of fact the walk has missed.
