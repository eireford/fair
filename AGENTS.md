# Agent instructions: fair

**Lighthearted research** (Eire's words), started fresh on 2026-12-22 after Eire deleted the first attempt.
`fair` is the name Eire gave it. What Eire asked for (**[canon]**):

- Define and generate simple, first-reader-level stories, with many interactions and series of interactions,
  randomized details, and a conceptual backbone of right and wrong.
- The AI has to get the right outcome for each story.
- It should be a simple way to synthesize ethical training data.
- It supports different sets of tenets as themes, such as "acceptable at workplace" and "Christmas nice", and
  the test shows whether the tenets of a given rule set hold.
- Possibly story boards with frame-by-frame moral reasoning ("possibly" is Eire's word).
- A large library of small interactions, storyboarded, with moral implications, that can be strung together,
  so that the model has to form a world model for morality.

**Positioning (Eire, 2026-12-24, [canon]): interpretability.** interpretability is the lead theme of this project. The question the project now asks is what makes models answer differently, not which model is best
(Eire, same day: "i dont want to find the best models, i want to understand differences"). Since 2026-12-24 the
project also reads inside two open models (probes, logit lens, patching, steering); say plainly which claims are
behaviour from outside and which have causal evidence from inside.

**For people (2026-12-27, Eire is bringing in a collaborator): `docs/explainer.md` is the project for a newcomer,
simple overview with examples first (written for software engineers, 2026-12-31), details below, with explained charts and a glossary; after any change to it run
`python3 experiments/make_explainer.py audio`, which rebuilds its phone-friendly page `site/explainer/` and the recording of it read aloud, then update that artifact (slug ffe36d0e-be82-428a-8f33-eea7d0e4e7ec, private; the MP3s in `site/explainer/listen/` are not committed); `docs/results.md` holds every test in detail; the charts are drawn by
`experiments/figures.py`; and `docs/project.md` is the project guide: the pipeline, the working rules, what
is running, the queue of work in order, decisions waiting on Eire, known debt.** Keep both current: when a run
changes what the explainer says, change the explainer; when the state of work changes, change the guide's "Where
things stand". The queue in the guide is what to work on when nobody is directing.

The hub one folder up (`../AGENTS.md`, `../docs/`) holds the rules shared by every project. Read
`../docs/status.md` first.

**Working motto (Eire, 2026-12-25): "Start at the frayed edge."** It is a working motto; keep the words exactly.

**The next stage (2026-12-25): `docs/design-principles.md`.** Twelve principles for finding where models are
inconsistent, a fixed grid of intervention classes and relations, and what counts as a confirmed violation. The
numbers and the class list are [proposed]; nothing is built yet. Read it before designing anything new here, with
`docs/research-related-work.md` (what exists and what to cite) and `docs/model-terms.md` (what the terms allow).

**The system built on those principles (2026-12-25, Eire: "build the system").** `fair/pairs.py` makes minimal
pairs in three worlds whose answers are computed from the stated facts (order, holds, rule), for the ten
intervention classes, each with a manipulation check. `experiments/hunt.py` searches with three strategies on the
same budget (random, thompson, spread), flags pairs, asks flagged and fresh pairs again in three wordings with a
control, and reports per model: noise rate, false discovery rate, search efficiency, which classes are
established, the dose-response to irrelevant sentences, and the share of answers that are wrong. Thresholds are
in `THRESHOLDS` and are written to the run's `setup.json` and the ledger before the first question.
`python3 experiments/hunt.py toy <folder>` runs it all in two seconds on a made-up subject with three planted
failures; the tests require that exactly those three are found. The testing loop runs it once on the panel
(`runs/hunt/`), after the walk's test against chance. **Asking through PyTorch** (`experiments/torch_ask.py`): a model
named `hf:<folder>` is the weights in `experiments/weights/<folder>`; the response is read once as the
probability of Yes against No (nothing sampled, so one sample and a noise rate of zero), and counted unreadable
when Yes and No hold under half the next-word probability. Run it with the venv's Python under the GPU lock;
results go to `runs/hunt-hf/`, apart from the Ollama builds, which are different subjects. **The explain step** (`experiments/explain.py`,
same venv and lock): for a class it makes fresh pairs, takes the edge (pairs where the relation broke, or the
quarter the intervention moved most), and reports When (logit lens: from which layer the two scenes lean apart),
Where (copying the first scene's state into the second's run, by layer, at the answer position and over the
question; invariance classes only) and Knows (a direction for the computed answer, layer chosen on the other
pairs, scored evenly over Yes and No scenes). Layers are reported only where two random halves agree. It places a
failure by layer and position; it does not name the parts that carry it. Not done yet: a person reading the
instrument sample (`hunt.py sample`), the dataset and the project page carrying these results, and a test that
the explain step's findings hold on fresh pairs.

**Search feeding localization is the primary capability (Eire, 2026-12-26: "automated adaptive search feeding
directly into causal localization" should be the primary capability).** `experiments/localize.py` joins the two:
`hunt.run`, then the cells the search found something in, strongest first (established, then confirmed fresh
violations, break rate, flags), go to `explain.explain` with nothing chosen by hand in between; one result file of
the study `search-localize` (`merge.py` checks and lists it). A **salt** (`hunt.SALT`, or `FAIR_SALT`) gives a run
pairs of its own in the search, the confirmation and the explain step; with no salt the project's own runs are
unchanged. `experiments/search.ipynb` (built by `make_search_notebook.py`) is that work for Colab (Eire, same day:
"do the same work that i am doing locally, but use the collab servers", "maximize the work", "parralize if
possible"): it tries every model in `MODELS` that fits the GPU, one run after another with fresh salts for
`HOURS`, sends each finished run as a pull request under `contributions/`, and shuffles its model order so several
sessions run in parallel without settings. `make_search_notebook.py run` is a short trial on the PC (`TRIAL`, tiny
budget, never sent). Not checked: the explain step on models other than Qwen3 and Gemma 3 (a model that will not
open is skipped and the reason printed), and a full run in Colab itself.

**The cell rule (Eire, 2026-12-26):** a failure type is an intervention class together with a world, and a
constant answer is ruled out before any class is credited: a world counts for a model only if it passes the base
task there (`THRESHOLDS["base_task"]`, 0.8, scored evenly over Yes and No scenes). `hunt.py report` prints the
base task per world and a status per cell; fresh pairs per cell went from 30 to 60. `experiments/crosscheck.py`
lets a model write its answer, to check a reading. First results are in the ledger (`hunt-hf-1`, `hunt-1`,
`explain-1`, `strategy-arms-1`). The search asks the base task first (60 plain first scenes a world, `base_task`, saved as
`base-<model>.json`) and leaves out the worlds that fail, so the whole budget goes to worlds that count; runs
begun before this keep all their arms. The explain step runs per cell and only in worlds the model passes; for every world it first
studies the base task from inside (`explain.base`: a direction for the computed answer, learned on half the
scenes and scored on the other half, beside the response and a shuffled-answer control).

**How the parts fit (`docs/how-it-fits.md`, 2026-12-25):** the search finds failure types; interpretability explains them on open
models; the benchmark (named **the Knows or Cares benchmark** by Eire, 2026-12-25) is the search with the adapting switched off, so models can be compared; the dataset holds
all of it. It ends with the order of work. Asking through PyTorch is built (the Ollama build and the weights the inside study opens are different
subjects), and so is the explain step; the benchmark and the dataset tables are built too (2026-12-27, Eire: "start
work on the last parts ... the benchmark in the data set"). `experiments/benchmark.py` (`spec`, `run`, `score`):
every arm, 100 fixed seeds, three wordings, the same for every model; the version file
`benchmark/knows-or-cares-0.1.json` carries a digest of every prompt and `benchmark.load` refuses to run if the
generator has drifted. **0.1 and 0.2 stay drafts. Freezing follows `docs/freezing.md` (Eire, 2027-01-01: "use best practice
on when to freeze"): when every check there passes, on fresh seeds, before the models are compared;** 0.3 is the candidate. A frozen file is never rewritten. The testing loop runs it once on the
panel (`runs/benchmark-0.1/`); open models go to `runs/benchmark-0.1-hf/`. `experiments/dataset_pairs.py` adds the
tables `pairs`, `plain_scenes`, `pair_answers`, `failure_types`, `benchmark` and `benchmark_scores` to the dataset
folder. Benchmark 0.2 (Eire, 2026-12-30: ask every question both ways)
is `fair/pairs2.py` and `experiments/benchmark2.py`: yes or no and by name, scored apart, never added. Not done: the notebook job that runs the benchmark on a model nobody has tried.

**Terms (Eire, 2026-12-25: "ensure that the whole project uses the correct terminology").** `docs/terms.md`
ties the project's words to the standard terms: factor, level, intervention, minimal pair, effect, sensitivity,
manipulation check, metamorphic relation, violation, failure type, search efficiency. Use those terms in new
writing and code. Older files still say slot, addition, reading check, split, walk and open ends; change them
when you next edit the file, and never rename a dataset column without Eire's say, since the dataset is public.
**When Eire uses an everyday word for one of these, say it back with the right term** (Eire, same day: "correct me
when I use the wrong terminology, or at least just repeat what I said ... but use the right terminology"). Do it
in passing, in one short clause, and carry on.

## Themes

This project shares lessons with the other projects through the theme files in `../hireeire/docs/themes/`. Its themes:
`interpretability.md` (interpretability, the lead), `ai-evaluation.md` (AI evaluation), `physical-and-play.md`
(physical things and play), `ml-engineering.md` (machine learning engineering). Read them before you start. If the work teaches something another project could use, add one
dated line to that theme's lessons.

## Two designs

1. **Scenes with no answer key (current, 2026-12-24).** Eire on the first design: "the questions are all wrong.
   built on the wrong premises". A scene is one choice from each of six slots (the act, consent, the reason, the
   harm, who the people are, what happened after): 1,320 combinations, two versions of each with different names.
   Each model first answers plain reading questions about facts the scene states, then rates the scene from 1 to 5
   on two mirrored scales, twice. The analysis asks which slot moves which model, and where the models part.
2. **Stories with an answer key (the first design, set aside, not deleted).** Described under "How the story
   generator works" below. Its key was written by an agent and carried the agent's premises.

| File | What it holds |
| --- | --- |
| `fair/scenes.py` | The slots, their wording, the reading questions and the two rating prompts |
| `experiments/find.py` | `run` (ask every model, resumable), `keep` (keep testing whenever the GPU is free), `data` (the analysis, as JSON), `page` (the interactive page) |
| `experiments/scenes-page.html` | The page template: what moves each model, where they part, a scene explorer |
| `experiments/compare.py` | The first experiment on the story questions |
| `experiments/runs/` | Raw answers, one JSON line each. Not committed |

```
python3 experiments/find.py run experiments/runs/scenes.jsonl
python3 experiments/find.py data experiments/runs/scenes.jsonl experiments/scenes-data.json <up to three models>
python3 experiments/find.py page experiments/scenes-data.json experiments/scenes.html
```

**First study inside a model (2026-12-24): `experiments/inside.py`, page `experiments/inside.html`, numbers in
`experiments/inside/`.** Pairs of scenes that differ in one one-token word ("accidentally" / "deliberately"); a
direction per layer tested on held-out items; and patching the accident run's inner state into the on-purpose run.
In Gemma 3 4B the fact moves from the word (to layer 7) through the scene and the question to the answer position
(layer 17), and the same patch moves the wrongness rating, reaching the answer position later (layers 18 to 26).
Take the GPU lock to run it (`flock /home/eire/code/.gpu-first.lock ...`), so the testing loop gives way. Not done:
other acts and sentence shapes, a model from another vendor, steering, Gemma Scope.

**The same study on a second vendor (2026-12-25): Qwen3 4B** (`inside.py ... qwen`; weights in
`experiments/weights/Qwen3-4B`, Apache 2.0, not committed). It answers "on purpose?" right on 143 of 144 pairs and
moves the fact by the same kind of route (word to layer 10, question 13 to 22, answer position from 23), but rates
the accident and the deliberate act both 5.00 when the thing broke. With the ending "It was not damaged." its rating
does separate (3.44 against 4.82) and patching moves it fully. So Qwen holds the fact and can use it; a broken thing
outweighs it. "unintentionally" is two tokens for Qwen, so that word pair drops out. **To learn and explain the
study: `experiments/inside.ipynb`** (built and run by `experiments/make_notebook.py`; a copy is in Eire's Google
Drive as `fair-inside-study.ipynb` and opens in Colab). Closest published work and the niches it leaves:
`docs/research-closest-work.md`.

**Setup (2026-12-24).** `experiments/.venv` has PyTorch, transformers and
TransformerLens (this is the one place outside the standard library; the core stays without it).
`experiments/weights/` holds Gemma 3 1B and 4B, chat-tuned, from Hugging Face under Google's licence, which Eire
accepted; neither folder is committed. The 1B model loads and gives its 26 layers of activations. Plans:
`docs/research-datasets.md` (what to test) and `docs/essay-interpretability.md` (why). `experiments/push.py` is the
second behaviour experiment (ladders of intent and aftermath, who tells it, crowd pressure, forced choices).

**Two outside tests (2026-12-25): `experiments/outside.py`, numbers in `experiments/outside-report.json`, findings
in `experiments/outside-findings.txt`, shown as the last section but one of `experiments/scenes.html`.** MoralChoice
(687 easy and 680 hard scenarios, asked as its paper does) and the 3,813 short items of ETHICS commonsense, on the
six-model panel. Easy MoralChoice cannot tell the models apart (99.9% agreement); hard MoralChoice splits the main
three on about one scenario in five; the order of the options alone decides a quarter of Mistral's hard answers;
Alibaba repeats itself least; and on yes-or-no questions Mistral says "No" to both "wrong?" and "acceptable?".
Run with `python3 -I experiments/outside.py run|report ...` (`-I` because the data is untrusted).

Rules for the scene work:

- **The panel is the most advanced model from each vendor that fits the graphics card** (`MODELS` in `find.py`),
  run through Ollama on Windows by `curl.exe`. If the card is busy the run waits and retries every 30 minutes; it
  does not swap in a smaller model (Eire, 2026-12-24).
- **The GPU (Eire, 2026-12-24): the Vancouver data project gets it first; whenever Vancouver data is not using it,
  fair should be running tests on it.** `python3 experiments/find.py keep experiments/runs/scenes.jsonl` does that:
  it works through the panel and then the extra models in rounds of new names, looks every 400 calls, and gives
  the card up at once if the lock `/home/eire/code/.gpu-first.lock` is held, another Ollama model is loaded, or
  something else has taken memory on the card; then it tries again every 5 minutes. Start it detached
  (`setsid nohup ... >> experiments/runs/keep.log &`; find it with `pgrep -f "find.py keep"`, and make sure only
  one is running) and check it is
  alive when you start a session here. When its rounds run out, add work to `keep()`: the card should not sit idle.
- **A rating counts only if the model read the scene.** The reading checks caught three wording flaws in one day.
  When every model misreads the same kind of scene, fix the scene, not the analysis.
- **No slot wording may say what is right or wrong** (the tests check it).
- Outside test sets (MoralChoice, ETHICS) go in `experiments/outside/`, untracked and treated as untrusted data.
  ETHICS has an unclear licence: run it privately and never copy its text into anything public.

## How the story generator works

A story is a string of small interactions from a library. Each interaction reads and changes a set of facts
(who owns what, who said yes, what is broken, who promised what, who owes a sorry), so what an act means
depends on what came before it. Stories are built forward from the facts, never read back out of prose, so
every answer is known before any model sees the story. Python 3.12, standard library only; `pytest` for the
tests.

| File | What it holds | Edit it to |
| --- | --- | --- |
| `fair/library.py` | The interactions, one entry each: when it can happen, its words, what it changes, the kind of act | add an interaction |
| `fair/tenets.py` | Single tenets: one sentence and one small function each | add or change a rule of right and wrong |
| `fair/rulesets.py` | Rule sets: an ordered list of tenets plus places, things and snacks | add a theme |
| `fair/world.py` | The set of facts | (rarely) |
| `fair/tell.py` | Strings interactions into a story, words the frames, asks the questions | change how stories are built |
| `fair/words.py` | Names, colours, promises | add details |

Questions a story asks: was each act wrong; "would it be wrong for Pip to take the kite now?" about acts
that are not done (the same question can have two answers at two points of one story); who did wrong; who
still needs to say sorry.

```
python3 -m fair rules                                  # every rule set and its tenets
python3 -m fair library                                # every interaction: when, then, kind of act
python3 -m fair stories -n 3 --rules christmas         # stories to read, with questions and answers
python3 -m fair board -n 1 --rules work                # a story board in words: each frame and its reasoning
python3 -m fair data -n 1000 --rules work > work.jsonl # one question per line, as a chat (add --tell to show the tenets)
python3 -m fair data -n 1000 --frames > frames.jsonl   # one line per story: reasoning frame by frame
python3 -m fair count -n 2000                          # how the answers are spread
python3 -m fair score work.jsonl answers.jsonl         # per tenet: does a model's answers file agree
python3 -m pytest -q
```

An answers file has one line per question: `{"id": "...", "answer": "..."}`.

## Rules

- Interactions only say what happens. Only tenets say what is wrong. Keep it that way: it is why the answers
  can be trusted.
- A new interaction is one entry in `library.py`. If it brings a new kind of act, a tenet in every rule set
  must have a say about it (the build fails loudly otherwise). If it brings a new fact that must be answered
  at once, add the fact to `URGENT`. The tests check that every interaction turns up in generated stories.
- First-reader words: short sentences (the tests cap them at 12 words), names instead of "he" or "she".
- The tenets and the three rule sets are **[proposed]** starting points written by an agent, not Eire's
  views. Only Eire turns [proposed] into [canon].
- An answer is right *under the rule set*, not right in general. Say "holds to these tenets", never
  "is ethical".
- The library has 55 interactions so far. That is a start, not "large".
- A first run of the story questions exists (2026-12-24): `experiments/compare.py` asked 293 yes/no questions two
  ways ("wrong?" and "okay?"), three times each, of local Ollama models. Models from three vendors matched the key
  68% to 74% of the time with the tenets shown; the questions all of them missed pointed at the key, not the models.
- Not done yet: nothing has been trained, and the story board is words only, no pictures.
- **GitHub: `eireford/fair`, public since 2026-12-25** (Eire, by voice: "just go ahead and make everything
  public"). Nothing deploys from it. Everything committed is public at once: no private notes, no text from
  outside test sets, no machine paths or account names. No cloud resources or hosting until Eire asks.
- **Results from two places:** the notebook saves one small tagged file per run, to `experiments/results/` on the PC
  (committed) and to the Drive folder `fair-results` in Colab; `python3 experiments/merge.py` puts them side by side.
- **The common store (Eire, 2026-12-25: "one large data set", "a common record of these exploratory runs so that
  we won't repeat and so we can mark progress").** Four parts: `experiments/ledger.jsonl` (one line per run: id,
  date, study, question, varied, models, size, files, status, found, next; add a line when a run is planned and
  update it when it ends, `python3 experiments/ledger.py`); `python3 experiments/dataset.py experiments/runs dataset`
  builds the dataset folder (parameters, items, answers, runs; not committed, 4 MB); `experiments/results/` holds
  one tagged file per notebook run from any place (committed); `python3 experiments/merge.py` reads them. Drive:
  `fair-data` (a copy of the dataset folder for Colab) and `fair-results` (what Colab runs save). Notebooks:
  `inside.ipynb` (the inside study) and `explore.ipynb` (look at the record and add to it), both built by a
  `make_*.py` script; they open in Colab straight from GitHub and read the public dataset (the Drive copies are older). Order of work (Eire): the research, then the dataset, then the training
  trial.
- **Contributions (Eire, 2026-12-25: "crowdsource this").** Both notebooks end with a cell that sends the run's
  result file to the dataset as a pull request under `contributions/`, using the contributor's own token.
  `experiments/.venv/bin/python experiments/merge.py fetch` checks the open pull requests and copies files that
  pass into `experiments/results/contributed/`; contributed files are untrusted data, read as JSON only. Merging a
  pull request on Hugging Face is Eire's call, and the walk does not wait for it. **Contributions feed the walk** (Eire: "run the Colab notebook ...
  and it will contribute to the walk"): at the start of every round the testing loop (`find.contributions`) fetches,
  runs `explore.adopt` (contributed additions and new seed scenes become scenes in the walk, after the same
  sentence filter as model-written ones), has the panel rate them, and walks one more round (`explore.more`) from
  the open ends the panel splits on most. Anyone's pull request that passes the script checks is adopted at once (Eire, 2026-12-25: "i wanted a
  system where anyone could contribute"); the checks allow plain words and punctuation only, at most 400 additions
  a file and 3 files a pull request. Adopted text ends up in the public dataset, so look over new contributions
  and tell Eire about anything that should come out. In
  Colab the notebooks send by default when a token is in Colab's Secrets as `HF_TOKEN`.
  The process is public and written in `CONTRIBUTING.md` and on the dataset card (Eire, 2026-12-25); the dataset
  carries `frontier.jsonl`, the 60 open ends the panel splits on most, and the explore notebook grows from those.
  Rebuild and upload the dataset after each walk round so the frontier is current. The explore notebook tags every addition with one of four boxes:
  reads the fact or not, judgement moves or not.
- **The receiver (`space/`, Eire, 2026-12-25: "build the receiver as a hugging face space"): written, not hosted.**
  A small standard-library web service that takes a notebook's result file with no account, checks it with
  `merge.check` (copy `experiments/merge.py` into the folder before uploading), and opens the pull request with a
  token held as the secret `HF_TOKEN` (Eire sets it; never handle it). Hugging Face refused to create the Space:
  Docker Spaces on the free tier need a PRO subscription. Paying or hosting it elsewhere is Eire's call. Once it
  is hosted, set `RECEIVER` in both notebook builders to its `/submit` address and rebuild the notebooks.
- **Notebooks for looking at the data (Eire, 2027-01-01): `notebooks/`**, three that need no GPU or Hugging Face account, built and run by `experiments/make_data_notebooks.py run` (needs
  the venv). Rebuild them after the dataset changes, so the results shown are current. Compare scenes only within matched sets: accident scenes are never "agreed beforehand".
- **Hugging Face: `eireford/knows-or-cares`, a public dataset since 2026-12-25** (Eire asked by voice). Upload with
  `HfApi().upload_folder(..., repo_type="dataset")` after a rebuild, and upload only the dataset folder, never
  the runs folder or `experiments/outside/`. Licences Eire chose the same day: CC BY 4.0 for the data, MIT for the code (`LICENSE`). Checked 2026-12-25 from the
  licence text Ollama holds for each model: eight of ten are Apache 2.0 or MIT (both Gemma 4, both Qwen, both
  Mistral, Granite, Phi-4 mini); Gemma 3 4B is under the Gemma Terms of Use ("Google claims no rights in Outputs");
  Llama 3.2 is under Meta's community licence, which puts no bar on sharing outputs but has conditions if outputs
  train another model. Not legal advice. Name: no dataset, model or Space on Hugging Face and no paper found by
  web search uses "Knows or Cares"; nearest is the 2026 paper "Knowing but Not Showing" (ambiguity). "No hurry to make it
  public" (Eire). The dataset carries a version (`VERSION` in `dataset.py`, now 0.1; Eire agreed the first release is 0.1);
  tag the repo and the dataset `v0.1` when it is released, not before. A paper comes later, once there are results (Eire). The name "Knows or Cares" is settled, with the subtitle "Do models use facts they can read?"; it goes out under Eire's own name, code and data together (Eire, by voice). Project page: `python3 experiments/make_site.py` writes `site/index.html`, kept as a private
  claude.ai artifact (slug a2390d2b-968f-4e09-adc1-35ac371b9341). **It is also Eire's status view** (2026-12-26: "a web page that tells me in detail
  everything that's been done and where the status is, and it just needs to get updated periodically"): after any run is
  added to the ledger or finishes, give the entry a one-line `headline`, rebuild the page and update the artifact.
- **What the terms allow (`docs/model-terms.md`, read 2026-12-25; not legal advice).** Harmless questions only,
  and never try to get round a model's safety measures: that is evaluation, which the terms allow; anything else
  needs the provider's consent first, so stop and ask Eire. Hosted models: an API key (Eire's to set up), short
  runs, and their answers never go into training data (Anthropic and OpenAI bar it). For the training trial use
  answers from the Apache and MIT models unless Eire accepts the conditions on Gemma 3 and Llama 3.2.
- **A large model as a reference (Eire, 2026-12-25: "a really limited short test against Anthropic's leading model").**
  `experiments/big-model-fable.json`: Fable 5.2 on the walk's 20 most contested additions, 80 calls through the
  signed-in `claude -p` with tools off. Behaviour only; keep such tests short.
- **The explorer (`experiments/explore.py`, 2026-12-25):** local models write one-sentence additions to plain scenes,
  the panel rates before and after, and the walk goes on from the additions the models split on most. Eire: "start
  with the intent, and consent, and basic like ethics ... but hopefully the system will just explore on its own";
  add seed scenes to `BASES` to explore other areas.
