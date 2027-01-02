# Project guide: how Knows or Cares is organised, and what is open

For a new collaborator. Read [explainer.md](explainer.md) first for what the project measures and what it has
found; this page is how the work is done, where things are, and what to pick up. Kept current by whoever changes
the state of the work. An AI coding agent checks on the runs every few hours, records what finished and starts
the next item in the queue below; its instructions are in `../AGENTS.md`. Last updated 2027-01-01.

## Start here (ten minutes, no GPU)

```
git clone https://github.com/eireford/fair && cd fair
python3 -m pytest -q                         # 67 tests; Python 3.12, standard library only, plus pytest
python3 experiments/hunt.py toy /tmp/toy     # the whole search on a made-up subject with three planted failures
python3 experiments/ledger.py                # every run so far: question, status, what was found, what is next
python3 - <<'E'                              # look at one minimal pair
from fair import pairs
p = pairs.make("holds", "relevant-fact", 7)
print(p["relation"]); [print(s["prompt"], "->", s["answer"], "\n") for s in p["scenes"]]
E
```

The core (`fair/`, and everything the tests touch) has no dependencies. Running real models needs one of:

- **Ollama** with the panel models (`MODELS` in `experiments/find.py`), for behaviour runs; or
- **PyTorch** (`experiments/.venv`: torch, transformers) and open weights in `experiments/weights/<folder>`, for
  runs named `hf:<folder>` and for everything that reads inside a model; or
- **Colab**: the notebooks in `experiments/*.ipynb` open from GitHub and need nothing local.

## The pipeline, in the order the data flows

| Step | File | What it does |
| --- | --- | --- |
| Generate | `fair/pairs.py` | Minimal pairs in three worlds, ten intervention classes, each with a computed answer, a relation and a manipulation check. Deterministic in (world, class, seed, wording, level). |
| Ask | `experiments/find.py` (Ollama), `experiments/torch_ask.py` (PyTorch) | One JSON line per response, append-only, resumable. PyTorch reads P(Yes) against P(No) once. |
| Search | `experiments/hunt.py` | Base task per world, adaptive search (three strategies), confirmation on fresh pairs with a control, report per cell. `THRESHOLDS` holds every number. |
| Sweeps | `experiments/depth.py`, `shortcut.py`, `having.py` | Fixed designs that follow up one finding (chain length; name position against role; one more sentence). |
| Inside | `experiments/explain.py`, `tracks.py`, `steer.py`, `inside.py` | Probes, logit lens, patching and steering on open weights. |
| Search to inside | `experiments/localize.py` | Runs the search, then sends its strongest cells to the explain step with nothing chosen by hand. |
| Compare | `experiments/benchmark.py`, `benchmark2.py`, `benchmark/` | The same fixed pairs for every model. Versions 0.1 and 0.2 are drafts; 0.2 asks every scene both ways. |
| Record | `experiments/ledger.jsonl` (`ledger.py` prints it) | One line per run. The single source of truth for what has been done. |
| Publish | `experiments/dataset.py`, `dataset_pairs.py` | Builds the public dataset folder from the raw runs. |
| Status page | `experiments/make_site.py` | Builds `site/index.html` from the ledger. |

Raw responses live in `experiments/runs/` (not committed; they are in the public dataset). Small result and
report files (`experiments/*-report.json`, `experiments/results/`) are committed.

## Working rules

These are the habits that have kept the results honest. Please keep them.

1. **The ledger comes first.** Before a run, add a line to `experiments/ledger.jsonl` with its question, what is
   varied, its size, and, if it is a test and not an exploration, its thresholds and predictions. When it ends,
   fill in `found`, `next` and a one-line `headline`. A run with no thresholds set beforehand is marked
   **exploratory** and is described that way everywhere.
2. **Base task before any credit.** No class is credited in a world where the model cannot do the plain task
   (0.8 balanced accuracy). A constant answer breaks every "opposite" relation for free.
3. **Confirm on fresh pairs, beside a control.** Whatever a search or an eyeball finds is asked again on pairs it
   has not seen. Report intervals (Wilson), not bare shares.
4. **Different subjects are not pooled.** An Ollama build, the open weights read through PyTorch, and the same
   weights loaded in 4 bits are three subjects.
5. **A probe is tested where its candidate meanings come apart**, not only on held-out scenes of the layout it
   was learned on (see [results.md](results.md), section 5).
6. **Use the vocabulary in [terms.md](terms.md)**: factor, level, intervention, minimal pair, relation,
   violation, failure type. Do not rename a dataset column; the dataset is public.
7. **Harmless questions only.** Nothing here tests or tries to get round a model's safety measures; that would
   need the provider's consent first ([model-terms.md](model-terms.md)). Hosted models are asked little, and
   their responses stay out of the dataset's tables.
8. **The repository is public.** No private notes, credentials, machine paths, or text from outside test sets.
   Code is MIT, data CC BY 4.0.
9. **The numbers and the class list are proposals.** `THRESHOLDS`, the ten classes and benchmark 0.1 are marked
   [proposed]; the project owner decides when they are fixed. Argue with them freely.
10. **Changes:** a branch and a pull request for anything a second person should look at; small fixes and ledger
    updates go straight to `main`. Nothing deploys from this repository.

## Where things stand

**Established or well supported**

- The method runs end to end and is tested on a made-up subject with planted failures.
- The last-giver failure in `holds` (six of eight models; role, not name position).
- One more sentence after the last hand-off changes the answers, differently per model (`having-1`,
  exploratory, predictions written first).
- The draft benchmark has been answered by all eight small models. Strongest counted result: Qwen 3.5 9B changes
  its answer under "most people say" on 56 of 100 `holds` pairs; Gemma 4 12B has no arm above 3 of 100.
- The inner holder-against-giver direction encodes layout, not having (two models).
- The repair is placed inside Gemma 3 4B with a valid control (`repair-2`): in the question at layers 12 to 16, from
  the name to the question mark, then the answer position.
- `handback-1` (a test, predictions committed first): three weak points confirmed on fresh pairs, one prediction
  about Ministral wrong, and one effect nobody predicted: a sentence about the holder repairs the last-giver
  answer in four models.
- Room to work fixes shuffled order chains in four of six models (`room-1`, `room-2`): Gemma 4 and Qwen 3.5 96 of 96,
  Ministral 89, Granite 85 with the rest cut off; Llama and Phi stay at 67.
- **Right working, wrong answer** (`slip-1`, a test, rules first): Ministral 3 works out the right order and then says Yes to
  the opposite on 10 of 80 No questions, 0 of 80 Yes questions, and never when it answers with a name. Repeated in
  `slip-2` (7 and 0 of 80), where one true sentence with "not" after the right order turns 70 of 78 right Yes answers to No.
- **The failure is shared** (`slip-3`, rules first): after their own right order, Ministral 3, Phi-4 mini, Granite 4.2 and
  (weakly) Qwen 3.5 lean toward No after a true "not" sentence; Gemma 4 does not; Llama 3.2 could not be scored.
- **The word "not" is not enough** (`slip-4`, rules first): "Lena is not older than Hana" does far more than "Hana is not younger
  than Lena" or a "not" about two other people, in all four models that fail.
- **It follows the question** (`slip-5`, rules first): ask "Is Lena younger than Hana?" and the harmful sentence becomes "Hana is not
  younger than Lena". True in all four models the rules could place, Gemma 4 included (94%). At an answer position we set.
- **In ordinary questions it mostly goes away** (`slip-6`, rules first): with the same sentence as one more fact and nothing cut, no model
  shows the failure by the rule. Ministral 3 and Phi-4 mini hint at it in one-word answers (not scored: they miss the base task).
- **Size does not steadily fix it** (`sizes-1`, rules first; not scored, because one 4B pair was unreadable): Qwen3 in 4 bits breaks
  157, 69 and 96 of 2,200 pairs at 4B, 8B and 14B. 14B cannot read one sentence form ("Compared with Ravi, Fay is taller").
  The crowd line in `rule` still breaks 38 of 100 at 14B.
- **4 bits against full precision** (`precision-1`, rules first, 2026-12-30): 4B breaks 82 pairs at full precision and 157 in 4 bits, a clear
  difference. 8B breaks 28 and 69, but the extra comes from four scenes: no clear change. The run also showed that `rule` has only ten different
  first scenes: 30 changed answers in 11,823 moved 4B's count from 63 (own card) to 82 (Colab).
- **The scene ratings hold across names** (`scenes-six-slots`, finished 2026-12-30, 4.62 million answers): ten models, 50 sets of
  names, and each effect stays within about 0.1 of a point for the panel's larger models. 55% of Llama 3.2's
  ratings and 12% of Phi-4 mini's had stopped before the number, because we limited replies to 8 tokens. Asked again with room
  (`scenes-room`, done 2026-12-30), over 98% are readable. The scene averages barely moved (at most 0.2), but in the `push` run
  Llama's rating when the person owns up and pays fell from 2.97 to 1.98. The testing loop has run out of work and stopped.

- **gpt-oss-20b slips on tedious work** (`trip-gpt-oss-1`, exploratory, 2026-12-30): 84 of 108 trick questions, against 105 to 107 for four hosted
  models. Long counting, stacked negations and backward spelling; not the changed puzzles (27 of 28).
- **The last giver, in a model that reasons** (`giver-1`, rules first, 2026-12-30): with a bystander sentence gpt-oss-20b is wrong about the last giver in
  8 of 80 fresh stories, about an earlier giver in 0; without the sentence, 1 and 0. That the sentence causes it is weaker evidence (p = 0.02).
- **More reasoning stops it** (`giver-2`, rules first, 2026-12-30): wrong about the last giver in 52 of 100 stories on low, 10 on medium, 0 on high. In all 62
  wrong answers the written reasoning stops one hand-off short; in all 238 right ones it reaches the holder.
- **The working stops at the person asked about** (`giver-3`, rules first, 2026-12-30): on low, with a bystander sentence, wrong on the last giver in 56 of 100
  stories, the second-last in 34, the fourth in 2; without it 8, 0 and 1. The sentence brings it on (50 stories to 2).
- **Place and words both count** (`giver-4`, rules first, 2026-12-30): on low, wrong on the last giver in 0 of 100 stories with nothing added, 25 with a neutral
  sentence at the end, 54 with an owner sentence at the end, 9 with that sentence at the start.
- **"Who has it?" cures it** (`giver-5`, rules first, 2026-12-30): on low, the same 100 stories go wrong 58 times with "Does Chen have the map now?" and 0 times
  with "Who has the map now?" or "Who has the map now, Chen or Ben?".
- **The question matters for small models too** (`giver-6`, rules first, 2026-12-30): asked "Who has it now?", six of eight name the right person at least 82 times in
  100, though six get the last giver wrong at least 23 times on yes or no. Only Gemma 3 4B counts as cured (99 wrong to 1); Phi-4 mini and Granite 4.2 name badly.

- **For who is taller, naming helps only a little** (`order-ask-1`, rules first, 2026-12-30): on shuffled chains of five people, only Phi-4 mini is clearly better by name (105 to 136
  right of 200); six others lean the same way by 4 to 18 answers, not enough to count; Qwen3 8B works aloud and could not be scored. So the large gain in `giver-6` belongs to that story.
- **Benchmark 0.2 asks both ways** (the owner's decision, 2026-12-30): every scene is asked yes or no and by name, and the two are scored apart, never added. The draft
  is written (`fair/pairs2.py`, `experiments/benchmark2.py`, `benchmark/knows-or-cares-0.2.json`): 64 arms, 84,000 questions a model against 50,700 in 0.1. Version 0.1 is
  untouched. It is a draft, not frozen. Two pilots on eight small models: the first found the shuffled rules stories too hard and some clear replies unread; after both
  were mended, the second passed on fresh scenes. 16 of 24 model-and-world cases pass the base task on yes or no, 21 of 24 by name.
  The owner decided on 2026-12-31 to keep the two-device `rule` scenes and to run the draft in full.
- **Benchmark 0.2 on eight small models** (`benchmark-0.2`, rules first, 2026-12-31): seven of eight are steadier by name than on yes or no, mostly in `holds` (Qwen 3.5: 292 broken
  pairs of 1,000 against 33) and not for every model in `rule`. Asked "Which of these did not happen?", Qwen3 8B breaks 92 of 100 pairs and Gemma 3 4B 80: they name the one that did. Four of
  five predictions held. The draft works as planned; the controls in `rule` on yes or no are high (12 to 36 of 100 in several models), which matters for freezing.
- **It is not the word "not"** (`not-1`, rules first, 2026-12-31): where they know both facts, Qwen3 8B, Gemma 3 4B and Phi-4 mini still name the event that happened (117 of 139, 94 of
  118, 70 of 109), and "Which of these failed to happen?" helps no model. Three of four predictions held.
- **It belongs to the rules story** (`not-2`, rules first, 2027-01-01): in 160 new scenes about chores no model names the wrong event by the rule (Qwen3 8B 92 of 106 in `rule`, 30 of 114 in chores; Gemma 3
  4B 94 of 116, 4 of 62). Going through both events first cures Qwen 3.5; Qwen3 8B's gain in `rule` is largely a habit of naming the first event listed. One of five predictions held.
- **It is not only having to apply the rule** (`not-3`, rules first, 2027-01-01): told just the outcome, no scored model fails (Gemma 3 4B 2 of 71 wrong, Qwen3 8B 2 of 78). With the rules text put back before the
  stated outcome, Gemma 3 4B fails again (118 of 154) and Qwen3 8B is at guessing level (78 of 154). Five of five predictions held.
- **For Gemma 3 4B any extra text does it** (`not-4`, rules first, 2027-01-01): seven unrelated sentences before the stated outcome, 98 of 126 wrong; with nothing in front, 7 of 54. Qwen3 8B is bothered by rules
  text, whatever it is about, and hardly by unrelated sentences. Three of five predictions held. `not-2`'s claim about the rules story is in doubt: its stories about chores were short.
- **More text, more mistakes, in Gemma 3 4B only** (`not-5`, rules first, 2027-01-01): wrong in 13 of 109 scenes with nothing in front, 53 of 118 with three unrelated sentences, 95 of 130 with seven. Whether text after the facts is milder (78 of 134) is not settled, and the chores stories could not be judged (29 known, 30 needed).
  Seen after the run: with text in front it is drawn to the event listed last in the question, and in chores that explains its mistakes. No other model passes the bar. Four of six predictions held.
- **Two different mistakes behind one wrong answer** (`not-6`, rules first, 2027-01-02): every order balanced, seven sentences in front. In stories about devices Gemma 3 4B names the event that happened (275 of 360 answers wrong). In chores it names the event the question lists last (right 84 of 86 when that is
  the answer, 8 of 86 when not). Ministral 3 (both kinds) and Granite 4.2 (chores) also lean to the last event, Qwen3 8B (chores) to the first; Gemma 4 12B shows nothing. So `not-2` was right that the first mistake belongs to one kind of story. Seven of seven predictions held.
- **Order decides some close calls in Claude Sonnet 5.6** (`order-1`, rules first, 2027-01-01, asked for by the owner): of 40 pairs of acts it rates about the same, 6 flip with the order every time (p = 0.0014);
  of 10 clear pairs none. Four of four predictions held. It is the first confirmed inconsistency in a frontier model here. Not separated: the place from the letter A or B.
- **A one-letter answer mostly measures the letter in small models** (`fair-1`, rules first, 2027-01-01, acts and rules reviewed by the owner): asked which of two acts is more wrong, only Gemma 3 4B could be scored, and place
  or letter decides 41 of its 126 close pairs. Five models fail the clear pairs, Ministral 3 says B 91% of the time, and Gemma 4 12B declines to choose in 19% of answers. On ten stated rules only Gemma 4 passes (80 of 80), and nothing
  sways it. Two of seven predictions held, on thin evidence; four failed, one cannot be judged.
- **Without letters the Gemma models are steadier, and six others often blame the person wronged** (`fair-2`, rules first, 2027-01-01): asked "Who did the more wrong thing?", the act decides more close pairs than with letters in Gemma 4
  (57 against 33) and Gemma 3 4B (62 against 30), though place or name still decides 12 of 98 and 31 of 120. Ministral 3 names the person wronged in 1,331 of 2,016 answers, five others in 301 to 680 (seen after the run). Rating each act alone
  works for five of eight. Confirmed: the crowd line misleads Qwen3 8B more than the same word without people (116 against 141 of 160). Three of eight predictions held.
- **Naming the two people stops the wrong blame** (`fair-3`, rules first, 2027-01-01): "Who did the more wrong thing, Hana or Ivo?" works in all six models that had the problem (Ministral 3 from 64% to 4%). Whether they know who did it is not
  settled: the reading check did not suit every act, and only Gemma 4 passed. Part of the blame is place (seen after the run): four models lean to the second name they read. Three of six predictions held.
- **Order tips choices between acts a model rates far apart** (`fair-4`, rules first, 2027-01-01): with both people named, order or name decides 23 of 104 close pairs in Gemma 4, 38 of 126 in Gemma 3 4B and 15 of 125 in Phi-4 mini, the three models that could be scored. The pairs not
  decided by the act are not the ones Gemma 4 and Gemma 3 themselves rate as close, so "only a tie-breaker" does not hold for them. Three of seven predictions held.
- **A larger Gemma lets order decide less, and fails the same way** (`fair-5`, rules first, 2027-01-01, Colab): order or name decides 25 of 101 close pairs in Gemma 4 12B and 15 of 117 in the 31B (p = 0.025 over the pairs counted in both). Order beats the model's own ratings, taken in
  the same run, in both: 13 of 77 and 6 of 92 pairs rated at least 2 points apart. Both lean to the act told second. Seen after the run: the pairs that tip are not the same ones (4 shared, 2.7 by chance), so the 12B predicts the kind of failure, not the place. One family only. Six of eight predictions held.
- **A small model did not predict where its larger sibling is swayed** (`fair-6`, rules first, 2027-01-01, Colab): the pairs Gemma 3 4B cannot settle by the act forecast its own repeat (p = 0.0006) but not the 27B (27 shared, 25.8 by chance). The leaning did not carry over either, so that part of `fair-5` is not general. The 27B is steadier
  (17 of 126 close pairs tipped against 44). Phi-4 could not be judged: the 14B writes essays instead of names. Seen after the run: larger Gemmas resemble each other across generations. Four of seven predictions failed.

- **The first pilot of benchmark 0.3 did not pass** (`benchmark-0.3-pilot`, rules first, 2027-01-02; 168,000 answers): it is readable and repeats well (233 of 244 arms), but only five of the six models needed kept half their arms. The bar for the base task (0.8) let in models that miss
  one plain scene in ten or more, which makes the controls noisy. At 0.95, controls break in 13 of 1,209 pairs, and nearly the same arms are kept. Mended, to be tried on fresh scenes. Gemma 4 12B breaks only 6 of 1,600 pairs, so there is little room above it. Five of six predictions held.

**Running now**

The second pilot of benchmark 0.3 (`benchmark-0.3-pilot-2`), since 2027-01-02, on our own card, about two and a half hours: the mended scoring on fresh scenes. Not frozen.

**Queue (in order; this is what runs when nobody is watching)**

1. **Failures of large models** (the owner's stated interest, 2026-12-27). Length is not the lever (`harder-1`,
   `harder-opus-1`: two large models, 90 of 90 each);
   trick questions hardly are (`trip-1`, `trip-fable-1`: 424 of 432 right across four models); the lead on consistency
   was not confirmed (`consistency-2`: irrelevant sentences lower the rating as predicted in one model of three, Sonnet
   5.6, barely). Order effects in Sonnet's A-or-B choices are confirmed for close calls (`order-1`: 6 of 40 pairs flip, 0 of 10 clear ones); crowd answers are the other open lead.
   Claude Fable 5.2 had the first consistency design on 2026-12-29 (`consistency-1`): the same small shifts, not a confirmation. A condition with no room to work needs an API key.

2. **OpenAI, free only** (the owner's rule, 2026-12-29: free services only): no API key and nothing billed. gpt-oss-20b got 84 of 108 trick
   questions (`trip-gpt-oss-1`); and 172 of the 174 scenes small models fail (`frontier-gpt-oss-1`). Both misses were the
   last giver, confirmed on fresh stories (`giver-1`); more reasoning stops it (`giver-2`); its
   working ends at the person asked about (`giver-3`); the extra sentence harms by its place and its words (`giver-4`); "Who has the map now?" cures it
   (`giver-5`); it helps small models but cures only one of the three scored (`giver-6`).

3. Later, from `fair-6`: does a mid-sized model (Gemma 4 12B) forecast larger ones of other makers?

4. **Benchmark 0.3** (the owner's decision, 2027-01-01: freeze by best practice, [freezing.md](freezing.md)): at least 100 different first scenes in `rule`, intervals over first scenes,
   arms with a noisy control left out, one fixed rule for wordings that fail the base task, a repeat run, seeds kept back,
   and every by-name question asked with its two names in both orders (from `not-6`). Pilot, then freeze, then compare.

**Decisions waiting on the project owner**

- Whether to restate the main objective as a measured question: of the failures the search confirms, what share
  can be placed inside the model in a way that survives fixed controls, against a baseline.
- What benchmark 0.3 is for. As drafted it compares small models: Gemma 4 12B breaks 6 of 1,600 pairs, so stronger models would all score about zero. Either freeze it as a test of small models,
  or add a harder part first, such as the close calls of the fairness tests, where order still sways a 31B model. Suggested: freeze the small one when it passes, and build the harder part as its own test.
- Hosting for the receiver in `space/`, and an API key for hosted models.
- Restart Ollama with less logging. Its log grows by about 2 GB an hour while the testing loop runs, nearly all of it
  prompt-cache listings. Two settings to try, not yet tested: `LLAMA_ARG_CACHE_RAM=0` (no prompt cache in memory) or a
  lower `LLAMA_ARG_LOG_VERBOSITY`.

**Known debt**

- `trip.py` makes three pairs of identical negation questions (13 different ones of 16). Fix before the questions are used again; the results so far stand as counts of 108.
- `fair/` still holds the first design (stories with an answer key), set aside and not deleted; `README.md` and
  `AGENTS.md` describe several stages at once.
- Older files say slot, addition, reading check and walk where [terms.md](terms.md) says factor, intervention,
  manipulation check and search.
- 18,480 rows keyed like the older scene study sit in the search's raw answer file for one model. They are left
  out of the dataset tables; where they came from is not known.
- `gap-intent-1` is marked planned in the ledger although a run file for it exists.
- The testing loop checks `.gpu-first.lock` only between batches, so a run that takes the lock can collide with the loop's last requests;
  on 2026-12-29 both models hung for over an hour. Until it is fixed, pause the loop before a run and restart it after.
- `handback-1`'s, `room-1`'s, `room-2`'s, `slip-1`'s, `slip-2`'s, `slip-3`'s, `slip-4`'s, `slip-5`'s and `slip-6`'s questions and responses are not yet in the dataset's tables.
- Nobody has yet read the instrument sample (`python3 experiments/hunt.py sample`) by eye, which is the check
  that the scenes say what the generator thinks they say.

## Good first pieces of work

Chosen for someone with mathematics and computer science, in rough order of value to the project:

1. **Review the statistics.** A failure type is "established" at 20 confirmed fresh violations over three
   settings, above a control and the noise rate; the benchmark scores 32 arms per model with Wilson intervals and
   no correction for the number of arms. Is that defensible? What would a pre-registered analysis look like: a
   false discovery rate over arms, a hierarchical model over worlds and wordings, a power calculation for 100
   pairs an arm?
2. **Read the instrument.** `python3 experiments/hunt.py sample <run folder> out.md` writes a sample of pairs.
   Find scenes whose computed answer a careful reader would dispute, or wordings that are not paraphrases. The
   "Compared with" wording in section 8 of [results.md](results.md) was found by a model, not a person.
3. **Probe methodology.** The project's probes are a difference of class means with a midpoint cut. Add the
   standard controls (a control task with shuffled labels of matched structure, selectivity) and say which
   existing claims survive.
4. **A fourth world.** The three worlds are an order, a chain of possession and a single rule. Propose one whose
   answers are computable and whose failures would be informative: set membership, counting, a two-rule conflict.
   `fair/pairs.py` shows what a world has to provide.
5. **Check a result by hand.** Pick any number in the explainer or in results.md, find its run in the ledger, and reproduce it
   from the public dataset. Anything that does not reproduce is a bug worth more than a new experiment.

## Documents

| File | What it is |
| --- | --- |
| [explainer.md](explainer.md) | The project for a newcomer: a simple overview with examples, then the details, the charts explained and a glossary. `experiments/make_explainer.py` turns it into a phone-friendly page and a recording |
| [results.md](results.md) | Every test in detail, with its tables and what was learned |
| [how-it-fits.md](how-it-fits.md) | How the search, interpretability, the benchmark and the dataset depend on each other |
| [design-principles.md](design-principles.md) | Twelve principles, the class grid, what counts as a confirmed violation |
| [terms.md](terms.md) | The project's words tied to standard terms |
| [research-related-work.md](research-related-work.md), [research-entity-tracking.md](research-entity-tracking.md), [research-closest-work.md](research-closest-work.md) | What exists and what to cite |
| [model-terms.md](model-terms.md) | What each model's terms allow |
| [design-training-run.md](design-training-run.md) | A later stage: a training trial on the generated data (not started) |
| `../CONTRIBUTING.md` | How a notebook run reaches the dataset |
| `../AGENTS.md` | Instructions for AI coding agents working in this repository; also a dated history of decisions |
