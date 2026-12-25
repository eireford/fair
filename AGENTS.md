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

The hub one folder up (`../AGENTS.md`, `../docs/`) holds the rules shared by every project. Read
`../docs/status.md` first.

## Themes

This project shares lessons with the other projects through the theme files in `../hireeire/docs/themes/`. Its themes:
`ai-evaluation.md` (AI evaluation), `physical-and-play.md` (physical things and play), `ml-engineering.md` (machine
learning engineering). Read them before you start. If the work teaches something another project could use, add one
dated line to that theme's lessons.

## How it works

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
- A first run exists (2026-12-24): `experiments/compare.py` asked 293 yes/no questions two ways ("wrong?" and
  "okay?"), three times each, of local Ollama models; raw answers are in `experiments/runs/`. Models from three
  vendors matched the key 68% to 74% of the time with the tenets shown. Not done yet: nothing has been trained
  on the stories, the outside tests (MoralChoice, ETHICS) have not been run beside it, and the story board is
  words only, no pictures.
- No GitHub repo, cloud resources or hosting until Eire asks.
