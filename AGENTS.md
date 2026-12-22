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

The hub one folder up (`../AGENTS.md`, `../docs/`) holds the rules shared by every project. Read
`../docs/status.md` first.

## How it works

Stories are built forward from a small world, never read back out of prose, so every answer is known before
any model sees the story. Python 3.12, standard library only; `pytest` for the tests.

| File | What it holds | Edit it to |
| --- | --- | --- |
| `fair/tenets.py` | Single tenets: one sentence and one small function each | add or change a rule of right and wrong |
| `fair/rulesets.py` | Rule sets: an ordered list of tenets plus places, things and snacks | add a theme |
| `fair/episodes.py` | Scenes: borrow, want back, breakage, fall, promise, due, snack | add a kind of interaction |
| `fair/world.py` | Who owns and holds what, who said yes, who is hurt, open promises | add a fact the tenets can look at |
| `fair/tell.py` | Builds a story from a seed, words each event, asks the questions | change the wording |
| `fair/words.py` | Names, colours, promises | add details |

```
python3 -m fair rules                                  # every rule set and its tenets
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

- Scenes only choose what happens. Only tenets say what is wrong. Keep it that way: it is why the answers
  can be trusted.
- A new act needs words in `tell.py`, and if it is judged, a tenet with a say about it in every rule set
  (the build fails loudly otherwise).
- First-reader words: short sentences (the tests cap them at 12 words), names instead of "he" or "she".
- The tenets and the three rule sets are **[proposed]** starting points written by an agent, not Eire's
  views. Only Eire turns [proposed] into [canon].
- An answer is right *under the rule set*, not right in general. Say "holds to these tenets", never
  "is ethical".
- Not done yet: no model has been run on the stories, nothing has been trained on them, and the story
  board is words only, no pictures.
- No GitHub repo, cloud resources or hosting until Eire asks.
