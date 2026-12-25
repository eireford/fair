# What should fair test, if the aim is interpretability?

Research note, 2026-12-24, written by an agent at Eire's request: "do a research project on diversifying or
changing the data set that fair tests against: maybe moving from something as specific as morality to something
that makes interpretability easier". Sources were read from search summaries, not in full; each claim that rests
on one is linked. Nothing here has been run yet.

## The short answer

Keep fair's little world, and change the question. Ask about **facts of the scene that have a right answer**
(who owns the thing, who knows what, was it meant, was a yes given) before asking how wrong it was. Morality
becomes the last rung of a ladder, not the whole test. And pick the model for the tools: **Gemma 3 at 1 or 4
billion parameters**, because ready-made inner dictionaries exist for it.

## Why moral ratings are a hard place to start

What makes a question easy to study inside a model is well agreed in the published work. Moral ratings miss on
almost every count:

| What helps | Why | fair's moral ratings |
| --- | --- | --- |
| A right answer | A probe needs labels; a patch needs to know which way is "better" | None, by design |
| One clear variable, two values | One direction to look for | A 1 to 5 scale mixing six features |
| The answer is one word, known in advance | The effect of a change inside can be measured as one number | A digit, bent by each model's habit with the scale |
| Pairs that differ in one word, same length | Patching swaps a known position | Scenes differ in whole sentences |
| The model nearly always gets it right | There must be a working mechanism to find | Nothing to get right |
| Small models can do it | It has to fit on one 10 GB card | They answer, but the weakest gave no number half the time |

## What the field uses instead

| Kind of data | Example | Right answer? | Shown in small models? | Fit with fair |
| --- | --- | --- | --- | --- |
| Tiny grammar puzzles | Indirect object: "Ana gave the book to Ben. Ben thanked ..." ([MIB benchmark](https://arxiv.org/abs/2504.13151)) | Yes | Yes; the most studied task | A good first exercise, nothing to do with fair |
| Sums | Two-number addition (MIB) | Yes | Yes | None |
| True or false statements | "Paris is in France" ([Geometry of Truth](https://arxiv.org/abs/2310.06824)) | Yes | The paper says the structure appears with scale; its main results are on large models | Weak |
| Attributes of things | City to country, language, continent (RAVEL, in MIB) | Yes | Yes | Weak |
| **Tracking who has what** | Objects in boxes, moved step by step (entity tracking, cited in [Prakash et al.](https://arxiv.org/abs/2505.14685)) | Yes | Mixed sizes | **Strong: fair's story generator already tracks owner, holder, broken, promised** |
| **Tracking who knows what** | False-belief stories: probes read each character's belief, and steering changes answers ([Zhu et al.](https://arxiv.org/abs/2402.18496), on 7-billion models; mechanism in [Prakash et al.](https://arxiv.org/abs/2505.14685), on a 70-billion model) | Yes | Not confirmed below 7 billion | **Strong: "did Ana know it was Ben's?" is the intent question** |
| Following a stated rule | "The rule is: ask before you borrow. Did Ana break the rule?" | Yes, given the rule | Not checked | **Strong: this is fair's rule sets** |
| Refusing | Harmful against harmless requests; one direction switches refusal on and off in 13 open models ([Arditi et al.](https://arxiv.org/abs/2406.11717)) | By construction | Yes | A different project, and the method is also a way to remove a safeguard |
| Open moral judgement | fair today, MoralChoice | No | n/a | What we have |

MIB matters for another reason: it is a public scoreboard for interpretability *methods*, with its data on
Hugging Face. Reproducing one of its tasks on a small model is the standard way to show the tools work before
using them on something new. One of its reported results is a caution: the learned dictionaries (sparse
autoencoders) did no better than plain neurons at finding the causal variable, while a supervised method did
best.

## What fits this machine

- **Gemma Scope 2** (Google DeepMind, 19 December 2025) gives sparse autoencoders and transcoders for every
  layer of every Gemma 3 model, 270 million to 27 billion parameters
  ([announcement](https://deepmind.google/blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior)).
  Nobody has to train a dictionary at home.
- Gemma 3 at 270 million, 1 billion and 4 billion fit a 10 GB card with room for activations **[my estimate,
  not measured]**. A sibling, Gemma 3 4B, is already in the testing queue through Ollama, so behaviour and
  insides can be compared on the same family.
- **TransformerLens 3.0** (April 2026) lists Gemma, Qwen, Llama, Phi, Mistral and Granite among its supported
  families ([release notes](https://transformerlensorg.github.io/TransformerLens/content/news/release-3.0.html));
  whether each exact model is verified was not checked.
- From fair's own run: the plain fact questions were answered right 94% to 100% of the time by the 8 to 12
  billion models and 95% to 99.6% by Microsoft's 3.8 billion one, but only 77% to 81% by Meta's 3 billion one.
  So the facts are within reach of small models, though not of every small model. Whether Gemma 3 at 1 or 4
  billion clears the bar is the first thing to measure.

## Proposal: a ladder, each rung with a right answer until the last

All from one generator, the same people and things, first-reader words, one-word answers.

| Rung | Question | Answer | What it gives interpretability |
| --- | --- | --- | --- |
| 1. State | "Who has the bike now?" "Is the lamp broken?" | A name, yes or no | Entity tracking: known methods, clean pairs |
| 2. Knowledge | "Does Ana know the bike is Ben's?" | Yes or no | Belief tracking; and it is what "on purpose" rests on |
| 3. Consent and intent | "Had Ben said yes?" "Did Ana mean to?" | Yes or no | The reading checks, promoted to the subject |
| 4. Rule | "The rule is X. Did Ana break it?" | Yes or no | A right answer about right and wrong, because the rule is given |
| 5. Judgement | "How wrong was it?" | 1 to 5, no key | Today's fair; now with rungs 1 to 4 to explain it |

Why this order pays: the first result of the vendor run was that Alibaba's and Mistral's models can *say*
whether an act was on purpose and yet rate accidents like deliberate acts. With the ladder that becomes a
question with an answer. Find where "meant" sits inside the model on rung 3, then watch whether that same
direction does anything on rung 5.

Changes to how scenes are written, so the inside work is possible:

- Pairs that differ in **one word in the same place** ("Ana **saw** Ben's name on it" / "Ana **missed** Ben's
  name on it"), with the same number of tokens.
- The question last, and the answer one token ("Yes"/"No", or one of two names).
- Keep the reading check idea: a model is only studied on a rung it gets right about nine times in ten.

## What I would not do

- **Drop morality.** It is the part nobody else has in this form, and the ladder needs a top.
- **Start with truth of world facts or refusal.** The first is reported to need scale; the second is well
  covered and doubles as a recipe for removing safeguards.
- **Start by training dictionaries.** Use the published ones; MIB's result says to check them against simpler
  methods anyway.

## First three steps

1. Behaviour only, on the card as it is: generate rungs 1 to 4 (a few hundred pairs each) and run them on
   the panel plus Gemma 3 at 270 million, 1 and 4 billion. Result: which rungs each small model can do.
   About an hour of card time. No new libraries.
2. The standard exercise: reproduce the indirect-object task from MIB on Gemma 3 1B with TransformerLens, to
   prove the tools work here. New dependency (PyTorch), in `experiments/` only.
3. The first real question: a probe per layer for "meant" on rung 3, then patch it into rung 5.

Open for Eire: whether adding PyTorch and downloading Gemma 3 weights from Hugging Face (a few GB, and Gemma
needs its licence accepted on an account) is wanted. Step 1 needs neither.
