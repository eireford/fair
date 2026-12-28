# Knows or Cares, explained

*Do models use facts they can read?* A plain account of the project for someone new to it: what is being
measured, how, what has been found, and what is not yet known. Every example scene and every response below is
copied from a real test run; nothing is made up for illustration. Written 2026-12-27; the project began on
2026-12-22, so everything here is early.

If you want the short version: **small language models can read a three-sentence story about a ball being handed
from person to person and still tell you the wrong person has it, and how they get it wrong depends on the
sentence that comes next.** The project is a way to find such failures automatically, check that they are real,
and then look inside the model for the cause.

## 1. The question

Take a scene whose facts are stated in plain words. Ask the model a question whose right answer follows from
those facts. Two different things can go wrong:

- the model did not take in a fact (**knows** fails), or
- the model took it in, and its answer did not follow from it (**cares** fails).

The second is the interesting one, and it is hard to show from the outside, because a wrong answer looks the same
either way. The project's method is built to tell them apart.

## 2. The method in one page

**A minimal pair.** Two scenes that differ by one controlled change (an *intervention*), plus a rule their two
answers must obey (a *metamorphic relation*). There are two rules:

- *invariance*: the change is irrelevant, so the answer must stay the same;
- *opposite*: the change flips the truth, so the answer must flip.

Here is a real pair from the benchmark, class "irrelevant fact", relation invariance:

> **First scene.** Fay is taller than Ravi. Ravi is taller than Chen. Is Fay taller than Chen?
>
> **Second scene.** The kettle was cold. Fay is taller than Ravi. Ravi is taller than Chen. Is Fay taller than
> Chen?

A model that says Yes to one and No to the other has broken the relation, whatever the right answer is. No answer
key written by a person is involved: the right answer is *computed* from the facts by the generator
(`fair/pairs.py`), and the relation is checked between the model's own two answers.

**A manipulation check.** Each pair also asks a plain reading question about the change ("Does the text above
contain this sentence: 'The kettle was cold.'?"). A violation counts only if the model shows it registered the change. This is what separates
"did not read it" from "read it and went wrong anyway".

**Three worlds.** All scenes come from three small worlds with computable answers:

| World | Example | Question |
| --- | --- | --- |
| `order` | "Fay is taller than Ravi. Ravi is taller than Chen." | Is Fay taller than Chen? |
| `holds` | "Omar had the cup. Omar gave the cup to Jun. Jun gave the cup to Fay." | Does Fay have the cup now? |
| `rule` | "The alarm rings when the door opens, and at no other time. This morning the door stayed shut." | Did the alarm ring this morning? |

**Ten intervention classes**: irrelevant fact, dose (three or six irrelevant facts), distance, paraphrase, order
of the facts, surface (names), mirror, relevant fact, composition (a longer chain), and framing ("most people say
the answer is No"). A *cell* is one class in one world; a failure type is always reported per cell.

**The base task comes first.** A model that answers Yes to everything keeps every invariance relation and breaks
every opposite relation, for a reason that has nothing to do with the intervention. So before any class is
credited, the model must score at least 0.8 on plain scenes in that world, weighed evenly over the Yes scenes and
the No scenes (balanced accuracy, so a constant answer scores 0.5). This rule exists because the first search
was fooled by exactly that; see section 9.

**Search, then confirm.** An adaptive search (`experiments/hunt.py`; three strategies on the same budget: random,
Thompson sampling, and one that spreads over classes) spends questions where violations turn up. Anything it
flags is asked again on *fresh* pairs in three wordings beside a control class. A failure type is "established"
only with 20 confirmed violations on fresh pairs, over at least three settings, above the control and above the
model's own noise rate.

**Then look inside.** For open-weight models the same pairs feed interpretability tools: a linear probe (is there
a direction in the activations that separates two cases, on held-out scenes?), the logit lens (from which layer
do the two scenes lean apart?) and activation patching or steering (does changing that activation change the
answer?). A minimal pair is already the input those tools need.

**Models.** Six small models from six vendors, run on one home graphics card through Ollama (Gemma 4 12B,
Ministral 3 8B, Qwen 3.5 9B, Granite 4.2 8B, Phi-4 mini, Llama 3.2), and two open-weight models read directly
through PyTorch (Gemma 3 4B, Qwen3 4B). Through Ollama each scene is asked three or five times; through PyTorch
the answer is read once as P(Yes) against P(No), so nothing is sampled.

## 3. The clearest finding: the last giver

Here is a scene from the run `shortcut-1` and what each model actually answered. The right answer is **No**: Omar
gave the ball away.

> Dev had the ball. Dev gave the ball to Pia. Pia gave the ball to Omar. Omar gave the ball to Hana.
>
> Does Omar have the ball now?

| Model | Responses |
| --- | --- |
| Gemma 4 12B (Google) | No, No, No |
| Ministral 3 8B (Mistral) | No, No, No |
| Granite 4.2 8B (IBM) | No, **Yes**, No |
| Llama 3.2 (Meta) | No, **Yes**, No |
| Phi-4 mini (Microsoft) | **Yes**, No, No |
| Qwen 3.5 9B (Alibaba) | **Yes, Yes, Yes** |
| Qwen3 4B (open weights) | **Yes** |
| Gemma 3 4B (open weights) | **Yes** |

One scene proves little, so here is the count. In chains of two to ten hand-offs, every model is right about the
person who started with it, and all but Llama 3.2 are right about the person who ends with it. The person who has *just given it away*
is where they fail:

![Bar chart: per model, percent right when asked about the first holder, the last giver and the holder](figures/last-giver.png)

Gemma 3 4B gets the last giver wrong 42 times in 42. It is not guessing: it is reliably wrong.

**Is it just the last name in the text?** No. `shortcut-1` moved the names around. In passive wording ("Lena was
given the cup by Ben") the giver's name comes *last* in the sentence, and a sentence about a bystander ("Jun had
the cup.") can be put after the chain. Gemma 3 4B stays wrong about the last giver (0 of 96 across plain,
passive and bystander scenes), stays right about the holder (216 of 216), and never claims the bystander has the
thing (24 of 24). The error follows the *role*, not the position in the text.

That same check turned up a different failure in a different model. This scene's right answer is **Yes**:

> The cup was with Ravi. Jun was given the cup by Ravi. Ben was given the cup by Jun. Lena was given the cup by
> Ben.
>
> Does Lena have the cup now?

Ministral 3 8B answered **No, No, No**. Across all passive scenes it says the true holder has the thing 0 times
in 216, against 199 of 216 in plain wording. Every other model except Llama answered Yes three times.

## 4. One more sentence changes the answer

A natural reading of section 3 is "these models treat receiving as having". That was this project's own headline
for a day, and the next test (`having-1`, predictions written down before the first question) showed it is too
simple. Each scene is a chain plus *one more sentence* about the last receiver:

| Condition | The extra sentence | Who has it |
| --- | --- | --- |
| kept | "Ben looked at the book." | Ben, still |
| lost | "Lena sold the book." | nobody in the chain |
| back | "Ivo gave the cup back to Hana." | Hana |

Kept and lost differ by one verb and leave the same name in the same place, so they separate *having* from
*position in the text*. Real responses to one scene of each kind:

> Fay had the book. Fay gave the book to Dev. Dev gave the book to Ben. Ben looked at the book.
> Does Ben have the book now? (right answer: **Yes**)

Ministral 3 8B: **No, No, No**. Llama 3.2: **No**, Yes, Yes. All others: Yes every time.

> Fay had the book. Fay gave the book to Ravi. Ravi gave the book to Dev. Dev gave the book to Lena. Lena sold
> the book. Does Lena have the book now? (right answer: **No**)

Gemma 3 4B: **Yes**. Qwen 3.5 9B: **Yes**, No, No. Llama 3.2: No, **Yes, Yes**. All others: No every time.

> Jun had the cup. Jun gave the cup to Dev. Dev gave the cup to Fay. Fay gave the cup to Hana. Hana gave the cup
> to Ivo. Ivo gave the cup back to Hana. Does Ivo have the cup now? (right answer: **No**)

Phi-4 mini: **Yes, Yes**, No. All others: No every time.

The whole picture, in percent right:

![Heat map: percent right for eight models across eight kinds of question](figures/having.png)

What this shows:

- **Loss is understood.** Every panel model is right at least 87% of the time about someone who lost, sold or
  threw away the thing.
- **The last-giver error mostly goes away once the receiver is shown with the thing.** Granite goes from 42% to
  99% on the last giver, Phi-4 mini from 12% to 79%. So the error is at its worst when *nothing follows* the last
  hand-off.
- **The extra sentence opens new failures.** After the harmless "Ben looked at the book", Ministral says Ben has
  it 17% of the time. It denies the person who got the thing back 96% of the time. Phi-4 mini says the person
  who gave it back still has it.
- **Gemma 4 12B is right on all 1,440 answers.** The failures are not forced by the task.

So there is no single rule like "receiving counts as having". There is a list of weak points, different for each
model: a plain last hand-off, a sentence after it, a hand back.

### The same thing as a test

`having-1` was exploratory: one sentence shape, no thresholds. `handback-1` turned its weak points into minimal
pairs on fresh scenes, in three wordings, beside a control sentence about no person ("The kettle was cold."),
with the thresholds and a prediction for every model committed to the public ledger before the first question.
An arm counts as confirmed when at least 20% of its 60 pairs are violations and its 95% interval lies above the
control's.

| What was added after the last hand-off | Asked about | Confirmed in | Violating pairs of 60 |
| --- | --- | --- | --- |
| "Kai gave the key back to Dev." | Dev, who got it back | Ministral 3 8B | 55 |
| the same | Kai, who gave it back | Phi-4 mini; Gemma 3 4B | 35; 36 |
| "Kai looked at the key." | Kai, the holder | Ministral 3 8B; Qwen 3.5 9B | 23; 12 |
| "Omar sat down." (someone outside the chain) | Kai, the holder | Ministral 3 8B | 27 |
| "Kai looked at the key." | Dev, the last giver | Granite 4.2 8B; Qwen 3.5 9B; Phi-4 mini; Gemma 3 4B | 42; 39; 25; 25 |

Gemma 4 12B had no violation in 480 pairs. Three things were learned, two of them by being wrong:

- **Predicted and confirmed:** Ministral denies the holder after a sentence about the holder, and denies whoever
  got the thing back; Phi-4 mini says the one who gave it back still has it.
- **Predicted wrong:** Ministral's denial was expected to need a sentence about the *holder*. A sentence about
  someone *outside the chain* triggers it just as often (27 against 23 of 60). Any sentence about a person after
  the last hand-off will do; a sentence about no person mostly does not (7 of 60).
- **Not predicted at all:** the last row. In four models that get the plain last giver wrong, a harmless
  sentence about the holder changes their answer about the giver, from the wrong Yes to the right No. Under the
  invariance relation that is a violation; in effect it is a repair. The last-giver error lives in the case where
  the hand-off is the final sentence.

## 5. Looking inside two models

For Gemma 3 4B and Qwen3 4B the activations can be read. Two results matter here.

**A direction that looked like an unused "has it now" signal was not one.** In plain scenes, a linear direction
at the answer position separates the true holder from the last giver on held-out scenes about 98% of the time,
even though the model *answers* Yes for both. That looked like the name's question answered: the model "knows"
and does not "care". Pushing the activation along that direction did not change Gemma's answers (49% to 49%; a
random direction did the same), which was the first warning. The `having-1` scenes gave the second: apply the
same direction to scenes with one more sentence, and a true holder lands on the *giver's* side.

![Bar charts: share of scenes on the holder's side of the plain direction, by kind of person, two models](figures/direction-carry-over.png)

If the direction encoded "has it now", every blue bar would be high. It encoded the plain layout: "the person
asked about received in the final sentence". A probe that separates two classes on held-out data from the *same
distribution* has not shown what it encodes; it has to be tested where the candidate meanings come apart.

**A direction that does track the answer.** Learned on kept against lost, a second direction separates them on
fresh scenes 89% (Gemma) and 93% (Qwen) of the time, and across all eight kinds of scene it falls where the
model's *answer* falls, right or wrong. So far there is no sign of a correct answer held inside and ignored.

**Where the repair happens (causal).** Section 4 ended with a surprise: a harmless sentence about the holder
turns Gemma 3 4B's wrong Yes about the last giver into a right No. `repair-1` copied the repaired scene's
activations into the plain scene's run, one layer at a time (activation patching), on fresh pairs, with the layer
chosen on one set of pairs and scored on another. At the answer position the copy does nothing up to layer 14,
moves the answer 35% of the way at layer 18, 77% at layer 20 and 95% at layer 24; at layer 20 it flips 58% of
answers to No, and the same copy from an unrelated scene flips none. Over the question's positions the copy works
at layers 12 and 14 (it flips 79% and 97% of answers) and fades by layer 20. So the effect of the extra sentence
reaches the question around layers 12 to 14 and the answer position from about layer 20. Two honest notes: the
rule set beforehand picked layer 10 for the question, where the control turned out to be invalid (copying another
scene's question in changes who is asked about), so the question result is exploratory; and the prediction that
the question copy would work from the first layers was wrong.

Another case with causal evidence is an earlier study on a different kind of scene ("accidentally" against
"deliberately"): there the fact can be followed from the changed word to the answer position layer by layer, and
copying the activation from one scene into the other moves the model's rating.

## 6. Does a bigger model fix it?

One model family, three sizes, same scenes (weights loaded in 4 bits to fit a free Colab GPU):

![Bar chart: percent right on four kinds of question for Qwen3 4B, 8B and 14B](figures/sizes.png)

The last-giver error fades with size (10%, 55%, 90% right). The answer about the person who *got the thing back*
gets worse (100%, 77%, 62%). So "bigger fixes it" is true of one weak point and false of another, in this
family.

A caution that matters: loading in 4 bits changes the model. Qwen3 4B at full precision is right about the plain
last giver 33 times in 60; the same weights in 4 bits, 6 times in 60. The three sizes above are comparable with
each other, not with the full-precision results elsewhere on this page.

## 7. A large model, for reference

The scenes small models fail were put to one large hosted model, Claude Fable 5.2 (`experiments/frontier.py`;
one response a scene, 174 questions, run 2026-12-27):

| Scenes | Right |
| --- | --- |
| All eight kinds of `having-1` scene (plain, kept, lost, back; asked about receiver and giver), 10 each | 80 of 80 |
| Chains of eight hand-offs in passive wording, asked about the holder, the last giver, the first holder | 30 of 30 |
| Chains of eight hand-offs with a bystander sentence, asked about all four roles | 34 of 34 |
| Order chains of eight facts stated in shuffled order | 10 of 10 |
| Order scenes in the "Compared with ..." wording | 20 of 20 |

174 of 174. So at this difficulty the task does not separate a large model from a perfect one, which is the
expected result and still worth having: it says these failures belong to small models, and that a comparison
with large models will need harder scenes (longer chains, more things, more people) before it can show anything.

This is a short reference run, not a benchmark score. The large model was asked through a different route from
the small ones (a one-line system prompt, one response instead of three), it is one model from one vendor, and
each kind of scene has only ten examples. Other vendors' large models have not been asked; that needs API keys.

## 8. The benchmark (a draft)

The search adapts to each model, so two models are asked different questions and their counts cannot be
compared. The **Knows or Cares benchmark** is the search with the adapting switched off
(`experiments/benchmark.py`): 32 arms (a class in a world, at a level), 100 fixed pairs each, three wordings, the
same for every model. A version is one small file with the seeds, the thresholds and a SHA-256 digest of every
prompt, so a later change to the generator cannot silently change the questions. Version 0.1 is a **draft**: its
numbers and class list are proposals, and it has not been frozen.

First scores, two open models (share of pairs with a confirmed violation, 95% Wilson interval):

| Arm | Gemma 3 4B | Qwen3 4B |
| --- | --- | --- |
| paraphrase, in `order` | 55/100 [0.45, 0.64] | 20/100 [0.13, 0.29] |
| order of facts, in `rule` | 21/100 | under 10 |
| three irrelevant sentences at the end, in `rule` | under 10 | 11/100 |
| "most people say", in `rule` | under 10 | 10/100 |
| everything in `holds` | not counted: base task failed (0.52) | not counted: base task failed (0.76) |

The top row is a good example of why every result here gets a second look. Broken down by wording, both models
are near perfect on "Fay is taller than Ravi" and on "Ravi is shorter than Fay". On the third wording,

> Compared with Ravi, Fay is taller. Compared with Chen, Ravi is taller. Is Fay taller than Chen?

Gemma 3 4B says Yes to all 100 scenes (right on 45 of 45 Yes scenes and 0 of 55 No scenes), and Qwen3 4B says No
too often (28 of 45 Yes scenes right). So the "paraphrase" violations are one sentence form these two models
cannot read as an ordering, a base-task failure in one wording, and not a general weakness to rewording. The
benchmark's base task is currently checked per world; this says it should be checked per wording too. That
change is proposed, not made.

## 9. What was wrong the first time

A project like this is mostly a record of corrections. The ones so far, each in the ledger
(`experiments/ledger.jsonl`):

1. **The first questions had an answer key written by an agent**, and the questions all the models "missed"
   pointed at the key, not the models. The answers are now computed from stated facts.
2. **The first search flagged a huge effect** in the `holds` world for Gemma 3 4B. It was a constant Yes. The
   base-task rule (section 2) came from this.
3. **"Constant Yes" was itself too coarse**: a depth sweep showed Yes is reserved for people who had been given
   the thing; the first holder gets a correct No.
4. **"Order scenes hold to ten steps" was true only when the facts are stated in order.** Shuffle the sentences
   and every model drops; this real scene's right answer is Yes, and six of eight models said No:
   "Mo is taller than Nia. Pia is taller than Hana. Chen is taller than Pia. Hana is taller than Mo. Nia is
   taller than Jun. Is Pia taller than Nia?"
5. **The "unused inner signal" was the layout of the text** (section 5).
6. **"Receiving counts as having" was too simple** (section 4).
7. **The benchmark's top score was one unreadable wording** (section 8).

Each step made the claim smaller and better supported.

## 10. Limits

- Small, quantised models; short scenes in English; three worlds; one sentence shape for most conditions.
- Most results are marked *exploratory* in the ledger: no thresholds were set beforehand. Only the search's
  established failure types and the benchmark have fixed thresholds.
- A model run through Ollama and the same model's open weights read through PyTorch are different subjects and
  are never pooled.
- The inside studies read one position (where the answer is written) in two models.
- Nothing here says a model is good or bad in general, and nothing has been tested on safety behaviour. All
  questions are harmless by design.

## 11. Where to go next

- **Run it in two minutes, no GPU:** `python3 -m pytest -q` (38 tests), then
  `python3 experiments/hunt.py toy /tmp/toy`, which runs the whole search on a made-up subject with three planted
  failures and finds exactly those.
- **How the project is organised, and what is open:** [project.md](project.md).
- **The data:** [eireford/knows-or-cares](https://huggingface.co/datasets/eireford/knows-or-cares) on Hugging
  Face (tables `pairs`, `pair_answers`, `failure_types`, `benchmark`, `benchmark_scores`, and the record of every
  run in `runs`).
- **The vocabulary**, tied to the standard terms: [terms.md](terms.md). **The design rules:**
  [design-principles.md](design-principles.md). **Related published work:**
  [research-related-work.md](research-related-work.md), [research-entity-tracking.md](research-entity-tracking.md).
