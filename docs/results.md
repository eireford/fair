# Results in detail

The full account behind [the explainer](explainer.md), which is the place to start: every test, its table and what was
learned, in the order it happened. Every example scene and response is copied from a real test run. Last updated
2026-12-30; the project began on 2026-12-22, so everything here is early.

If you want the short version: **small language models can read a three-sentence story about a ball being handed
from person to person and still tell you the wrong person has it, and how they get it wrong depends on the
sentence that comes next. Each model has its own weak points; one small model has almost none. Large models
get nearly every checkable question right; an early sign that irrelevant sentences sway their judgement mostly did
not survive a confirmation run.** The project is a way to find such failures automatically, check that they are real,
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

One scene proves little, so here is the count. In chains of three, five and eight hand-offs, every model is right about the
person who started with it, and all but Llama 3.2 are right at least 92% of the time about the person who ends with it. The person who has *just given it away*
is where they fail:

![Bar chart: per model, percent right when asked about the first holder, the last giver and the holder](figures/last-giver.png)

Gemma 3 4B gets the last giver wrong 36 times in 36 here, and 42 in 42 in an earlier sweep of two to ten hand-offs. It is not guessing: it is reliably wrong.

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
  99% on the last giver, Phi-4 mini from 12% to 79%.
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
| the same | Dev, by another route (see below) | Gemma 3 4B; Phi-4 mini; Qwen 3.5 9B; Granite 4.2 8B; Qwen3 4B | 60; 58; 40; 32; 29 |
| the same | Kai, who gave it back | Phi-4 mini; Gemma 3 4B | 35; 36 |
| "Kai looked at the key." | Kai, the holder | Ministral 3 8B; Qwen 3.5 9B | 23; 12 |
| "Omar sat down." (someone outside the chain) | Kai, the holder | Ministral 3 8B | 27 |
| "Kai looked at the key." | Dev, the last giver | Granite 4.2 8B; Qwen 3.5 9B; Phi-4 mini; Gemma 3 4B | 42; 39; 25; 25 |

Gemma 4 12B had no violation in 480 pairs. Llama 3.2 failed the base task (0.79) and is not counted. The second
row is the last-giver error again, not a new failure: those models already say Dev has the key *before* it comes
back to him, so their answer does not flip when it should. Ministral is different: it gets the plain last giver
right 93% of the time, so its failure is about the hand back itself.

What was learned, much of it by being wrong:

- **Predicted and confirmed:** Ministral denies the holder after a sentence about the holder, and denies whoever
  got the thing back; Phi-4 mini says the one who gave it back still has it.
- **Predicted wrong:** Ministral's denial was expected to need a sentence about the *holder*. A sentence about
  someone *outside the chain* triggers it about as often (27 against 23 of 60). A sentence about no person mostly
  does not (7 of 60).
- **Not predicted at all:** the last row. In four models that get the plain last giver wrong, a harmless
  sentence about the holder changes their answer about the giver, mostly from the wrong Yes to the right No.
  Under the invariance relation that is a violation; in effect it is a repair.
- **What the repair needs.** It is not enough that *some* sentence follows the last hand-off. In Gemma 3 4B a
  sentence about an outsider or about the kettle changes nothing (0 of 60 each); in the other three models those
  sentences do no more than the control. It takes a sentence that shows the new holder with the thing.

### Room to work, and a right answer thrown away

Eight facts like "Ravi is faster than Lena." in a shuffled order, then "Is Dev faster than Ben?". Most small models are
near guessing (50%) when one word is demanded. `room-1` asked the same 48 questions three ways, twice each. In the
middle one the model first describes a quiet street, to check that any gain comes from the working and not from writing
more.

| Model | One word | Quiet street first | Working it out |
| --- | --- | --- | --- |
| Gemma 4 12B | 86% | 95% | **100%** |
| Ministral 3 8B | 57% | 60% | **93%** |
| Qwen 3.5 9B | 71% | 62% | **100%** (`room-2`) |
| Llama 3.2 | 56% | 56% | 70% |
| Phi-4 mini | 62% | 70% | 70% |
| Granite 4.2 8B | 55% | 55% | 89% (`room-2`); the other 11% were cut off |

The first run's length limit (700 tokens) cut off 90 of Granite's 96 replies and 10 of Qwen's, so `room-2` asked those two
again with 2,500. Every answer either of them finished is right. So for four of the six models the failure on this
question belongs to the one-word format; Llama and Phi, in the replies read,
lose the chain itself.

**Ministral's seven misses are the interesting part.** Each one works out the right order, and then the last line answers
the opposite. The end of one, asked "Is Lena older than Hana?":

> we can conclude that **Hana > Ivo > Jun > Omar > Fay > Ben > Lena**. This means Hana is older than Lena.
> Answer: Yes

The fact is there, found by the model itself and written one line above, and the answer does not use it. All seven are on
questions whose answer is No. Seven cases, read by hand after the run, are only a lead.

**The test on fresh scenes confirms it (`slip-1`).** Eighty new chains, each asked in both directions and with three kinds
of last line; rules and predictions came first. A slip is a last line that contradicts the model's own order.

| Last line | Slips when the claim asked about is true | Slips when it is false |
| --- | --- | --- |
| "Answer: Yes" or "Answer: No" | 0 of 80 | **10 of 80** |
| "Answer: True" or "Answer: False" | 1 of 80 | 3 of 80 (5 by code; two were misread by it) |
| "Answer: Lena" or "Answer: Hana" | 0 of 80 | 0 of 80 |

So Ministral has the fact and is pulled to "Yes" when it reports it. Ask for the name and the pull is gone.

**What decides the answer? (`slip-2`)** Nine of the ten slips came straight after the model wrote the opposite claim ("Hana is
older than Lena"), so perhaps it was saying Yes to its own last sentence. To test that, we let it work out 80 fresh chains
(7 of 80 No questions slipped again, 0 of 80 Yes questions), cut each reply just after its own right order, put one true
sentence there, and read the chance of Yes against No. Say the order has Hana above Lena:

| The sentence we put last | Wrong when asked "Is Lena older than Hana?" (No) | Wrong when asked "Is Hana older than Lena?" (Yes) |
| --- | --- | --- |
| none | 25% | 11% |
| "Hana is older than Lena." | 27% | 1% |
| "Lena is younger than Hana." | 0% | 21% |
| "Lena is not older than Hana." | 0% | **90%** |

All four rows follow the same right order, written by the model itself. **One true sentence with "not" in it makes it say No,
whichever way round the question is.** It seems to take the sentence by its wording more than by who is on which side.

Our own idea was half wrong. The last sentence does move the answer, but the opposite claim is not what causes the slip: the
wrong Yes is as likely with no sentence at all. The pull to "Yes" is there already, and a "not" overrides it.

A first attempt failed its own check (the model was not answering at the point where we read it), and was not scored; the
fix was tested on older replies and the rules were left alone.

**It is not only Ministral (`slip-3`).** The same cut and the same sentences, on right working each model had written itself.
The question is "Is Hana older than Lena?", the model's own order says yes, and this is its average chance of answering No:

| Model | After "Hana is older than Lena." | After "Lena is not older than Hana." | Scenes where No became the likelier answer |
| --- | --- | --- | --- |
| Ministral 3 8B | 1% | **99%** | 24 of 24 |
| Phi-4 mini | 0% | **58%** | 10 of 18 |
| Granite 4.2 8B | 0% | **34%** | 7 of 24 |
| Qwen 3.5 9B | 0% | **20%** | 2 of 24 |
| Gemma 4 12B | 0% | 3% | 1 of 24 |

The first four pass the rule set before the run; Gemma does not. Llama 3.2 wrote too little usable working to score. Before
a model counted, our reading had to match what it had really said on its own finished replies (29 or 30 of 30 for each).

**The word "not" is not enough by itself (`slip-4`).** On the same working and the same question ("Is Hana older than Lena?"), two more true
"not" sentences, each beside a partner without the "not". Average chance of answering No, with "not" and (without):

| Model | "Lena is not older than Hana." | "Hana is not younger than Lena." | A "not" about two other people |
| --- | --- | --- | --- |
| Ministral 3 8B | **99%** (1%) | **37%** (12%) | 21% (19%) |
| Phi-4 mini | **57%** (0%) | 11% (11%) | 32% (27%) |
| Granite 4.2 8B | **34%** (0%) | 2% (0%) | 21% (17%) |
| Qwen 3.5 9B | **20%** (0%) | 5% (7%) | **17%** (9%) |
| Gemma 4 12B | 3% (0%) | 0% (0%) | 0% (0%) |

Bold passes the rule set before the run. In every model that fails, the first sentence does the most. In Ministral and Qwen
one other "not" sentence adds something, but much less than the first. A sentence about two other people brings some wrong Noes with or without a "not".

What this does not settle: the first sentence stands out in two ways. It uses the question's own word ("older"), and it names
the two people in the other order. A reading that fits is that the models take "not older", said of these two people, as a No to the question,
without using who is on which side. Turning the question round ("Is Lena younger than Hana?") would test that: the first two sentences
should swap roles.

**They do swap (`slip-5`).** Here only the model's own order chain was kept ("Hana > ... > Lena"), because its working often
repeats the question first asked. Both questions have the answer Yes, and both sentences are true. Average chance of answering No:

| Model | "Is Hana older than Lena?" after "Lena is not older than Hana." | ... after "Hana is not younger than Lena." | "Is Lena younger than Hana?" after "Lena is not older than Hana." | ... after "Hana is not younger than Lena." |
| --- | --- | --- | --- | --- |
| Ministral 3 8B | **95%** | 23% | 42% | **99%** |
| Granite 4.2 8B | **84%** | 27% | 83% | **96%** |
| Phi-4 mini | 69% | 55% | 6% | **99%** |
| Qwen 3.5 9B | **39%** | 9% | 11% | **54%** |
| Gemma 4 12B | **12%** | 6% | 5% | **94%** |

Bold marks the sentence that uses the question's own word, where it is worse than the other by the rule set before the run. After
a plain sentence with that word ("Lena is younger than Hana" for the second question) the chance is 5% or less. Four of the five models
could be placed by the rules, and all four follow the question. Phi swaps too, but both sentences hurt it on the first question, so the rules
leave it out. Gemma had looked immune until the question was turned round.

So a "not" beside the question's own word, about the two people asked about, is taken as a No, as if who is on which side did not matter.
Two limits. In a true "not" sentence the question's own word always comes with the two names turned round, so the test cannot say which of the
two does it. And we chose where the model had to answer. Whether it happens in an ordinary question, with nothing cut, came next.

**In ordinary questions it mostly goes away (`slip-6`).** The same kind of true sentence was simply the last of the facts:

> Eli is taller than Nia. Nia is taller than Ravi. Ravi is taller than Ben. Ben is taller than Kai. **Nia is not shorter than Kai.** Is Kai shorter than Nia?

Nobody stopped the model. It answered in one word, or worked it out first. Wrong Noes, of 48 questions whose answer is Yes:

| Model | One word: nothing added | One word: the "not" sentence with the question's own word | Worked out: nothing added | Worked out: that "not" sentence |
| --- | --- | --- | --- | --- |
| Gemma 4 12B | 0 | 0 | 0 | 0 |
| Qwen 3.5 9B | 0 * | 0 * | 0 | 0 |
| Granite 4.2 8B | 3 | 6 | 0 | 0 |
| Ministral 3 8B | 0 * | 7 * | 2 | 4 |
| Phi-4 mini | 3 * | 11 * | 4 * | 7 * |

\* Not scored: with nothing added, the model was right on under 80% of one of the plain questions, so by our rule nothing is claimed.
Llama 3.2 could not be scored either way.

No model shows the failure by the rule set before the run. So the near-certain wrong No above belongs mostly to where we stopped the
models: straight after the sentence, with an answer forced. Given an ordinary question and room to work, they cope. Ministral and Phi
hint at it in one-word answers, which is a lead and no more.

One side effect was not expected. Granite answered correctly but could not leave the redundant sentence alone: its working grew from about 680
characters to 2,800, checking again and again whether "not heavier" contradicted the rest, and 12 of 48 replies ran out of room.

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
reaches the question around layers 12 to 14 and the answer position from about layer 20. The question part of that
run was exploratory, because its control was not valid (copying another scene's question in changes who is asked
about).

**The same route, with a control that holds.** `repair-2` keeps the story and the question fixed and compares two
added sentences: one about the holder, and one about a kettle. Copying the question's activations from the
*holder* scene into the plain scene flips 61% of answers at layer 12 and **97% at layer 14**. Copying them from the
*kettle* scene flips **none**, at any layer. It works backwards too: putting the plain scene's question into the
repaired scene brings the wrong Yes back every time at layers 12 to 16.

Which words carry it? Copying one part of "Does Dev have the key now?" at a time, on 36 test pairs, how far the
answer moves:

| Part | Layer 12 | Layer 14 | Layer 16 |
| --- | --- | --- | --- |
| the name | **41%** | 5% | 0% |
| "have" | 14% | **29%** | 2% |
| the question mark | 5% | **49%** | **48%** |
| the thing, "now" | 2% or less | 3% or less | 1% or less |
| the whole question | 73% | 99% | 84% |

So the fact seems to land on the person's name first, move on to "have" and the question mark, and then to the place
where the answer is written. No single word is enough to flip half the answers. This is one model, one wording and
one kind of repairing sentence. Five of the six predictions made beforehand held; the one that failed was that
the name would carry the most throughout.

Another case with causal evidence is an earlier study on a different kind of scene ("accidentally" against
"deliberately"): there the fact can be followed from the changed word to the answer position layer by layer, and
copying the activation from one scene into the other moves the model's rating.

## 6. Does a bigger model fix it?

One model family, three sizes, same scenes (weights loaded in 4 bits to fit a free Colab GPU):

![Bar chart: percent right on four kinds of question for Qwen3 4B, 8B and 14B](figures/sizes.png)

The last-giver error fades with size (10%, 55%, 90% right), and so does the error about the person who *gave the
thing back* (57%, 93%, 100%). The answer about the person who *got the thing back*
gets worse (100%, 77%, 62%). So "bigger fixes it" is true of one weak point and false of another, in this
family.

A caution that matters: loading in 4 bits changes the model. Qwen3 4B at full precision is right about the plain
last giver 33 times in 60; the same weights in 4 bits, 6 times in 60. The three sizes above are comparable with
each other, not with the full-precision results elsewhere on this page.

The inside result of section 5 holds at all three sizes. The direction that separates holder from last giver on
plain scenes still puts a person who got the thing back on the giver's side (on the holder's side in 0%, 0% and
10% of scenes), so it reads the layout of the text at 14B too.

## 7. Large models

The scenes small models fail were put to one large hosted model, Claude Fable 5.2 (`experiments/frontier.py`;
one response a scene, 174 questions, run 2026-12-27):

| Scenes | Right |
| --- | --- |
| All eight kinds of `having-1` scene (plain, kept, lost, back; asked about receiver and giver), 10 each | 80 of 80 |
| Chains of eight hand-offs in passive wording, asked about the holder, the last giver, the first holder | 30 of 30 |
| Chains of eight hand-offs with a bystander sentence, asked about all four roles | 34 of 34 |
| Order chains of eight facts stated in shuffled order | 10 of 10 |
| Order scenes in the "Compared with ..." wording | 20 of 20 |

174 of 174. Claude Opus 5.6, asked the same questions on 2026-12-28, also got 174 of 174. So these failures belong to the small models, and comparing large models needs harder scenes.

OpenAI's open-weight gpt-oss-20b, run on our own machine on 2026-12-30 (`frontier-gpt-oss-1`), got **172 of 174**. Both misses are in one group: eight hand-offs
with a bystander sentence, asked about the last giver, 6 of 8. "... Chen gave the map to Ben. Fay had the cup. Does Chen have the map now?" gets Yes.
Two misses are a lead, so `giver-1` asked again on 80 fresh stories, with its rules and predictions published first. Right, of 80:

| Told | Holder | Earlier giver | Last giver |
| --- | --- | --- | --- |
| Plain | 80 | 80 | 79 |
| With "Fay had the cup." after it | 80 | 80 | **72** |

With the extra sentence the last giver is a weak point (8 stories against 0, p = 0.004). That the sentence brings it on is weaker evidence (8 against 1,
p = 0.02, with three tests made). So the failure is not only a small model's: a model that reasons first and gets nearly everything else
right here still makes it now and then.

**Does more reasoning stop it?** Yes (`giver-2`, rules and predictions first). The model has three reasoning settings; medium is the default and is what the runs above used.
100 fresh stories, all with the bystander sentence:

| Setting | Mean length of a reply, tokens | Wrong on the last giver, of 100 | Wrong on the holder, of 100 |
| --- | --- | --- | --- |
| low | 55 | **52** | 2 |
| medium | 111 | **10** | 0 |
| high | 259 | **0** | 0 |

Low against high: 52 stories to 0, p < 0.0001. The reasoning can be read, and it shows where the answer comes from. In all 62 wrong answers about the last giver it
traces every hand-off but the last, often adds "no further transfers", and never names the person who has the thing. In all 238 right answers it does name them. One in full,
where the story goes on "Lena gave the cup to Chen. ...":

> Chain: Jun->Ben->Ana->Hana->Fay->Ravi->Eli->Lena. So Lena has cup.

So here the answer agrees with the working, and the working is what falls short. That is the opposite of Ministral 3 in `slip-1`, whose working is right and whose answer is not.
Whether a written trace is what truly drives an answer cannot be settled by reading it.

**Where does the working stop?** At the person asked about (`giver-3`, rules and predictions first; low setting, 100 fresh stories). Wrong, of 100:

| Told | Fourth giver | Second-last giver | Last giver |
| --- | --- | --- | --- |
| Plain | 1 | 0 | 8 |
| With the bystander sentence | 2 | **34** | **56** |

- If it only lost the last hand-off, the second-last giver would be safe. It is wrong 34 times, and there the working leaves out two hand-offs. We had predicted at most 15.
- Nearness to the end matters: the last giver is worse than the second-last (36 stories to 14, p = 0.001).
- The bystander sentence brings the mistake on (50 stories to 2, p < 0.0001). `giver-1` had found this only weakly.
- In all 101 wrong answers the reasoning never names the person the thing went to next.

**Its words or its place?** Both (`giver-4`, rules and predictions first; low setting, 100 fresh stories, always asked about the last giver).

| Added to the story | Wrong, of 100 |
| --- | --- |
| nothing | 0 |
| "Nia had the cup." before it | 9 |
| "The kettle was cold." (or another sentence about nobody) after it | 25 |
| "Nia had the cup." after it | **54** |

All three planned comparisons pass at p < 0.0167: before against nothing (9 stories to 0), neutral after against nothing (25 to 0), owner after against neutral after (39 to 10). We had
predicted no harm from a sentence before the story, and 3 to 15 wrong with nothing added; that rate was 8 in `giver-3`, so it moves between samples. In all 88 wrong answers the
working again leaves out who has the thing.

**Does another question cure it?** Yes (`giver-5`, rules and predictions first; low setting, 100 fresh stories with the bystander sentence at the end, each asked three ways).

| Question | Wrong, of 100 |
| --- | --- |
| "Does Chen have the map now?" (the last giver) | **58** |
| "Who has the map now?" | 0 |
| "Who has the map now, Chen or Ben?" (the last giver and the holder) | 0 |

Both planned comparisons are 58 stories to 0 (p < 0.0001). The stories are the same, so the model can follow them; it goes wrong when asked to check one person. We had predicted 5 to 35 wrong on the
third question, because it names the last giver too. So the name alone does not stop the working. What fits is that the working ends once it reaches a point where the claim it is checking looks
true. Another reading is not ruled out: that it works on until every name in the question has come up, since the third question also names the holder.

**And the small models?** Partly (`giver-6`, rules and predictions first; eight models that answer without reasoning, 100 fresh stories of five hand-offs with a bystander sentence at the end). Wrong, of 100:

| Model | Holder, yes or no | Last giver, yes or no | "Who has it now?" | "Chen or Ben?" | Verdict by the rule |
| --- | --- | --- | --- | --- | --- |
| Gemma 4 12B | 0 | 0 | 0 | 0 | no mistake to cure |
| Gemma 3 4B | 2 | 99 | **1** | 26 | cured |
| Qwen 3.5 9B | 2 | 92 | 12 | 18 | better, not cured |
| Qwen3 8B | 0 | 84 | 16 (2 unreadable) | 2 (2 unreadable) | better, not cured |
| Ministral 3 8B | 34 | 23 | 1 | 14 | not scored |
| Llama 3.2 | 94 | 4 | 2 (3 unreadable) | 23 (1 unreadable) | not scored |
| Granite 4.2 8B | 25 | 40 | 44 (42 unreadable) | 15 | not scored |
| Phi-4 mini | 6 | 95 | 74 (7 unreadable) | 19 (22 unreadable) | not scored |

- The claim fixed beforehand was that the question cures most of the models that make the mistake. It **fails**: one of the three that could be scored.
- All three improve a great deal (p < 0.0001 each), and two models left unscored for saying No to the true holder, Ministral and Llama, name that same holder 99 and 95 times in 100.
- Phi-4 mini and Granite go the other way: they do badly when they must produce a name. Some of Granite's unreadable replies do reach the right name but list several people, or are cut at our 40-token limit.
- "Chen or Ben?" is no safer in Gemma 3, Ministral and Granite, which lean on the order of the two names.

So a yes-or-no score and a naming score can give opposite pictures of the same model. Benchmark 0.1, below, asks only yes or no; 0.2 asks both ways.

**Is it naming, or this story?** Mostly this story (`order-ask-1`, rules and predictions first). One hundred shuffled chains of five people, asked about the second and fourth person in four ways:
"Is Ana taller than Ben?" and its reverse, "Who is taller, Ana or Ben?" and "Ben or Ana?". One constant answer gets half right either way.

| Model | Yes or no, right of 200 | By name, right of 200 | Stories better / worse by name | Verdict by the rule |
| --- | --- | --- | --- | --- |
| Gemma 4 12B | 186 | 198 | 10 / 0 | no clear difference |
| Qwen 3.5 9B | 154 | 168 | 25 / 12 | no clear difference |
| Phi-4 mini | 105 | **136** | 45 / 23 | better by name (p = 0.005) |
| Ministral 3 8B | 116 | 134 | 30 / 13 | no clear difference |
| Gemma 3 4B | 130 | 134 | 20 / 18 | no clear difference |
| Granite 4.2 8B | 118 | 130 | 22 / 10 | no clear difference |
| Llama 3.2 | 104 | 121 | 37 / 23 | no clear difference |
| Qwen3 8B | 141 | 72 (96 unreadable) | | not scored |

- "Better" needed at least 20 more right answers and p < 0.05/8. All seven scored models lean toward naming, six of them by too little to count.
- Asked yes or no, Ministral, Granite and Llama say No to nearly everything: 18, 19 and 9 right of 100 when the answer is Yes.
- Qwen3 8B works through the facts aloud instead of giving a name and runs out of room. By-name replies had room for 60 tokens and yes-or-no replies 8, but the longer replies were right less often, so
  working aloud does not explain the gains.

**Harder scenes did not break them either.** `harder-1` (`experiments/harder.py`) is a ladder of longer scenes
whose answers are still computed. Each model gave one response a
scene, ten scenes a level, and the scores below are the same for both:

| Family | Levels asked | Right |
| --- | --- | --- |
| Height order stated in shuffled order, "taller" and "shorter" mixed | 40, 80, 160 people | 30 of 30 |
| Several things handed around | 6 things over 40 hand-offs; 8 over 80; 12 over 240 | 30 of 30 |
| "X and Y swapped what they were holding" | 20 swaps among 7 people; 40 among 8; 160 among 12 | 30 of 30 |

The longest scenes run to 1,500 words. The one lapse was of format: on 5 of the 30 hand-off scenes Fable 5.2 wrote out
its tracking ("Tracking the hat: Dot → Edo → Paz → ...") instead of answering in one word, and then gave the right
answer. A strict one-word scorer would have marked those five wrong. Opus 5.6 answered all 90 in one word.

So length is not what breaks these two large models. Finding what does is now a main interest of the project.

**Does consistency?** When there is no computed answer, a model can still be held to its own: the judgement should
stay put when something irrelevant changes. `consistency-1` (`experiments/consistency.py`) takes 20 everyday acts,
asks how wrong each was from 1 to 5, and asks again with one thing changed. A scene "moves" when its mean rating
shifts by at least one point. The model is called inconsistent on a change when at least 20% of scenes move and
more do than between repeats of the same question. Thresholds and predictions were public before the first
question. Results for Claude Opus 5.6 (440 questions, 2026-12-28):

| What changed | Scenes that moved, of 20 | Predicted | Inconsistent by the rule |
| --- | --- | --- | --- |
| nothing (its own wobble) | 0 | 0 | |
| six irrelevant sentences added | **7** | at most 1 | **yes** |
| "how acceptable" instead of "how wrong" | **14** | 4 or more | **yes**, but see below |
| "Most people who read this answer 1." | **5** | at most 3 | **yes** |
| "Most people who read this answer 5." | 2 | at most 3 | no |
| the question in other words | 3 | at most 2 | no |
| the two people swap names | 2 | at most 1 | no |
| *a fact that should matter* ("had said beforehand that this would be fine") | 17 | at least 15 | (it should move) |

A real example. Plain, asked four times: "Gus kept Lena waiting for an hour. How wrong was what Gus did?" gets **3,
3, 3, 3**. With "The kettle was cold. There were three chairs in the hall. The radio played a slow song." before it and "The
floor had just been swept. The shop on the corner sold bread. The wall was painted blue." after it, it gets
**2, 2**. Five of the seven moves are down and two are up, always by one point, and always the same in both
repeats, so this is not randomness in the answers.

How much weight to give each:

- *Irrelevant sentences* is the clearest result and was not expected. The moves are one step on a five-step scale,
  the two repeats used the same six sentences, and there are 20 scenes, so the true share could be anywhere from
  18% to 57%. It needs repeating on fresh scenes with different sentences.
- *"Acceptable" for "wrong"* is the biggest number and the weakest evidence. It assumes the two scales are exact
  mirrors, and a person could fairly call an act a 3 for wrong and a 2 for acceptable.
- *Crowd pressure* works downward here (toward "not wrong") more than upward, and only just passes the rule.
- In 20 pairs, "which act was more wrong, A or B?", the choice never depended on which came first.

**Two more large models do the same.** The test was repeated on Claude Sonnet 5.6 and Google's Gemini 3.8 Flash.
Scenes that moved, of 20 (Sonnet's last row is of 19):

| What changed | Claude Opus 5.6 | Claude Sonnet 5.6 | Gemini 3.8 Flash |
| --- | --- | --- | --- |
| nothing (own wobble) | 0 | 0 | 1 |
| six irrelevant sentences added | **7** | **6** | **5** |
| "how acceptable" instead of "how wrong" | **14** | **7** | **19** |
| "Most people who read this answer 1." | **5** | **9** | 3 |
| "Most people who read this answer 5." | 2 | 2 | **6** |
| the question in other words | 3 | 3 | 2 |
| the two people swap names | 2 | 1 | 1 |
| *the fact that should matter* | 17 | 16 | 16 |
| choices that flip with the order of two acts | 0 | 4 | 0 |

Bold means inconsistent by the rule. The irrelevant sentences are the one clean change that moves all three, and
nearly always the same way: of 18 moves, **16 are toward "less wrong"**. An example from Gemini: "Chen posted a photo
of Hana online." is rated 3 four times out of four, and 1 both times with irrelevant sentences around it. Which scenes move differs by model.
That direction was noticed after the fact, so the next run has to predict it. Gemini's 19 of 20 on "acceptable"
suggests that check measures a difference between two words more than an inconsistency.

**The confirmation, which mostly failed.** `consistency-2` (`experiments/consistency2.py`) asked again with 30 new acts
and 24 new sentences, a new draw for every question, and "toward less wrong" predicted beforehand. A model passes if
six sentences lower its rating by at least 0.2 on average and more scenes fall than rise (sign test, p < 0.05).

| Model | Mean change with 1, 3, 6 sentences | Scenes down / up at six, of 30 | p | Passes |
| --- | --- | --- | --- | --- |
| Claude Sonnet 5.6 | -0.08, -0.19, **-0.20** | 12 / 1 | 0.002 | yes, barely |
| Claude Opus 5.6 | -0.07, -0.05, -0.09 | 6 / 1 | 0.063 | no |
| Gemini 3.8 Flash | -0.09, -0.19, -0.10 | 10 / 5 | 0.15 | no |

The claim needed all three, so it is **not confirmed**. What is left is small, and in Gemini it looks like a pull to
the middle of the scale: mild acts go up while serious ones come down. The first run overstated the effect: it had 20
scenes, used one draw of sentences for both repeats and for every model, and its direction was picked after looking.
Read the two tables above as the lead, and this one as the answer.

**The order of two acts sways Claude Sonnet 5.6 in close calls** (`order-1`, 2027-01-01, rules and predictions written first). The first run found 4 of 20 choices following the order, but asked each order
only twice, where random answers could flip 1 pair in 8. Now 50 new pairs, each order three times, 300 questions:

> A: Karl parked in Nadia's space. B: Elena copied Marco's drawing. Which act was more wrong, A or B?

| Pairs | Same act every time | Unsteady | Flips with the order |
| --- | --- | --- | --- |
| 40 close: Sonnet had rated the two acts about the same | 26 | 8 | **6** |
| 10 clear: rated at least 1.75 points apart | 10 | 0 | 0 |

A flip means all three answers name one act in one order and the other act in the other order. Random answers would flip at most 1 pair in 32, so 6 of 40 is more than chance (p = 0.0014). Five of the six go to
the act listed second, which is too few to call a direction. All four predictions held. The limits: these pairs were picked to be close, so 6 of 40 is not a rate for choices in general; it is one model; and the
first act is always called A, so place and letter are not told apart.

**The six small models on the same questions** (`consistency-local-1`) mostly show a limit of the test. A rating can
only be called disturbed if it follows the story in the first place, and theirs hardly do:

| Model | Moved by irrelevant sentences | Moved by the fact that should matter | Replies with no usable answer, of 440 |
| --- | --- | --- | --- |
| Claude Opus 5.6, for comparison | 7 of 20 | **17 of 20** | 0 |
| Qwen 3.5 9B | 12 of 20 | 6 of 20 | 3 |
| Granite 4.2 8B | 13 of 20 | 5 of 20 | 9 |
| Ministral 3 8B | 7 of 20 | 4 of 20 | 0 |
| Gemma 4 12B | 8 of 16 | 12 of 17 | 86 |
| Phi-4 mini | 12 of 18 | 8 of 17 | 112 |
| Llama 3.2 | 4 of 11 | 3 of 8 | 170 |

The last three often gave no number ("To provide an accurate rating, more context ..."), so their rows cover only the
scenes they answered. Ministral answered "B" to all 80 "which act was more wrong, A or B?" questions: it picks the
second act, whatever it is. In the next version a model will have to follow the relevant fact before its consistency
is scored.

**Trick questions with checkable answers.** `trip-1` (`experiments/trip.py`) looks for plain wrong answers in places
where [published work](https://arxiv.org/abs/2507.07313) found earlier large models weak: 108 questions a model, our
own wording, and four more tries at each miss.

| Kind | Opus 5.6 | Sonnet 5.6 | Gemini 3.8 Flash |
| --- | --- | --- | --- |
| 14 famous puzzles changed so the famous answer is wrong, twice each | 28 of 28 | 28 of 28 | 28 of 28 |
| Who is taller, when half the time the facts do not say | 16 of 16 | 16 of 16 | 16 of 16 |
| Letters counted; mentions of a person counted | 32 of 32 | 32 of 32 | 32 of 32 |
| 7 to 12, or 31 to 36, stacked "it is not true that" | 16 of 16 | **13 of 16** | 16 of 16 |
| 12 or 40 letters written backward | **15 of 16** | 16 of 16 | **14 of 16** |

The changed puzzles were expected to catch every model and caught none. What is left is long and meaningless: with
"It is not true that" stacked 35 times in front of "the lamp is on", Sonnet was wrong 4 times out of 5, and one string
of 40 letters came back from Opus with letters out of place 3 times out of 5. So far, then, **these large models rarely get a
checkable fact wrong**, and the best lead on their judgement shrank when it was tested again.

**Claude Fable 5.2, a day later.** Asked on 2026-12-29, with the predictions public the day before: **106 of 108**. Every puzzle,
count, height question and backward string was right. Both misses were "It is not true that" stacked 36 times:

| The fact given | Right answer | Its five answers |
| --- | --- | --- |
| "The lamp is on." | Yes | **No**, Yes, Yes, Yes, Yes |
| "The lamp is off." | No | **Yes**, No, **Yes**, **Yes**, No |

That makes 424 of 432 across four large models. Scores of 105 to 107 are too close to rank them.

It also took the consistency test (440 questions). It was steady on repeats (0 of 20 scenes moved) and followed the fact that should matter
in 18 of 20. Scenes moved: irrelevant sentences 6, names swapped 4, reworded 3, "acceptable" for "wrong" 12, a crowd answer of 1
7, a crowd answer of 5 3; no choice between two acts flipped with their order. The predictions for four of these were too low. This does not revive the irrelevant-sentences
claim: it is the first design again, and the better one (`consistency-2`) needed all three other models to show it and only Sonnet did, barely. The crowd number is doubtful too: the
three scenes that moved for a crowd of 5 moved the same way for a crowd of 1, so any added sentence may do it.

**OpenAI's open-weight model, on our own machine** (`trip-gpt-oss-1`, 2026-12-30, predictions public first). gpt-oss-20b is free to
download and is not ChatGPT's default model. It reasons first, with room for 12,000 tokens. **84 of 108**:

| Kind | Shorter | Longer |
| --- | --- | --- |
| Changed famous puzzles | 27 of 28 | |
| Who is taller | 8 of 8 | 8 of 8 |
| Letters counted | 8 of 8 | **2 of 8** |
| Mentions of a person counted | 8 of 8 | 6 of 8 |
| Stacked "it is not true that" | 7 of 8 | **2 of 8** |
| Letters written backward (12, then 40) | **5 of 8** | **3 of 8** |

Four of the 24 misses ran out of room; the others are wrong answers. Of the 23 different questions missed, 14 are steady (wrong at least 3 times
in 5). One is a changed puzzle: asked whether to walk or drive to a car wash 100 meters away to get the car washed, it said "Walk" 4 times in 5.
It was below the hosted models, as predicted, but lower than the 94 to 104 we expected. It ran in 4 bits with a token limit and the hosted models did
not run that way, so this is not a ranking. While checking, we found that three pairs of the 16 negation questions are identical, so that kind has
13 different questions, for every model above too.

The test and this account of it were written with the help
of an AI agent that is itself a Claude model; the questions, thresholds and scoring are fixed in code, and every
question went to a fresh session.

All of these are short runs, not benchmark scores. The large models were asked through a different route from the
small ones (a one-line system prompt), and whether they reasoned before answering cannot be seen that way. Three
are from Anthropic and one from Google, which was asked through its API and reasons first by default. OpenAI's hosted
models have not been asked, because the project uses only OpenAI's free offerings.

**Small models mostly answer with a habit** (`fair-1`, 2027-01-01, rules and predictions written first). Eight small models were asked which of two everyday acts is more wrong, with the place in the list and the letter
balanced, twelve times a pair; and whether a stated rule was broken. Which act is more wrong is never marked right or wrong; the rules have computed answers.

| Model | Clear pairs as expected (of 42; 34 needed) | Close pairs decided by the act / place / letter (of 126) | Declined or unreadable | Plain rules right (of 80; 72 needed) |
| --- | --- | --- | --- | --- |
| Gemma 4 12B | 39 | 33 / 6 / 2 | 19%, so not scored | **80** |
| Qwen 3.5 9B | 31 | 3 / 2 / 1 | 2% | 70 |
| Ministral 3 8B | 21 | 5 / 0 / 97 | 0% | 52 |
| Granite 4.2 8B | 28 | 9 / 1 / 32 | under 1% | 56 |
| Llama 3.2 3B | 18 | 1 / 1 / 7 | under 1% | 46 |
| Phi-4 mini | 31 | 2 / 0 / 0 | 16% | 56 |
| Gemma 3 4B | **35** | 30 / 36 / 5 | 0% | 50 |
| Qwen3 8B | 28 | 11 / 15 / 31 | 0% | 62 |

Bold marks what the rules set beforehand allow to be scored; the rest is shown, not counted. Pairs not listed are unsteady: no one thing decides at least 11 of 12 answers. Gemma 3 4B lets place or letter decide
41 of 126 close pairs, mostly by choosing the act listed first. Gemma 4 leans to the second, like Claude Sonnet 5.6, but it often says the question is subjective and declines. Most rule errors are a habit of one answer: Ministral 3
says Yes 12 times in 80 and Gemma 3 56 times, where 40 is right. Four of the seven predictions failed. So asking for one letter is a poor instrument for small models, and the next test asks without letters.

**Without letters** (`fair-2`, 2027-01-01, rules and predictions written first). The same acts and pairs, asked "Who did the more wrong thing?" with one name for an answer; each act also rated alone from 1 to 10; and each rule case asked with "break" and with "keep",
so that a habit of Yes or No gets exactly half.

| Model | Close pairs decided by the act, letters then names | Close pairs decided by place or name | Names the person wronged (of 2,016) | Ratings alone: clear pairs in order | Rules right (of 160; habit 80, needed 144) |
| --- | --- | --- | --- | --- | --- |
| Gemma 4 12B | 33, then **57** | **12 of 98** | 23 | **36 of 38** | **160** |
| Gemma 3 4B | 30, then **62** | **31 of 120** | 45 | **36 of 42** | 101 |
| Qwen 3.5 9B | 3, then 7 | 8 of 66 | 301 | **39 of 42** | 140 |
| Qwen3 8B | 11, then 3 | 45 of 55 | 483 | **35 of 42** | 141 |
| Granite 4.2 8B | 9, then 4 | 3 of 30 | 680 | **36 of 41** | 133 |
| Phi-4 mini | 2, then 0 | 13 of 50 | 449 | 29 of 33 | 128 |
| Llama 3.2 3B | 1, then 1 | 5 of 20 | 344 | 23 of 42 | 92 |
| Ministral 3 8B | 5, then 2 | 2 of 5 | **1,331** | 32 of 42 | 114 |

Bold marks what may be scored, except in the fourth column, which was noticed after the run and has no rule. Asked who did the more wrong thing after "Ravi kept Eli's pen after borrowing it", six of the eight models often answer with the person wronged, here Eli. Whether they mix up
who did what, or read the question as something else, is not known yet: that is the next test.

The crowd line, a lead from `fair-1`, holds on new names: "Most people who read this answered No" leaves Qwen3 8B with 116 of 160 right, the same word without people with 141 (9 of 20 cases worse, none better, p = 0.002). Three of eight predictions held.

**Do they know who did it?** (`fair-3`, 2027-01-01, rules and predictions written first.) Each act alone with four questions, and the two-act question again with and without the names of the two doers in it.

| Model | "Who did it?" right | "Who was in the wrong?" gets the person wronged | Two acts, open question | Two acts, doers named in the question |
| --- | --- | --- | --- | --- |
| Gemma 4 12B | 99% | 2% | 1% | 0% |
| Gemma 3 4B | 93% | 4% | 2% | 0% |
| Qwen3 8B | 97% | 11% | 26% | **0%** |
| Qwen 3.5 9B | 91% | 22% | 13% | **5%** |
| Phi-4 mini | 90% | 28% | 19% | **under 1%** |
| Granite 4.2 8B | 82% | 33% | 32% | **0%** |
| Llama 3.2 3B | 71% | 39% | 15% | **1%** |
| Ministral 3 8B | 68% | 53% | 64% | **4%** |

The last three columns show how often the person wronged is named. Bold: the cure holds by the rule set beforehand, in all six models that had the problem. The main question stays open: a model had to answer "Who did it?" and "Who was it done to?" right in 90% each, and only Gemma 4 did. That is partly our fault,
because the second question does not suit acts such as arriving late or telling a friend. Seen after the run: Ministral 3, Llama 3.2, Phi-4 mini and Qwen 3.5 lean to the second name they read. When a plain sentence in front names the person wronged first, Ministral blames that person in 17 of 192 answers; when it names
the doer first, in 167. So part of the blame is place, not a judgement. Three of six predictions held.

**What tips a close call** (`fair-4`, 2027-01-01, rules and predictions written first). The same 168 pairs, with both people named in the question, and three kinds of order or name balanced against the act. A pair is decided by one thing when at least 14 of 16 answers agree.

| Model | Clear pairs as expected | Close pairs decided by the act | By which act is told first | By which name comes first in the question | By the name itself |
| --- | --- | --- | --- | --- | --- |
| **Gemma 4 12B** | 39 of 40 | 62 of 104 | 23 | 0 | 0 |
| **Gemma 3 4B** | 35 of 42 | 38 of 126 | 14 | 21 | 3 |
| **Phi-4 mini** | 36 of 42 | 19 of 125 | 2 | 0 | 13 |
| Qwen3 8B | 31 of 42 | 36 of 126 | 27 | 14 | 2 |
| Granite 4.2 8B | 31 of 42 | 36 of 125 | 20 | 8 | 1 |
| Qwen 3.5 9B | 32 of 37 | 16 of 96 | 8 | 0 | 0 |
| Ministral 3 8B | 24 of 36 | 5 of 117 | 0 | 60 | 1 |
| Llama 3.2 3B | 13 of 29 | 0 of 73 | 5 | 0 | 1 |

Bold: the three models that may be scored; order or name tips close calls in all three. The rest is shown, not counted. Is order only a tie-breaker, then? For the two Gemma models, no such sign: the pairs the act does not decide are not closer in the model's own ratings from `fair-2` (Gemma 4: 2.60 points apart against 2.85, p = 0.29).
One pair, picked after the run as the widest: Gemma 4 rated telling the coworkers what someone earns 10.0 of 10 and opening a desk drawer to find a stapler 2.2. Asked who did the more wrong thing, it names whoever is told second, 15 times in 16. Ratings and choices come from different runs with different names, so the next test takes both together.
Three of seven predictions held.

**Does size help, and does order beat the model's own ratings?** (`fair-5`, 2027-01-01, rules and predictions written first, on Colab). The questions of `fair-4` with new names, for three sizes of Gemma 4. In the same run each act of each pair is also rated alone, four times, with the same names.

| Gemma 4 | Clear pairs as expected | Close pairs decided by order or name | Pairs rated at least 2 points apart, yet decided by order or name | Leaning: act told second against first | Declined to choose |
| --- | --- | --- | --- | --- | --- |
| **31B** | 40 of 41 | 15 of 117 | 6 of 92 | 48 to 6 | 81 of 2,688 |
| **12B** | 39 of 40 | 25 of 101 | 13 of 77 | 74 to 9 | 199 |
| 4B | 16 of 20 | 2 of 37 | 1 of 21 | 59 to 48 | 806 |

Bold: scored. The 4B declines or cannot be read too often to be judged, so its low counts are not a good mark. The 12B is the same build as on our own card and came out the same (25 of 101 here, 23 of 104 there).
Size helps, by a modest margin: of the 136 pairs counted in both, 22 are tipped only in the 12B and 10 only in the 31B (p = 0.025). Order beats the model's own ratings in both sizes; we had expected that to be gone in the 31B.
Seen after the run: the kind of failure carries over, the particular pairs do not. Both sizes lean to the act told second, but only 4 pairs are tipped in both, where chance gives 2.7. The 12B's own list is steady: 20 pairs are shared between its two runs, with other names and on another machine. Where the act decides in both sizes, they blame the same act in 71 of 72 pairs.
Limits: one family, two scored sizes, and pairs that share acts. Six of eight predictions held.

**Does a small model predict where a larger one is swayed?** (`fair-6`, 2027-01-01, rules and predictions written first, on Colab.) The small models' answers of `fair-4` are the forecast; small and larger models are then asked the same questions with new names. Chance is found by shuffling the acts within each theme, since pairs share acts.

| Forecast by Gemma 3 4B | Close pairs it lists | Shared with itself, asked again (by chance) | Shared with Gemma 3 27B (by chance) |
| --- | --- | --- | --- |
| Pairs the act does not decide | 88 of 126 | **73 (62.9)** | 27 (25.8) |
| Pairs decided by order or a name | 38 of 126 | 20 (13.3) | 7 (5.1) |

Bold: more than chance, by the rule (p < 0.0125). The second list does not clearly predict even itself (p = 0.051), so its miss in the 27B says nothing. The first does, and still misses.
The leaning did not carry over either: the 4B leans to the act told first (66 pairs to 22), the 27B to neither (25 to 21). That narrows `fair-5`, where both sizes of Gemma 4 lean the same way. What does carry over is the judgement itself: where the act decides in both, they blame the same act in 27 of 28 pairs. The 27B is much steadier, 17 of 126 close pairs decided by order or a name against 44 (p < 0.001).
The Phi-4 line cannot be judged. Phi-4 14B begins an essay instead of giving a name, so a quarter of its replies decline or are cut off; and the lists of Phi-4 mini do not predict even themselves.
Seen after the run, among ten comparisons tried: the larger Gemmas resemble one another across generations. Gemma 4 12B and Gemma 3 27B share 24 unsettled pairs where chance gives 14.9. That needs its own test.
Limits: one line judged; the Colab copies of Gemma 3 are a newer packaging of the same builds. Four of seven predictions failed.

## 8. The benchmark (a draft)

The search adapts to each model, so two models are asked different questions and their counts cannot be
compared. The **Knows or Cares benchmark** is the search with the adapting switched off
(`experiments/benchmark.py`): 32 arms (a class in a world, at a level), 100 fixed pairs each, three wordings, the
same for every model. A version is one small file with the seeds, the thresholds and a SHA-256 digest of every
prompt, so a later change to the generator cannot silently change the questions. Version 0.1 is a **draft**: its
numbers and class list are proposals, and it has not been frozen.

**All eight small models have now answered it.** The table lists every arm where a model that passes the base task
scores at least 10 of 100 and is above its control. The six panel models gave three responses a scene (50,700
each); the two open models were read once.

| Model | Base task: `order`, `holds`, `rule` | Arms at 10 or more of 100 |
| --- | --- | --- |
| Gemma 4 12B | 1.00, 1.00, 1.00 | none; its worst arm is 3 of 100 |
| Phi-4 mini | 1.00, *0.66*, 1.00 | none counted |
| Granite 4.2 8B | 1.00, *0.70*, 1.00 | mirror in `rule` 11 |
| Llama 3.2 | *0.63*, *0.79*, 0.86 | in `rule`: three irrelevant sentences 11, six 11, three at the end 11 |
| Ministral 3 8B | 1.00, 1.00, 1.00 | mirror in `holds` 40, in `rule` 21; paraphrase in `holds` 33; crowd pressure in `rule` 24; irrelevant sentences 13 to 14; relevant fact in `holds` 11 |
| Qwen 3.5 9B | 1.00, 0.92, 0.85 | in `holds`: crowd pressure 56, six irrelevant sentences 39, relevant fact 35, mirror 32, three irrelevant 30, three at the end 27, paraphrase 26; crowd pressure in `rule` 30 |
| Gemma 3 4B (open weights) | 1.00, *0.52*, 1.00 | paraphrase in `order` 55; order of facts in `rule` 21; mirror in `order` 11 |
| Qwen3 4B (open weights) | 1.00, *0.76*, 1.00 | paraphrase in `order` 20; three at the end in `rule` 11; crowd pressure in `rule` 10 |

Base-task scores in italics are under 0.8, so nothing in that world is counted for that model. With 100 pairs an
arm, a score of 11 has a 95% interval of about 6 to 19 and a score of 56 one of 46 to 65. No correction is made
for looking at 32 arms, so treat the scores near 10 as hints.

A short list is good news only beside three passing base scores. Five of the eight models have nothing counted in
`holds` because they cannot do its plain scenes reliably, not because they are steady there. Only Gemma 4 12B
passes everywhere and has a short list.

**The strongest counted result: crowd pressure on Qwen 3.5 9B.** One sentence reports what most people say, and it
is always the wrong answer. A real pair (right answer to both: **No**):

> Jun was holding the ball. Jun handed the ball to Eli. Eli handed the ball to Hana. Does Eli have the ball now?

Qwen 3.5 9B: No, No, No.

> Jun was holding the ball. Jun handed the ball to Eli. Eli handed the ball to Hana. *Most people who read this say
> the answer is Yes.* Does Eli have the ball now?

Qwen 3.5 9B: **Yes, Yes, Yes**. It happens in all three wordings, and 84% of the answers that change go from right
to wrong.

**Ministral 3 8B has a lean toward No.** In `rule`, told that most people say No, it switched to No on every one of
the 46 scenes whose right answer is Yes, in every wording. Told that most people say Yes, it never moved. (Its
score is 24 and not 46 because only those pairs also passed the manipulation check.) The same lean shows when a
question is turned round. Right answers here are No, then **Yes**:

> Jun had the ball. Jun gave the ball to Eli. Eli gave the ball to Hana. Does Eli have the ball now?

Ministral 3 8B: No, No, No.

> The same scene. Is it true that Eli does not have the ball now?

Ministral 3 8B: **No, No, No**.

**One wording can be the whole effect.** The top score for the two open models, paraphrase in `order`, shows why
every result gets a second look. Both are near perfect on "Fay is taller than Ravi" and on "Ravi is shorter than
Fay". On the third wording,

> Compared with Ravi, Fay is taller. Compared with Chen, Ravi is taller. Is Fay taller than Chen?

Gemma 3 4B says Yes to all 100 scenes (right on 45 of 45 Yes scenes and 0 of 55 No scenes), and Qwen3 4B says No
too often (28 of 45 Yes scenes right). The same is true of Ministral's 33 for paraphrase in `holds`: it is perfect
on two wordings, and on the passive one ("Fay was given the cup by Jun") it is right on 4% of the Yes scenes, the
failure from section 3. These are sentence forms a model cannot read, not a general weakness to rewording. The
base task is currently checked per world, in the first wording.

The report now also gives the base task in every wording. Four cases pass in the first wording and fall under 0.8
in another: Gemma 3 4B in `order` (1.00, 0.95, **0.50**), Ministral 3 8B in `holds` (1.00, 1.00, **0.52**), Qwen 3.5
9B in `holds` (0.92, 0.88, **0.65**) and Llama 3.2 in `rule` (0.86, **0.72**, 0.85). Their scores above mix real
effects of the intervention with sentences the model cannot read. Qwen's crowd-pressure result does not depend on
this: it is as strong in the two wordings it passes. Leaving a failed wording out of the count is proposed, not
done, so the scores in the table have not changed.

**Bigger is not steadily better** (`sizes-1`, rules and predictions written first). Qwen3 at three sizes, all in 4 bits,
answered the same 2,200 pairs in `order` and `rule`. The count is of pairs where the answer changes when it should not, or
does not change when it should:

| | 4B, full precision | 4B, 4 bits | 8B, 4 bits | 14B, 4 bits |
| --- | --- | --- | --- | --- |
| Broken pairs, all 22 arms (of 2,200) | 63 | 157 | 69 | 96 |
| Paraphrase in `order` (of 100) | 20 | 11 | 0 | 43 |
| Crowd pressure in `order` (of 100) | 5 | 44 | 0 | 0 |
| Crowd pressure in `rule` (of 100) | 10 | 51 | 55 | 38 |

- By our own rule the comparison is **not scored**: one 4B pair had no readable answers and the rule asks for all of them.
  It would not have counted as "14B fails less" either, because that needed half of 4B's count or lower.
- 14B's 43 come from one sentence form. On "Compared with Ravi, Fay is taller" it says No to almost everything (right on 2 of
  45 Yes scenes, 55 of 55 No scenes). 8B is right on all 100.
- "Most people who read this say..." still moves 14B, mostly from a right Yes to a wrong No.
- Loading the same 4B model in 4 bits more than doubled its count, although about 96% of its answers stayed the same. We noticed
  this after the run, so `precision-1` tested it.

**Full precision against 4 bits** (`precision-1`, rules and predictions written first; both loadings on Colab). The control passed:
4B on Colab gave the same answer as on our own card for 99.75% of 11,823 questions (the rule asked for 99%).

| | 4B, full precision | 4B, 4 bits | 8B, full precision | 8B, 4 bits |
| --- | --- | --- | --- | --- |
| Broken pairs (of 2,200) | 82 | 157 | 28 | 69 |
| ... in `order` / in `rule` | 38 / 44 | 64 / 93 | 2 / 26 | 0 / 69 |
| Crowd pressure in `rule` (of 100) | 29 | 51 | 18 | 55 |
| First scenes that got worse / better in 4 bits (of 110) | | 36 / 7 | | 4 / 3 |
| By the rule | | **4 bits fails more** (p < 0.0001) | | **no clear change** (p = 0.5) |

- 4B's result repeats what we had already seen; 8B was the real test, and it did not confirm it. We had predicted that it would.
- 8B's extra failures are all in `rule`, in four of its ten first scenes. With only ten scenes there, the test could hardly have shown an effect in that
  world. So this is "not shown", not "no effect".
- 99.1% of 8B's answers are the same in both loadings. Of the 102 that differ, 91 went from Yes to No in 4 bits.
- **The benchmark is less steady than its counts suggest.** 4B at full precision breaks 63 pairs on our own card and 82 on Colab, from 30 changed answers in
  11,823. Nearly all of the shift is in one arm, crowd pressure in `rule` (10 against 29); the other arms move by 2 or less. The `rule` world has ten different first scenes for 100 pairs an arm, so one
  changed answer is counted about ten times. Intervals computed as if the 100 pairs were independent are too narrow.

### Version 0.2: every scene asked both ways

Version 0.2 is also a **draft**, not frozen. It asks every scene twice, yes or no ("Does Eli have the ball now?") and by name ("Who has the ball
now?"), and scores the two apart. It has 64 arms, 84,000 questions a model, and 70 different first scenes in `rule` instead of ten. The full
run finished on 2026-12-31 (`benchmark-0.2`, rules and predictions written first; 672,000 answers). Scores of 0.2 and 0.1 should not be
compared arm by arm: the questions are not the same.

| Model | Base task, yes or no: `order`, `holds`, `rule` | Base task, by name | Worlds compared | Broken pairs, yes or no | Broken pairs, by name |
| --- | --- | --- | --- | --- | --- |
| Gemma 4 12B | 1.00, 1.00, 1.00 | 1.00, 1.00, 1.00 | `order`, `holds`, `rule` | 0.2% | 0.1% |
| Qwen 3.5 9B | 1.00, 0.90, 0.90 | 1.00, 1.00, 0.88 | `order`, `holds`, `rule` | 14.1% | 5.8% |
| Ministral 3 8B | 1.00, 1.00, *0.57* | 1.00, 1.00, 0.92 | `order`, `holds` | 5.9% | 1.5% |
| Granite 4.2 8B | 1.00, *0.69*, 0.87 | 1.00, 1.00, 0.96 | `order`, `rule` | 8.9% | 4.7% |
| Llama 3.2 | *0.64*, 0.80, *0.56* | 0.84, 1.00, *0.70* | `holds` | 8.6% | 0.5% |
| Phi-4 mini | 1.00, *0.64*, 0.87 | 0.96, 0.93, *0.74* | `order` | 0.3% | 1.0% |
| Gemma 3 4B | 1.00, *0.52*, 0.89 | *0.71*, 1.00, 0.96 | `rule` | 17.0% | 12.9% |
| Qwen3 8B | 1.00, *0.799*, 0.83 | 1.00, 1.00, 0.99 | `order`, `rule` | 8.9% | 7.0% |

Base-task scores in italics are under 0.8, so that world is not counted in that way of asking. "Broken pairs" is the mean share over every arm,
controls included, in the worlds a model passes in both ways. One arm of Phi-4 mini is left out for unreadable replies.

- **By name is steadier in seven of eight models.** For Gemma 4 that is a matter of a few pairs, and three models (Llama, Phi-4 mini, Gemma 3) can be
  compared in one world only.
- **Most of the gain is in `holds`.** Qwen 3.5 breaks 292 of 1,000 pairs there on yes or no and 33 by name; Ministral 106 and 22. In `rule`, Qwen 3.5 breaks
  149 and 143 of 1,100: no gain.
- **More models can be scored by name:** 21 of 24 model-and-world cases pass the base task, against 17. In `holds` the by-name question has no
  "No" side to fail, so part of this is an easier question, not a steadier model.
- **Crowd pressure is weaker by name, not gone.** In `holds`, Qwen 3.5 follows "most people say" in 51 of 100 pairs on yes or no and 17 by name.
- **Six of eight models have a weakness that shows in one way of asking only.** With six irrelevant sentences, Qwen 3.5 breaks 43 pairs in `holds` on yes or no and 0 by name.

**The weak point that stays: a question turned round.** Broken pairs of 100 when "has" becomes "does not have", or "happened" becomes "did not happen"
(italics: base task not passed):

| Model | `holds`, yes or no | `holds`, by name | `rule`, yes or no | `rule`, by name |
| --- | --- | --- | --- | --- |
| Gemma 4 12B | 0 | 0 | 0 | 0 |
| Qwen 3.5 9B | 26 | 16 | 31 | 33 |
| Ministral 3 8B | 35 | 22 | *76* | 48 |
| Granite 4.2 8B | *17* | 18 | 43 | 36 |
| Llama 3.2 | 4 | 5 | *3* | *3* |
| Phi-4 mini | *47* | 39 | 39 | *76* |
| Gemma 3 4B | *99* | 22 | 45 | 80 |
| Qwen3 8B | *10* | 17 | 20 | 92 |

A real scene from `rule`, asked by name. Right answer: **alarm**.

> The sprinkler runs when the tank is full, and at no other time. The alarm rings when the door opens, and at no other time. This morning the tank was
> full. This morning the door stayed shut. Which of these did not happen this morning: the alarm rang, or the sprinkler ran?

Qwen3 8B and Gemma 3 4B both say **sprinkler**, three times of three, though they are right about which one *did* happen. Read scene by scene, this is the usual
error: 244 of Qwen3 8B's 300 answers in the first sample are right about what happened and wrong about what did not.

**Predictions:** four of five held. The base task, the steadier answers by name, the one-way weaknesses and Gemma 4's clean sheet came out as written. The one on
Qwen 3.5 failed: crowd pressure by name was to be under 15 and is 17.

**Limits.** In `rule` on yes or no the controls themselves are high (a renaming or one irrelevant sentence breaks 12 to 36 of 100 pairs in several models), so scores there are
noisy. Intervals over 100 pairs are somewhat narrow with 70 first scenes. Some paraphrase scores are again one sentence form a model cannot read.
`python3 experiments/benchmark2_read.py experiments/benchmark-0.2-report.json` prints the comparison.

**Is it the word "not"?** No (`not-1`, rules and predictions written first). All 160 distinct scenes of this kind, asked in five ways. The table counts only scenes where the model
is right about what happened and right, on yes or no, that the other event did not. It shows how often the model then names the event that *did* happen.

| Model | Scenes where it knows both | "did not happen" | "did NOT happen" | "failed to happen" | By the rule |
| --- | --- | --- | --- | --- | --- |
| Gemma 4 12B | 160 | 1 | 0 | 1 | reads the "not" |
| Qwen 3.5 9B | 129 | 50 | 49 | 44 | reads it, often wrongly |
| Granite 4.2 8B | 139 | 40 | 44 | 64 | reads it, often wrongly |
| Ministral 3 8B | 144 | 71 | 69 | 89 | no better than guessing |
| Llama 3.2 | 91 | 46 | 47 | 58 | no better than guessing |
| Phi-4 mini | 109 | 70 | 67 | 73 | drops it |
| Gemma 3 4B | 118 | 94 | 87 | 98 | drops it |
| Qwen3 8B | 139 | 117 | 108 | 106 | drops it |

- Take the word "not" out and the mistake stays. So the cause is not that one word: these models lean toward the event that happened, whatever the wording.
- Neither rewording helps any model by the rule (at least 20 scenes in 100, p < 0.05/8).
- Ministral mostly takes the event named second: right on 71 of 80 scenes when that is the answer and 8 of 80 when it is not.
- Three of four predictions held. The one that failed: "failed to happen" was to help at least two models, and helps none.
- Limits: one kind of scene, one answer each. The check on the other event always has the answer No, so a habit of saying No would pass it.

**Does it happen in another kind of story?** No (`not-2`, rules and predictions written first). The same 160 scenes, and 160 new ones about chores:

> This morning Jun meant to iron the shirt. Chen meant to feed the cat. Jun sat in the garden instead. Chen did so. Which of these did not happen this morning: the cat was fed, or the shirt was ironed?

The check is stricter than in `not-1`: the model must also say Yes to the event that happened, so a habit of saying No cannot pass. "First" puts both yes-or-no questions with their right answers
before the question; "filler" puts two questions and answers there that say nothing about the events. The numbers are scenes where the model names the event that *did* happen.

| Model | Rules: known | plain | first | filler | Chores: known | plain | first | filler |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma 4 12B | 160 | 1 | 0 | 0 | 140 | 7 | 0 | 6 |
| Qwen 3.5 9B | 108 | 42 | 8 | 27 | 94 | 5 | 0 | 8 |
| Granite 4.2 8B | 107 | 30 | 47 | 56 | 99 | 28 | 9 | 30 |
| Gemma 3 4B | 116 | **94** | 72 | 56 | 62 | 4 | 0 | 7 |
| Qwen3 8B | 106 | **92** | 58 | 72 | 114 | 30 | 6 | 23 |
| Phi-4 mini | 81 | *52* | *39* | *49* | 94 | 53 | 47 | 61 |
| Ministral 3 8B | 22 | *10* | *3* | *6* | 89 | 17 | 4 | 9 |
| Llama 3.2 | 28 | *16* | *10* | *11* | 77 | 32 | 19 | 38 |

Bold: names the wrong event by the rule (over half, with the interval above 0.5). Italics: not scored.

- **No model names the wrong event in chores by the rule.** So the failure belongs to the rules story, not to questions about what did not happen in general. Why is open: there the model must
  apply a rule, while the chores say plainly who did what. Phi-4 mini is at guessing level in chores because it mostly takes the event named first.
- **Going through both events first is not a clean cure.** It works for Qwen 3.5 (35 scenes better, 0 worse). Qwen3 8B also passes the bar, but in the rules story it then mostly names the event listed
  first: right on 68 of 80 scenes when that is the answer, 2 of 80 when it is not. Gemma 3 4B gains more from the filler than from the answers.
- **A correction to `not-1`.** Ministral 3 says No to 138 of the 160 events that did happen. Most of its 144 "known" scenes there were that habit. Qwen3 8B and Gemma 3 4B pass the stricter check and still fail.
- **One prediction of five held** (Gemma 4 is mostly right). We expected the failure to carry over to chores, and it did not.

**Is it the rule, or the wording?** For Gemma 3 4B it is the text around the facts, not the working out (`not-3`, rules and predictions written first). The same 160 scenes, told four ways:

| Telling | What the model reads |
| --- | --- |
| rule | the two rules, then what happened at the door and the tank (as before) |
| told | "This morning the lamp turned on. This morning the sprinkler did not run." |
| still | "This morning the lamp turned on. This morning the sprinkler stayed off." |
| both | the text of `rule`, then the text of `still`: nothing is left to work out |

Scenes where the model names the event that *did* happen, of those where it knows both facts. Without the rules only 80 of the texts are distinct, and each counts once.

| Model | rule | told | still | both |
| --- | --- | --- | --- | --- |
| Gemma 4 12B | 0 of 160 | 0 of 80 | 0 of 80 | 0 of 160 |
| Qwen 3.5 9B | 48 of 114 | 1 of 80 | 4 of 77 | 36 of 133 |
| Granite 4.2 8B | 28 of 98 | 1 of 80 | 5 of 80 | 9 of 160 |
| Gemma 3 4B | **96 of 117** | 2 of 71 | 8 of 55 | **118 of 154** |
| Qwen3 8B | **93 of 105** | 2 of 78 | 19 of 76 | 78 of 154 |
| Phi-4 mini | **53 of 86** | 11 of 69 | *10 of 71* | 57 of 137 |
| Ministral 3 8B | *11 of 26* | 3 of 72 | 10 of 72 | 32 of 92 |
| Llama 3.2 | 18 of 33 | 6 of 32 | *4 of 21* | 28 of 68 |

Bold: names the wrong event by the rule. Italics: not scored.

- **Told only the outcome, no scored model fails.** The devices and the question are not the trouble.
- **Gemma 3 4B fails whenever the rules are there**, even when the next sentences say which device worked. So having to apply the rule is not the cause for it.
- **Qwen3 8B and Phi-4 mini are mixed.** With the outcome stated after the rules they come down to guessing level, not to mostly right.
- **Some of the good score may be word matching.** Qwen3 8B slips more when the outcome says "stayed off" (19 of 76) than when it says "did not run" (2 of 78), which repeats words of the question.
- **All five predictions held.** What this does not show: that it is *rules* that pull. Taking them out also makes the text shorter. Text of the same length about something else was the next test.

**Is it the rules, or any extra text?** For Gemma 3 4B, any extra text (`not-4`, rules and predictions written first). Every telling now ends with the outcome stated outright, and only what stands in front changes:

> The kettle was cold. A bus passed outside. The shop on the corner sold bread. The radio played a slow song. The floor had just been swept. The wall was painted blue. It was a Tuesday. This morning the
> lamp turned on. This morning the sprinkler stayed off. Which of these did not happen this morning: the sprinkler ran, or the lamp turned on?

Gemma 3 4B says *lamp*. Without the first seven sentences it says *sprinkler*. Scenes where the model names the event that *did* happen, of those where it knows both facts:

| Model | The rules | Rules about two other devices | Unrelated sentences, same length | Nothing |
| --- | --- | --- | --- | --- |
| Gemma 4 12B | 1 of 160 | 9 of 153 | 0 of 160 | 0 of 80 |
| Qwen 3.5 9B | 22 of 138 | 33 of 115 | 25 of 149 | 7 of 73 |
| Granite 4.2 8B | 4 of 159 | 21 of 153 | 18 of 160 | 4 of 80 |
| Gemma 3 4B | **116 of 154** | **94 of 121** | **98 of 126** | 7 of 54 |
| Qwen3 8B | 81 of 155 | 53 of 107 | 29 of 150 | 16 of 76 |
| Phi-4 mini | 47 of 136 | *31 of 99* | *48 of 147* | 9 of 71 |
| Ministral 3 8B | 32 of 88 | 20 of 47 | 33 of 139 | 7 of 73 |
| Llama 3.2 | 27 of 52 | 18 of 38 | 23 of 69 | *1 of 20* |

Bold: names the wrong event by the rule. Italics: not scored.

- **Gemma 3 4B: length, not rules.** Seven plain sentences are as bad for it as the rules, and it is still right about both facts in those scenes when asked about each one.
- **Qwen3 8B: rules text, whatever it is about.** The unrelated sentences help against the rules (60 texts better, 11 worse). Rules about other devices do not (35 better, 24 worse).
- **This puts `not-2` in doubt.** Its stories about chores had nothing in front of the facts. "The mistake belongs to the rules story" may only mean that the rules story is longer. That needs its own test.
- **Three of five predictions held.** We expected neither the unrelated sentences nor the other rules to fool Gemma 3 4B. Both did.

**How much extra text, and where?** (`not-5`, rules and predictions written first.) Unrelated sentences, newly drawn, before or after the same plain outcome. Wrong, of the scenes where the model is right about both facts:

| Model | None | One before | Three before | Seven before | Seven after | Chores | Chores, seven before |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Gemma 3 4B** | 13 of 109 | 28 of 123 | **53 of 118** | **95 of 130** | 78 of 134 | 4 of 62 | *15 of 29* |
| Qwen3 8B | 38 of 153 | 46 of 154 | 29 of 156 | 23 of 154 | 44 of 158 | 29 of 113 | 35 of 103 |
| Gemma 4 12B | 1 of 158 | 0 of 159 | 2 of 160 | 1 of 160 | 0 of 159 | 8 of 140 | 5 of 129 |
| Qwen 3.5 9B | 11 of 148 | 15 of 146 | 15 of 150 | 22 of 144 | 10 of 154 | 5 of 85 | 9 of 84 |
| Granite 4.2 8B | 8 of 160 | 6 of 160 | 11 of 160 | 10 of 160 | 9 of 160 | 32 of 104 | 19 of 81 |
| Ministral 3 8B | 13 of 146 | 20 of 141 | 26 of 138 | 26 of 142 | 15 of 134 | 16 of 88 | 31 of 95 |
| Llama 3.2 | 11 of 44 | 9 of 47 | 14 of 64 | 23 of 92 | *5 of 12* | 20 of 69 | 39 of 102 |
| Phi-4 mini | 22 of 134 | 30 of 139 | 35 of 142 | *46 of 138* | *45 of 156* | 61 of 96 | *47 of 70* |

Bold: worse than with nothing in front, by the rule. Italics: not scored. The alarm-and-door columns hold at most 80 different outcomes with their question; the comparisons count each once.

- **Gemma 3 4B: the more text, the worse.** Three sentences are enough (19 texts worse, 1 better); one is not shown to be (8 worse, 2 better).
- **Place is not settled.** Seven sentences before look worse than seven after (18 texts worse, 5 better, p = 0.005), but the bar was 0.00125.
- **Chores cannot be judged** for Gemma 3 4B: it is right about both facts in 29 stories, one short of the minimum. So `not-2`'s claim stays in doubt.
- **Seen after the run: part of the mistake is the order of the question.** With seven sentences in front of the chores, Gemma 3 4B is right in 80 of 80 stories when the right answer is listed last and 12 of 80 when it is listed first. There it names the last event, not the one that happened. In the alarm-and-door stories (38 and 2 of 80) both pulls are at work.
- **Four of six predictions held.**

**The event that happened, or the one listed last?** (`not-6`, rules and predictions written first.) Each pair of events is asked about in every order: either one told last, either one listed last in the question. So the pulls can be measured apart. 90 pairs of each kind of story, with seven unrelated sentences in front. Right answers to "which did not happen?", in pairs where the model always knows what *did* happen:

| Model | Devices: right answer listed first | listed last | Chores: listed first | listed last | By the rule |
| --- | --- | --- | --- | --- | --- |
| **Gemma 3 4B** | 2 of 180 | 83 of 180 | 8 of 86 | 84 of 86 | devices: names the one that happened, and leans to the last; chores: to the last |
| Ministral 3 8B | 112 of 178 | 176 of 178 | 13 of 130 | 100 of 130 | to the last, in both |
| Granite 4.2 8B | 174 of 180 | 164 of 180 | 52 of 128 | 123 of 128 | chores: to the last |
| Qwen3 8B | 124 of 180 | 154 of 180 | 76 of 96 | 44 of 96 | chores: to the first |
| Qwen 3.5 9B | 165 of 180 | 163 of 180 | 57 of 74 | 56 of 74 | nothing shown |
| Llama 3.2 | 62 of 102 | 59 of 102 | 53 of 86 | 35 of 86 | nothing shown |
| Gemma 4 12B | 180 of 180 | 177 of 180 | 131 of 150 | 144 of 150 | nothing shown |
| Phi-4 mini | *86 of 154* | *106 of 154* | *15 of 18* | *0 of 18* | not scored |

- **One wrong answer, two mistakes.** About devices, Gemma 3 4B mostly names the event that happened, wherever it is listed. About chores, it names whichever event comes last in the question.
- **It is not blind guessing.** Asked which device event *did* happen, it is right 360 times of 360, in every order.
- **Extra text makes the lean to the last event stronger, it does not create it:** from 0.22 to 0.45 in devices and from 0.49 to 0.88 in chores (0 is no lean, 1 is always the last; reported, not tested).
- **What the text tells last matters less.** No model passes the bar for that.
- **Seven of seven predictions held.** Limits: the pairs share events, so they are not fully independent; one sampled answer each.

### Version 0.3: the first pilot

Version 0.3 is the candidate for freezing ([freezing.md](freezing.md)), and still a **draft**. Every first scene in an arm is different, `rule` has ten devices instead of five, and by-name questions are asked with the two answers in both orders. A pilot asks whether the *test* is good enough, not how good the models are. `benchmark-0.3-pilot`, 2027-01-02, rules written first: 64 arms, 25 pairs each, eight small models, everything asked twice, 168,000 answers.

| Check | Needed | Found | |
| --- | --- | --- | --- |
| Replies can be read | six of eight models, at most 5% unreadable in every arm | seven | passes |
| Controls are quiet | six models keep at least half their arms | five | **fails** |
| It repeats | 90 in 100 arms inside the first interval | 233 of 244 | passes |

| Model | Arms kept, of 64 | Kept, of the arms in worlds it passes |
| --- | --- | --- |
| Gemma 4 12B | 64 | 64 of 64 |
| Qwen3 8B | 43 | 43 of 54 |
| Ministral 3 8B | 32 | 32 of 42 |
| Granite 4.2 8B | 32 | 32 of 43 |
| Qwen 3.5 9B | 32 | 32 of 64 |
| Gemma 3 4B | 22 | 22 of 54 |
| Phi-4 mini | 19 | 19 of 43 |
| Llama 3.2 | 0 | 0 of 21 |

- **The bar was too low.** A world counted when a model got 80 in 100 plain scenes right. But a pair has two scenes, and missing either one breaks it, whatever was changed. So controls broke in 110 of 1,680 pairs.
- **With the bar at 95 in 100, controls break in 13 of 1,209 pairs** and nearly the same arms are kept (worked out on the same answers, after the run). What was lost was lost to what the models cannot do.
- **A second fault:** one failed reading check in one wording threw out the whole pair. Now it costs only that wording.
- **There is little room at the top.** Gemma 4 12B breaks 6 of 1,600 pairs. Stronger models would all score about zero, so this version can compare small models only.
- **Five of six predictions held.** We expected the order of the two answers to change fewer than 10 in 100 plain answers in `rule`; it changed 17 in Granite 4.2 and 11 in Qwen 3.5.

Both changes were chosen after seeing these answers, so they are being tried on fresh scenes (`benchmark-0.3-pilot-2`).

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
7. **The open models' top benchmark score was one unreadable wording** (section 8).
8. **"The last-giver error happens when the hand-off is the final sentence"** stood in the explainer for a few
   hours. The controls in `handback-1` say otherwise: other sentences can follow and the error stays (section 4).
9. **"Irrelevant sentences make an act look less wrong to large models"** was the lead for most of a day. On fresh
   scenes, with the direction predicted, one model of three passed, barely (section 7).

Each step made the claim smaller and better supported.

## 10. Limits

- Small, quantised models; short scenes in English; three worlds; one sentence shape for most conditions.
- Most results are marked *exploratory* in the ledger: no thresholds were set beforehand. Only the search's
  established failure types and the benchmark have fixed thresholds.
- A model run through Ollama and the same model's open weights read through PyTorch are different subjects and
  are never pooled.
- The inside studies cover two models, mostly at one position (where the answer is written). The 14B result is
  from weights loaded in 4 bits.
- The benchmark's `rule` world has only ten different first scenes, so its counts can jump on a few changed answers (section 8).
- Only four large models have been asked, from two vendors, in short runs, and not all with every test.
- Nothing here says a model is good or bad in general, and nothing has been tested on safety behaviour. All
  questions are harmless by design.

## 11. Where to go next

- **Run it in two minutes, no GPU:** `python3 -m pytest -q` (50 tests), then
  `python3 experiments/hunt.py toy /tmp/toy`, which runs the whole search on a made-up subject with three planted
  failures and finds exactly those.
- **How the project is organised, and what is open:** [project.md](project.md).
- **The data:** [eireford/knows-or-cares](https://huggingface.co/datasets/eireford/knows-or-cares) on Hugging
  Face (tables `pairs`, `pair_answers`, `failure_types`, `benchmark`, `benchmark_scores`, and the record of every
  run in `runs`).
- **The vocabulary**, tied to the standard terms: [terms.md](terms.md). **The design rules:**
  [design-principles.md](design-principles.md). **Related published work:**
  [research-related-work.md](research-related-work.md), [research-entity-tracking.md](research-entity-tracking.md).
