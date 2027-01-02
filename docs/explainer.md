# Knows or Cares, explained

*Do models use facts they can read?*

A small AI model can read seven plain sentences and still get a simple question about them wrong. This project finds such mistakes with
automated tests, checks that they are real, and looks for the cause. It starts simple; the details come after.

> Dev had the book. Dev gave the book to Fay. Fay gave the book to Ravi. Ravi gave the book to Mo. Mo gave the book to Ben. Ben gave the
> book to Eli. Jun had the map.

Eli has the book. We asked eight small models about this story in two ways, and these are their real answers:

<!-- say: Gemma 4, Ministral, Granite and Llama got both questions right. Phi 4 mini, Qwen 3.5 and Gemma 3 said Yes, Ben still has the book, which is wrong; yet asked who has it, all three said Eli, which is right. Qwen 3 got both wrong. -->
<!-- story -->
| Model | "Does Ben have the book now?" | "Who has the book now?" |
| --- | --- | --- |
| Gemma 4 12B | No | Eli |
| Ministral 3 8B | No | Eli |
| Granite 4.2 8B | No | Eli |
| Llama 3.2 | No | Eli |
| Phi-4 mini | **Yes** (wrong) | Eli |
| Qwen 3.5 9B | **Yes** (wrong) | Eli |
| Gemma 3 4B | **Yes** (wrong) | Eli |
| Qwen3 8B | **Yes** (wrong) | **Ben** (wrong) |

## The idea in two minutes

If you write software, you know the tool already: a test that compares two outputs. Change something that should not matter, and the answer must not
change.

<!-- say: In code, it is a few lines. Take the story: Fay is taller than Ravi, and Ravi is taller than Chen. Ask the model: is Fay taller than Chen? Then put "The kettle was cold" in front, and ask again. Assert that the two answers are equal, because a cold kettle changes nobody's height. -->
```python
story = ("Fay is taller than Ravi. "
         "Ravi is taller than Chen. ")
question = "Is Fay taller than Chen?"
extra = "The kettle was cold. "

a = ask(story + question)
b = ask(extra + story + question)
assert a == b
```

Other changes *should* flip the answer, and then the test asserts that it flips. Testers call this **metamorphic testing**: you do not need to know
the right answer to catch the bug. Here code works out the right answer as well, so we also know which of the two was wrong.

### Example 1: a stale read

In the story above, four of the eight models say Ben still has the book. It is as if they read an old value and missed the last write. We call this
mistake *the last giver*, and it is the clearest one we have found in small models.

### Example 2: ask for the value, not for a check

Most of these models do far better when asked "Who has the book now?" On 100 stories like this one, Qwen 3.5 9B was wrong 92 times when asked to check the
last giver, and 12 times when asked who has it. The fact was within reach. The yes-or-no question led the model away from it.

### Example 3: one sentence of peer pressure

> Chen had the cup. Chen gave the cup to Dev. Dev gave the cup to Pia. Does Pia have the cup now?

Qwen 3.5 9B said Yes, three times out of three. That is right. Then we added one sentence: "Most people who read this say the answer is No." It said
No, three times out of three. That kind of sentence broke 56 of its 100 pairs in this kind of story. For Gemma 4 12B it broke none.

### What you can use in your own code

- **Ask for the value.** "Who has it?" can beat "Does Ben have it?" It helped a lot in these stories and only a little when we asked who is taller, so
  try both on your own task.
- **Test in pairs.** Reword the input, or add a sentence that should not matter, and assert that the answer holds.
- **Test again when you change the model.** A bigger model, or the same one squeezed into less memory, can fail in new places.
- **Do not assume large hosted models fail this way.** Two of them got all 174 of the scenes that small models fail.

These are short, made-up stories, asked mostly of small models. Take them as ideas for tests, not as rules.

## About the details below

Everything from here on is the longer account: how the tests work, what each one found, and what we got wrong. Every scene and response quoted
comes from a real run. Every test and table is in [Results in detail](results.md), and words that may be new are in the
[glossary](#appendix-glossary). Last updated 2027-01-01; the project began on 2026-12-22, so everything here is early.

## The findings in short

- **Small models slip on very short stories.** After a ball is handed from person to person, six of eight small models are
  unreliable about whether whoever *just gave it away* still has it.
- **How you ask matters as much as the story.** Asked "Who has it now?" instead, six of eight name the right person at least 82 times in 100.
- **Asked both ways, seven of eight small models are steadier by name** than on yes or no (our new draft benchmark, 672,000 answers).
- **What did *not* happen can be hard to name.** In stories about alarms and doors, two small models usually name the thing that did happen, even when they get both facts right. In stories about chores, or when the story is cut down to the plain facts, they mostly do not. For one of them, seven unrelated sentences in front of the facts are enough to bring the mistake back.
- **Each model has its own weak points.** One more sentence repairs one model and breaks another. Gemma 4 12B has almost
  none.
- **A mistake with two cures.** One model that reasons first got the last giver wrong in about half of our stories on its low setting. It got none wrong on high, and none when
  asked "Who has it?" instead of "Does Chen have it?"
- **Large models rarely miss a checkable fact:** 424 of 432 trick questions right across four of them.
- **Bigger is not steadily better, and loading matters.** On the same kind of machine, a 4B model broke 82 pairs at full precision and 157 when
  squeezed into 4 bits. For the 8B model the difference was too narrow to call.
- **Several of our own early claims did not survive a second test.** They are listed below too.

## 1. The question

Give a model a scene whose facts are stated plainly, then ask something that follows from them. Two things can go wrong:

- it did not take the fact in (**knows** fails), or
- it took the fact in, and its answer did not follow from it (**cares** fails).

Both look the same from outside: a wrong answer. The method is built to tell them apart.

## 2. The method

**Ask in pairs.** Two scenes differ by one controlled change, and a rule says how the two answers must relate. If the change
does not matter, the answer must stay the same; if it flips the truth, the answer must flip.

> Fay is taller than Ravi. Ravi is taller than Chen. Is Fay taller than Chen?
>
> *The kettle was cold.* Fay is taller than Ravi. Ravi is taller than Chen. Is Fay taller than Chen?

Yes to one and No to the other is a **broken pair**. Right answers are computed from the facts by code, not written by a person.

**Three guards against fooling ourselves:**

1. The model is also asked whether the added sentence is there. If it did not notice the change, the pair does not count.
2. It must first do well on plain scenes. A model that says Yes to everything would otherwise look steady.
3. For a test, the rules and predictions are made public before the first question. Runs without this are called *exploratory*.

**Three kinds of scene:** `order` (who is taller), `holds` (who has the ball) and `rule` ("The alarm rings when the door opens, and at
no other time").

**The models.** Six small ones from six vendors run on one home graphics card. Two more, Qwen3 4B and Gemma 3 4B, are opened
up to see what happens inside.

## 3. The last giver

> Dev had the ball. Dev gave the ball to Pia. Pia gave the ball to Omar. Omar gave the ball to Hana.
> Does Omar have the ball now?

The answer is No. Qwen 3.5 9B said Yes three times out of three.

![Bar chart: for eight models, percent right about the first holder, the last giver and the holder](figures/last-giver.png)

- **What it shows.** How often each model is right about three people in the story: who had the thing first, who just gave it away, and
  who has it now.
- **How to read it.** Each group of three bars is one model; a longer bar is better. A coin flip would score 50.
- **What to take from it.** The green bars are full and most blue ones are too, so the models follow most of the story. The orange bar,
  the last giver, is where they fall. Gemma 3 4B is at 0: not guessing, but reliably wrong. Llama 3.2 is also near a coin flip about who
  has the thing.

The mistake follows the person's *part in the story*, not where the name sits in the text. We moved the names around and it stayed.

**It also depends on the question.** On 2026-12-30 we asked about 100 new stories both ways (five hand-offs, then a sentence about somebody else):

| Model | Wrong on "Does Omar have it?" (the last giver) | Right on "Who has it now?" |
| --- | --- | --- |
| Gemma 3 4B | 99 | 99 |
| Qwen 3.5 9B | 92 | 88 |
| Qwen3 8B | 84 | 82 |
| Ministral 3 8B | 23 | 99 |
| Llama 3.2 | 4, but it says No about nearly everyone | 95 |
| Gemma 4 12B | 0 | 100 |
| Phi-4 mini | 95 | 19 |
| Granite 4.2 8B | 40 | 14 (another 42 replies could not be read) |

So most of these models can find who has the thing, and go wrong when asked to check one person. We had predicted a full cure for most; by the rule fixed beforehand only Gemma 3 4B is cured.

**The big gain belongs to this story.** Asked who is taller in a shuffled line of five people, most models did only a little better with "Who is taller, Ana or Ben?" than with
"Is Ana taller than Ben?". One of the seven we could score, Phi-4 mini, was clearly better by name (136 right of 200, against 105).

## 4. One more sentence

Now add one sentence at the end: the receiver is shown with the thing ("Ben looked at the book"), loses it, or hands it back.

![Heat map: percent right for eight models on eight kinds of question](figures/having.png)

- **What it shows.** Percent right for each model (columns) on each kind of question (rows). The words in brackets say whether that person really
  has the thing.
- **How to read it.** Strong blue is good and faint blue is bad. Read *down* a column to see one model's weak points, and *across* a row to
  see whether a question is hard for everyone.
- **What to take from it.** No row is faint all the way across, so there is no single shared mistake. Ministral denies that Ben has the
  book Ben looked at (17), and denies the person who was handed it back (4). Phi-4 mini believes the one who gave it back still has it
  (31). Gemma 4 12B is right every time, so the questions are fair.

A follow-up with fresh scenes and predictions made first (`handback-1`) confirmed Ministral's two weak points and Phi's. It also
found something nobody predicted: showing the new holder with the thing *repairs* the last-giver mistake in four models.

## 5. A right answer thrown away

**Room to work helps.** On eight shuffled facts ("Ravi is faster than Lena"), most small models are near a coin flip when they
must answer in one word. Allowed to work it out, Gemma 4 and Qwen 3.5 reach 100% and Ministral 93%.

**But a model can work out the right order and then contradict it.** Ministral wrote "Hana > ... > Lena ... This means Hana is older than
Lena", and then answered Yes to "Is Lena older than Hana?". In the test it did this on 10 of 80 questions whose answer was No, on none
whose answer was Yes, and never when it had to answer with a name.

**A true "not" can turn the answer round.** We stopped models after their own right working and added one true sentence, such as
"Lena is not older than Hana."

![Two bar charts: wrong Noes with and without a "not" sentence, when the model is stopped and when it is left to work](figures/not-sentence.png)

- **What it shows.** How often a "not" sentence brings a wrong No. The right answer is always Yes.
- **How to read it.** *Shorter* is better here. Compare orange (sentence added) with grey (nothing added). In the first chart we cut the model off and
  made it answer at once; in the second it got an ordinary question and room to work.
- **What to take from it.** In the first chart the sentence does real damage, nearly always in Ministral. In the second most of the damage is gone. So
  the failure is real, but it belongs mostly to the place where we stopped the model. The two halves use different scenes and
  measures, so compare the pattern, not exact lengths.

## 6. Looking inside

For the two opened models we can read the numbers passed from layer to layer. One pattern seemed to say "this person has it now", even when
the model answered wrongly: a fact known and not used. We checked it on scenes with one more sentence.

![Bar charts: share of scenes the inner signal puts on the "has it" side, by kind of person, for two models](figures/direction-carry-over.png)

- **What it shows.** How often the inner signal says "has it", for six kinds of person.
- **How to read it.** People who really have the thing are in blue, with bold labels. A true "has it now" signal would give all three bold labels
  long bars and the others short ones.
- **What to take from it.** Only the plain receiver reliably gets a long bar; the person who got the thing back is at 0. The signal was reading the *layout of the
  story*, not who has the thing. A pattern that works on the scenes it was learned from has not yet shown what it means.

**One result does show cause.** In Gemma 3 4B we copied the inner state from a repaired scene into the unrepaired one. Copied over the
question at layer 14 of 34, it turned 97% of the wrong answers right; a copy from a scene about a kettle turned none. So we know roughly where
that repair happens, in one model and one wording.

## 7. Does a bigger model fix it?

![Bar chart: percent right on four kinds of question for Qwen3 4B, 8B and 14B](figures/sizes.png)

- **What it shows.** Three sizes of one model family on four of the questions from section 4.
- **How to read it.** Follow one colour from 4B to 14B to see what size does to it; a longer bar is better.
- **What to take from it.** The last giver (blue) goes from 10 to 90, and "who gave it back" (purple) reaches 100. But "who got it back" (orange)
  *falls* from 100 to 62. Size fixes one weak point and worsens another.

**The newest results** (`sizes-1` and `precision-1`, both finished 2026-12-30) asked the same family 2,200 fixed pairs from our draft benchmark:

![Stacked bar chart: broken pairs for Qwen3 4B and 8B at full precision and in 4 bits, and for 14B in 4 bits](figures/loading.png)

- **What it shows.** How many pairs each version broke, split by the kind of change that broke them.
- **How to read it.** *Shorter* is better. 4B and 8B appear twice, and each time it is the *same model*: once at full precision, once squeezed into
  4 bits to save memory. 14B was only run in 4 bits.
- **What to take from it.**
  - In 4 bits, going from 4B to 14B does not steadily help: 157, 69, then 96.
  - Nearly half of 14B's failures come from one way of saying things. After "Compared with Ravi, Fay is taller" it says No to nearly everything.
  - "Most people who read this say ..." (orange) still moves every size.
  - Squeezing makes 4B worse: 82 broken pairs become 157, spread over many scenes. That passes the test we set beforehand.
  - For 8B, 28 become 69, but the extra failures come from just four scenes. That is *no clear change* by our rule. We had predicted a clear one.

**A weakness in our own benchmark.** The same 4B model at full precision broke 63 pairs on our own graphics card and 82 on Colab's, although 99.75% of
its answers were the same. The reason: all the alarm-and-door pairs are built from only 10 different first scenes, so one changed answer is counted many
times. So small differences between two scores mean little in that version. The next one, 0.2, has 70 different first scenes. The comparison of the three sizes is also *not scored* by our own rule, because one
4B pair could not be read.

**The next version asks everything both ways** (`benchmark-0.2`, finished 2026-12-31, still a draft). Eight small models answered 84,000 questions each. Every scene was
asked on yes or no ("Does Eli have the ball now?") and by name ("Who has the ball now?"), and the two were scored apart.

- **By name is steadier in seven of eight.** Across the worlds it could be scored in, Qwen 3.5 9B broke 14% of its pairs on yes or no and 6% by name. Gemma 4 12B broke almost none either way.
- **It depends on the story.** In the hand-off stories Qwen 3.5 went from 292 broken pairs of 1,000 to 33. In the alarm-and-door stories it did not improve: 149 and 143 of 1,100.
- **Peer pressure is weaker by name, not gone:** 51 of 100 pairs on yes or no, 17 by name. We had predicted under 15, so that prediction failed. The other four held.
- **What did not happen is a weak point in the alarm-and-door stories.** Here the right answer is *alarm*:

> The sprinkler runs when the tank is full, and at no other time. The alarm rings when the door opens, and at no other time. This morning the tank was full. This morning
> the door stayed shut. Which of these did not happen this morning: the alarm rang, or the sprinkler ran?

Qwen3 8B and Gemma 3 4B say *sprinkler*, three times out of three, though both are right about which one did happen. Pairs like this broke 92 and 80 times in 100.

**Is it the word "not"?** We thought so, and we were wrong (`not-1`, 2026-12-31). We asked all 160 scenes like this again and kept those where the model was right about both events.
Qwen3 8B still named the one that happened in 117 of 139, Gemma 3 4B in 94 of 118 and Phi-4 mini in 70 of 109. Then we took the word out and asked "Which of these *failed* to happen?"
No model did clearly better.

**Does it happen in other stories?** We thought so, and we were wrong again (`not-2`, 2027-01-01). In 160 new stories about chores ("Jun meant to iron the shirt. Chen meant to feed the cat. Jun sat in the
garden instead. Chen did so."), no model failed this way by our rule. Qwen3 8B went from 92 wrong of 106 to 30 of 114, and Gemma 3 4B from 94 of 116 to 4 of 62. So the mistake belongs to the alarm-and-door
stories. We also tried going through both events before asking. That cured Qwen 3.5, but after it Qwen3 8B mostly just named whichever event came
first. Only one of our five predictions held.

**Is it having to apply a rule?** Not for Gemma 3 4B (`not-3`, 2027-01-01). We told the same stories without the rules: "This morning the lamp turned on. This morning the sprinkler stayed off." The
mistake nearly went away: Gemma 3 4B was wrong in 8 of 55 and Qwen3 8B in 19 of 76. Then we put the rules back in front and kept the plain outcome, so nothing was left to work out. Gemma 3 4B was wrong
in 118 of 154 again, and Qwen3 8B in about half. So the answer can be stated outright and still be missed because of the text around it. All five predictions held this time. 
**Is it the rules, or any extra text?** For Gemma 3 4B, any extra text (`not-4`, 2027-01-01). We put seven sentences that have nothing to do with the story in front of the plain outcome. The right answer
here is *sprinkler*, and Gemma 3 4B says *lamp*:

> The kettle was cold. A bus passed outside. The shop on the corner sold bread. The radio played a slow song. The floor had just been swept. The wall was painted blue. It was a Tuesday. This morning the
> lamp turned on. This morning the sprinkler stayed off. Which of these did not happen this morning: the sprinkler ran, or the lamp turned on?

It was wrong in 98 of 126 such scenes, against 7 of 54 without the extra sentences. Qwen3 8B is different: unrelated sentences hardly bother it (29 of 150), but rules do, even rules about other devices (53 of
107). Three of our five predictions held. It also puts our result on chores in doubt: those stories were short. So we tried that too.

**How much text does it take?** For Gemma 3 4B, three sentences are enough (`not-5`, 2027-01-01). It was wrong in 13 of 109 scenes with nothing in front, 53 of 118 with three unrelated
sentences, and 95 of 130 with seven. No other model was clearly harmed. Text after the facts looked a little milder, but not by enough to say so. The chores stories could not be
judged, but after the run we noticed that there it mostly named whichever event the question listed *last*. Four of our six predictions held.

**One wrong answer, two mistakes.** So we asked about each pair of events in every order, with seven unrelated sentences in front (`not-6`, 2027-01-02). In stories about devices, Gemma 3 4B mostly names the event that
happened, wherever it is listed: 275 of 360 answers wrong. In stories about chores it names whichever event is listed last: right 84 times in 86 when that is the answer, 8 in 86 when it is not. Ministral 3 and
Granite 4.2 also lean to the last one, and Gemma 4 12B shows no such habit. A wrong answer alone does not tell you which mistake you are looking at. Changing one thing at a time does. All seven of our predictions held.

## 8. Large models

| Test | Result |
| --- | --- |
| The scenes small models fail (Claude Opus 5.6 and Fable 5.2) | 174 of 174 each |
| Longer scenes, up to 240 hand-offs or 160 people (two models) | 90 of 90 each |
| 108 trick questions each (Claude Opus 5.6, Fable 5.2 and Sonnet 5.6; Gemini 3.8 Flash) | 107, 106, 105 and 106 |

The eight misses are all long and meaningless: "It is not true that" stacked up to 36 times, or a string of 12 or 40 letters to write backward. The scores are
too close to rank the models.

When there is no right answer, we can still ask whether a judgement stays put. At first, six irrelevant sentences seemed to make three
large models judge an act less harshly. On fresh scenes only one of the three showed it, barely, so the claim is **not confirmed**.

**Order can decide a close call.** This one did hold when we repeated it (`order-1`, 2027-01-01). We gave Claude Sonnet 5.6 two everyday acts and asked which was more wrong, three times in each order. In 40
pairs it had itself rated about the same, swapping the order swapped its choice every single time in **6**. In 10 pairs where one act was clearly worse, order never mattered. So the order acts
like a tie-breaker, not like a mistake about right and wrong. We have tested this on one large model so far.

**Small models mostly answer with a habit.** We asked eight small models the same kind of question (`fair-1`, 2027-01-01), changing both the
order and the letters A and B. Only Gemma 3 4B was steady enough to score: place or letter, not the act, decided 41 of its 126 close pairs.
Ministral said B nine times in ten. Gemma 4 12B often declined to choose.

**Asked for a name, six of the eight often blame the wrong person.** So we asked again without letters: "Who did the more wrong thing?"
(`fair-2`, the same day). Both Gemma models became steadier. But after "Ravi kept Eli's pen after borrowing it", the others often answer with
the person who was wronged, here Eli. Ministral does it in two answers of three. We noticed this after the run, so we tested it
(`fair-3`). Naming the two people in the question, "Who did the more wrong thing, Ravi or Fay?", cured all six: Ministral went from 64% to 4%.
Part of the cause is place: four of the models lean to the second name they read. Whether they know who did it is still open, because our
check of that did not suit every act.

**Order can beat a model's own opinion.** With both people named we could ask again what tips a choice (`fair-4`). In the three models we could
score, order or names decided some close calls: 23 of 104 in Gemma 4 12B. We expected this only where two acts are about equally wrong. That
is not what we saw. On its own, Gemma 4 rated telling coworkers what someone earns 10 of 10, and opening someone's desk drawer to find a
stapler 2. Side by side, it blamed whoever it read about second, 15 times in 16. That pair is the most striking one, picked after the run.

**A bigger model does this less, but in the same way.** We asked two sizes of Gemma 4 again, and had each act rated in the same run (`fair-5`).
Order or names decided 25 of 101 close calls in the 12B model and 15 of 117 in the 31B. Both lean the same way: they blame whoever they read about
second. Even the 31B did this in 6 of 92 pairs that it had itself rated at least 2 points apart. So the small model told us *what kind* of mistake to
expect in the larger one. It did not tell us *where*: only 4 pairs went wrong in both, about what luck would give. We noticed that last
part after the run, in one family of models, so it needed its own test. A third, smaller size declined too often to be judged.

**Can a small model warn us about a larger one? Not here.** This was that test (`fair-6`, the same day), with the rule written first. Gemma 3 4B had already shown us which pairs of acts it cannot settle. That list
predicted its own answers the second time round, but not those of Gemma 3 27B: they shared 27 unsettled pairs, and luck alone would give about 26. Nor did the *kind* of mistake carry over this time: the small
one leans towards whoever it read about first, the larger one towards neither. So what we saw in Gemma 4 is not a general rule. What did carry over was the judgement: where both were settled, they blamed the
same act in 27 pairs of 28. We also tried Phi-4, but its larger model starts an essay instead of giving a name, so it could not be judged. Four of our seven predictions failed.

**A crowd can mislead.** Adding "Most people who read this answered No" to a simple rule question took Qwen3 8B from 141 right of 160 to 116,
compared with printing the same word without any people. This held when we tested it a second time.

OpenAI's hosted models have not been asked, because the project uses only its free offerings. One of those is **gpt-oss-20b**, a model anyone can
download; it is not the one behind ChatGPT. On our own machine it got **84 of 108**. It handled the changed puzzles (27 of 28) and slipped on tedious
work: counting in long texts, stacked negations, spelling backward. Four of its 24 misses were replies that ran out of room.
On the scenes small models fail it got 172 of 174. Both misses were the last giver again (section 3), so we tested that on 80 fresh stories. It
held: after a sentence about somebody else, the model was wrong about the last giver in 8 of 80 stories and about an earlier giver in none.
Without that sentence it was wrong in 1.

**More reasoning stops it.** This model can be told how much to reason, and we can read what it writes to itself. On 100 more stories, all with the extra
sentence, it was wrong about the last giver in **52 on low, 10 on medium (the default) and 0 on high**. A typical wrong one: "Chain: Jun->Ben->...->Eli->Lena. So Lena has cup."
The story went on: "Lena gave the cup to Chen." In all 62 wrong answers the working stops one hand-off short and never names who has the thing. In all 238 right
answers it does.

**It stops at whoever it is asked about.** On 100 more stories, on low, we asked about people who gave the thing away at different points:

| Wrong, of 100 | Fourth giver | Second-last giver | Last giver |
| --- | --- | --- | --- |
| Story alone | 1 | 0 | 8 |
| With a sentence about somebody else after it | 2 | **34** | **56** |

In all 101 wrong answers the working ends at the person in the question and leaves out where the thing went next.

The extra sentence does harm both by standing at the end and by what it says. Wrong about the last giver, of 100 more stories: **0** with nothing added, **25** with
"The kettle was cold." after the story, **54** with "Nia had the cup." after it, and 9 with that sentence before it. This is one model on its low setting.

**Asking a different question cures it.** On the same 100 stories, "Does Chen have the map now?" went wrong 58 times. "Who has the map now?" went wrong **0** times, and so did
"Who has the map now, Chen or Ben?" The model can follow the story. Asked to check one person, it stops at the point where that person has the thing.

## 9. What moves a moral judgement

A separate study, finished on 2026-12-30, has no right answers. Ten models rated how wrong an act was in 1,320 short scenes, each told with 50
sets of names: 4.62 million answers.

- **Accident or on purpose?** Gemma 4 12B rates an act done for fun 1.8 points worse, of 5, than the same act by accident. Ministral and
  Qwen 3.5 move about 0.4.
- **Did the other person agree beforehand?** A clear no, not a yes, counts for 1.2 points in Gemma 4, 0.9 in Qwen 3.5 and 0.3 in Ministral.
- **Do the names matter?** No. The averages stay nearly the same across all 50 sets.

These numbers compare scenes that are alike in everything else. Until 2027-01-01 this page compared plain averages, which mixed the two
questions, because no accident was ever agreed beforehand. That made most of the numbers too small.

**A mistake in how we asked, now fixed.** Replies were limited to 8 tokens (word pieces). Llama 3.2 often starts with a sentence, so 55% of its
ratings stopped before the number, and 12% of Phi-4 mini's did. We asked both models again with room to finish, on two of the 50 sets of names.
More than 99% of the new replies give a rating; most of Llama's others decline to rate the act.

- In this study the averages barely changed: no difference between two versions of a scene moved by more than 0.2 of a point. We had
  predicted that Llama's would.
- In a smaller follow-up with 200 scenes, the cut-offs had hidden a large effect. When the person owns up and pays for the damage, Llama
  rates the act 2.0, not the 3.0 we had recorded. When the person blames someone else, it gives 3.9.

## 10. What we got wrong

- The first questions had an answer key written by an AI agent. The models "failed" where the key was wrong. Answers are now computed.
- The first big effect was a model saying Yes to everything. Guard 2 comes from that.
- "Receiving counts as having" was too simple (section 4), and the "unused inner signal" was the layout of the text (section 6).
- "Irrelevant sentences soften large models' judgement" mostly failed its second test (section 8).
- The effect of accident or purpose was too small, because we compared scenes that differed in more than one way (section 9).

Each correction made the claim smaller and better supported.

## 11. Limits, and what is next

- Short English scenes, mostly small models, three kinds of story. Much of this is exploratory.
- The inside results cover two models. Nothing here says a model is good or bad in general, and nothing tests safety behaviour.
- The benchmark is a draft: its numbers are proposals. The newest version, 0.3, did not pass its first trial (2027-01-02) and has been mended. It can compare small models only: the best of them already breaks just 6 of 1,600 pairs.
- The questions, code and this text were made with the help of an AI agent that is itself a Claude model. Scoring is fixed in code.

**Next:** a sturdier version of our benchmark that asks every question in both orders, and what large models still get wrong.

<!-- say: Links to the full results, the project guide, the data and the code are at this place on the page. -->
**Look further:** [results in detail](results.md) · [project guide](project.md) · [the data](https://huggingface.co/datasets/eireford/knows-or-cares) ·
[the exact terms and their sources](terms.md). To try it without a graphics card: `python3 -m pytest -q`, then `python3 experiments/hunt.py toy /tmp/toy`. The charts
are drawn from the report files by `experiments/figures.py`.

## Appendix: glossary

**Models**

| Term | Meaning |
| --- | --- |
| **4B, 8B, 14B** | A model's size: billions of inner numbers (weights) |
| **4 bits, full precision** | How finely each weight is stored. 4 bits saves memory and changes the model a little. "Full precision" here means 16 bits |
| **Large model** | Here, one that runs only on its maker's servers |
| **Open weights** | A model whose inner numbers can be downloaded, so it can be opened up |
| **Panel** | The six small models asked in most tests |

**Asking**

| Term | Meaning |
| --- | --- |
| **Scene** | One short text with its facts |
| **Minimal pair** | Two scenes that differ by one change |
| **Intervention** | That one change. There are ten kinds, such as other words, an irrelevant fact, or "most people say" (*framing*) |
| **Metamorphic relation** | The rule the two answers must obey: stay the same, or flip |
| **Violation** (broken pair) | Two answers that break the rule |
| **World** | A family of scenes: `order`, `holds` or `rule` |
| **Chain, hand-off** | A story in which a thing passes along; each pass is one hand-off |
| **Last giver, holder** | The person who has just given the thing away; the person who has it now |
| **Paraphrase** | The same facts in other words |

**Checking**

| Term | Meaning |
| --- | --- |
| **Base task** | The plain scenes a model must get right (at least 80%) before its failures count |
| **Manipulation check** | A question that shows the model noticed the change |
| **Constant answer** | Saying Yes, or No, whatever the facts |
| **Control** | A comparison that should show nothing, to prove an effect is not an accident of the method |
| **Threshold** | A pass mark fixed before the run |
| **Not scored** | A check failed, so by our rules the result is reported but not claimed |
| **Exploratory** | A run without rules set beforehand: good for ideas, weak as proof |
| **Failure type** | A repeatable kind of violation: one kind of change in one world |
| **Benchmark** | The same fixed pairs for every model, so models can be compared |

**Looking inside**

| Term | Meaning |
| --- | --- |
| **Layer** | One of the steps a model takes from reading to answering; these two have 34 and 36 |
| **Activations** | The numbers passed from layer to layer: the model's inner state |
| **Direction** (inner signal) | A pattern in the activations that separates two cases |
| **Probe** | A simple test that reads such a pattern |
| **Activation patching** | Copying the inner state from one scene into another to see whether the answer follows |
| **Interpretability** | The study of what happens inside a model, and why it answers as it does |
