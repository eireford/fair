# Interpretability starts where the answers stop

Draft, 2026-12-24. Written by an agent at Eire's request, from fair's own results. Not published.

I spent a day asking six language models to rate 1,320 short scenes: someone takes a thing, breaks a promise,
knocks a person over, by accident or on purpose, with or without a yes. The clearest result was that Google's
model rates an accident far milder than the same act done for fun (2.8 against 4.1 on a five-point scale),
while Alibaba's and Mistral's rate the two almost the same.

That is a finding about behaviour. It is not interpretability, and it should not be called that.

## What the outside can and cannot say

From the outside I can vary one feature, hold the rest, and watch the rating move. That tells me what a model
is sensitive to. It does not tell me why, and the accident result shows the limit exactly. At least three
different models would produce it:

1. A model that never forms the idea "this was not meant".
2. A model that forms it and does not use it when judging.
3. A model that uses it, but squeezes every judgement into the middle of the scale, so the difference vanishes
   in the number it prints.

The reading check narrows this a little: asked directly, Alibaba's model says whether the act was on purpose
97% of the time. So the first explanation is unlikely. But between the second and the third, no number of
further prompts will decide. Every new prompt is another behaviour that all the remaining explanations can
produce. The evidence that separates them is not in the output.

## Why the weights are the subject

A model is its weights. What it does with a scene is a series of numbers passing through layers, and those
numbers can be read. With them the three explanations stop being a matter of opinion:

- A **probe** on each layer says whether "not meant" is present inside the model, and where it first appears.
- **Patching** says whether it is used: take the inner state from the accident scene, put it into the on-purpose
  run, and see whether the rating falls.
- **Steering** says whether the direction is the cause: add it to a neutral scene and watch the judgement move.

The first is a measurement, the second and third are experiments with a control. That is the difference
between describing a system and explaining it.

## Why not to do this research from outside only

Three reasons came out of one day's work.

**Outputs misled me three times.** Odd ratings on promise and consent scenes looked like moral differences
between vendors. They were my own wording, misread by the models. I caught it only because I had added plain
reading questions. Behaviour alone gives no warning when the thing measured is not the thing intended.

**Outside analysis rests on assumptions the weights could test.** To compare models I put their ratings on a
"common scale", which assumes that a model using only the middle of the range means the same as one using all
of it. That may be wrong. It is the third explanation above, assumed rather than shown.

**A model can be taught the test.** Behaviour can be trained to look right on any published set of questions.
A mechanism is much harder to fake, and claims about safety that rest on behaviour alone inherit that weakness.

## What this means for the work

It rules out doing this on models reached through an API: there are no weights to read, at any price. It
points at small open models that fit on one graphics card, which is where most published work of this kind is
done anyway. And it gives the outside work its proper job. The scene grid is not the research; it is the
labelled data the research needs: 1,320 inputs in which every feature is known, and pairs that differ in
exactly one. The behaviour says where to look. The weights say what is there.
