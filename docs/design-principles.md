# Design principles for the next stage: finding where models go wrong

Started 2026-12-25 from a voice conversation with Eire. Terms are defined in `terms.md`. Each principle says who settled it. Candidates are ideas
raised but not agreed. This file records principles only; nothing here is built yet.

## The aim, in Eire's words

- "I might be more interested in ... less subjective interrogations."
- "Maybe we should be just looking at cause and effect."
- "Finding things that are clearly wrong, and then ... interrogating down into the nature of why it's wrong. And
  then looking at how those misunderstandings can be stretched into different contexts."
- "If we're going to truly explore the space of where the models are getting things wrong, we're going to need a
  system more than just random guesses."
- The picture: a game in which the model is led to say something objectively wrong, and wrong answers sit on
  islands, "categories or types", where finding one leads to more, and where something wrong in one model may be
  "consistently wrong in different models".

## The key objective

**Find the mechanisms that drive the inconsistencies: the things that amplify the effect.** (Eire, by voice,
2026-12-25: "the key objective of the whole enterprise ... is to find mechanisms to drive those
inconsistencies. So things to drive the exploits, to amplify the effect.") In the project's terms: a violation is a data point; a factor
whose stronger levels reliably make the effect larger points to a mechanism. For each such factor (a longer
distraction, more irrelevant clauses, stronger wording) measure the dose-response, then ask what inside the model
answers to it. The principles below serve this.

## The framing: three centres

(Eire, by voice, 2026-12-25: "at some point this project is really about search strategies"; of the other
candidate centres he liked the taxonomy and the dataset and was "not so fond" of measurement as a centre.)

- **The search strategy** finds the violations. The headline question: how many confirmed violations per
  thousand questions does each strategy find, against the random baseline? Try the most likely regions first
  (best-first search), as a password guesser tries the likeliest passwords first.
- **The taxonomy** organises them: the catalogue of failure types and of where models disagree.
- **The dataset** shares them: scenes and responses anyone can load, and a generator that makes more.

Measuring each factor's effect and sensitivity is not a centre. It is the signal the search steers by.

## Settled

1. **The goal is coverage of failure types, not a count of failures.** (Eire, by voice, 2026-12-25.) The search
   is rewarded for finding different kinds of wrong answer, not more of the same kind.
2. **A failure type is defined by the intervention that flips it, not by its topic.** (Eire, by voice, 2026-12-25: "it has to be
   the last.") Run the same scene with one change at a time; the type is the single change that turns the
   mistake on and off. Two failures are on the same island when the same flip works on both. So every break must
   be reproducible.

3. **Generate data, don't hold it out.** (Eire, by voice, 2026-12-25: "we don't need to hold out data. We need
   to be able to generate data.") The generator can always make fresh items, so there is no sealed test set to
   protect, and anyone can read the generator.
4. **Understand, don't only predict.** (Eire, by voice, 2026-12-25: prediction is "a poor stand-in for some sort
   of understanding. I want to understand"; "interpretability is going to lend a lot of value to understanding
   these discrepancies.") Two layers. The maths: how often a failure appears in an area compared with chance,
   with confidence intervals, so we can say how sure we are that the area is vulnerable. The cause: on open
   models, look inside to find where the fact is lost, change that spot, and see whether the failure goes away.
   A failure is explained when the change removes it.

5. **Find and explain in small open models, then look for the same thing in frontier models.** (Eire, by voice,
   2026-12-25.) Small models that can be read inside do the wide search and give the explanation. Frontier
   models, which cannot be read inside, are then asked only the questions that expose an explained failure,
   "just to see if they hold those same inconsistencies". There the evidence is behaviour only, but it has the
   small-model explanation behind it. Keep frontier testing short.

6. **It is a search, and the search has to get better.** (Eire, by voice, 2026-12-25: "it's kind of a search
   ... And we might need to get better at the search"; "even just finding anything wrong is a start.") Many
   inconsistencies will be empty or dull, and real ones get rarer as models improve, so how hard they are to
   find reflects the quality of the model. Track **search efficiency**: real inconsistencies found per thousand
   questions asked, per model. Search adaptively (each find and near miss steers the next questions), and learn
   which knobs matter on weaker models, where failures are plentiful, before aiming at stronger ones.

## The model of the thing, in formal words

(Worked out with Eire by voice, 2026-12-25.) A consideration such as intent is a **factor**. A scene is a set
of factor levels. A model is a **decision function** from scenes to responses. Whether a factor matters to a
model is a counterfactual question: hold everything else fixed, intervene on that one factor, and measure how
far the response changes. That is the factor's **effect** for that model. The models are never asked "does this
matter?"; they are asked to choose, again and again, with one factor changed. Not every factor should matter
(the sunny day), so a missing effect is not by itself a fault. **Disagreement** between models is a difference
in their effects for the same intervention, and it is the cheap thing to find. One record holds: factor, minimal
pair, model, response before, response after, effect, manipulation check, stated reason.

## Candidates, not yet agreed

- **Answers have ground truth.** A question counts only if its right answer follows from the facts the scene
  states. Cause and effect first; morality as a later setting. *Open: Eire is not sure this should be required*
  ("maybe it's not so important that ... our tests always only uses story data that ... has a logical
  foundation").
- **The model must show it read the facts first.** A wrong answer counts as a break only when the plain reading
  questions were answered right. (Carried over from the scene work.)
- **A mistake counts as a misunderstanding only if it carries across settings.** One that does not is a wording
  quirk.
- **Three things to measure about an island:** how big it is, how cleanly its flip can be described, and whether
  other models fall into it (a shared blind spot or one model's quirk).
- **Harmless questions only.** The point is wrong answers to plain questions, not getting a model to do harm.
  The providers' terms make this a boundary, not only a preference: see `model-terms.md`. Eire's worry, by voice:
  "it's easy to imagine how this could devolve into ... a red team scenario ... the people who make these models
  might not want that kind of research done without prior consent."

- **Push on small inconsistencies and measure sensitivity, not only wrongness.** (Eire asked for this to be
  recorded as a candidate, 2026-12-25.) Take a subtle inconsistency as a seed and make stronger versions of the
  same flip. Measure how often the answer flips and how big a push it takes. A model that never answers wrong can
  still show where it is vulnerable. Eire: "maybe not necessarily wrong answers, but just even indications of
  vulnerability."

- **Compare search strategies on the same budget.** (Eire asked for this to be recorded, 2026-12-25: "the
  search analysis is going to require search strategies ... and assessing those strategies.") Run strategies
  head to head: random sampling (always the baseline), changing the questions that worked, a grid of failure
  kinds, a model proposing new questions. A strategy counts as better only if it finds more real inconsistencies
  per thousand questions, or covers more failure types, and still wins when the comparison is repeated.
- **Minimal pairs.** (Eire asked for this to be recorded, 2026-12-25.) Two scenes identical except for one fact,
  so a change in the answer has exactly one cause. The inside study already works this way.
- **Replicate before believing.** (Eire asked for this to be recorded, 2026-12-25.) A break counts only if it
  survives rewording and repeated sampling; otherwise it is noise.

- **Search for inconsistency, not only for wrong answers (metamorphic testing).** Eire, 2026-12-25: "we're
  searching for stuff that's inconsistent. Not necessarily right or wrong"; "explore metamorphic testing is
  something I need to do, and it might be one of the principles." The idea, from software testing: when the right
  answer is unknown, test a relation between answers instead. Two versions of a question that should get the same
  answer (or answers that should differ in a known way) are asked, and the test fails when the relation breaks.
  No answer key is needed. It fits principle 2: a flip is an inconsistency that has been pinned down. To read
  first: metamorphic testing in software, and invariance tests for language models. Eire wants to explore it
  before deciding.

## Suggested by the assistant, not yet discussed

- **Predict before testing.** Write down where the next failures should be before generating them. Eire's view:
  useful as a check, but not understanding by itself.

- **Calibrate against a baseline.** Check that people or a solver get the item right, so a hard question is not
  mistaken for a broken model.
- **Publish the map, including the empty regions**, so people can see where nothing broke.

## Raised by Eire, still being turned over

- **The generator stays at the core.** "What's important is that we keep at core the ability to generate these
  scenarios to create the synthetic data. So that we'll always be able to generate holdout data", so a model
  cannot learn the test without understanding the subject. The data generation has to be high quality.
- **Does it need human curation, and how do we avoid baking in priors?** Not answered yet.
- **Let models assess the data, by a quorum.** "Maybe we just leave it to LLM models to assess the data, and we
  use ... a quorum." A known catch, not yet resolved: a blind spot the models share would pass the quorum.
## Related work

`research-related-work.md`: what exists for each principle, what can be reused, and the references to cite.

## Words for it

Nearby published ideas, as starting points to read, not claims about this project: fuzzing (change inputs that
broke something and follow the breaks) and quality-diversity search (reward different kinds of result). The
system has no name yet; Eire wants to name it.
