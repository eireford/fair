# Design principles for the next stage: finding where models go wrong

**Working motto (Eire, 2026-12-25): "Start at the frayed edge."** Begin where the models already come apart, and
work inward from there.

Started 2026-12-25 from a voice conversation with Eire. Terms are defined in `terms.md`. This file records principles only; nothing here is built yet.

**Revised 2026-12-25 after an unsparing review** (Eire: "act like a expert, review the principles ... without
favor", then "apply all six"). The review's six changes are applied below: three candidates promoted, a fixed
list of intervention classes, the objective split in two, two tiers of evidence, a definition of a confirmed
violation with numbers, and the list cut to eight. Four more were then added at Eire's request (9 to 12). The numbers and the class list were written by the assistant
and are **[proposed]**: Eire accepted the changes as a set and has not gone through each number.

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

Eire, by voice, 2026-12-25: "the key objective of the whole enterprise ... is to find mechanisms to drive those
inconsistencies. So things to drive the exploits, to amplify the effect." That sentence holds two targets, and
they are kept apart so that the first cannot be mistaken for the second:

- **The behavioural target: dose-response.** Find the factors whose stronger levels reliably enlarge a violation
  (a longer distraction, more irrelevant clauses, stronger wording), and measure the curve. This describes what
  drives the effect. It is not yet an explanation.
- **The explanatory target: mechanism.** For an open model, find the inner parts that carry the effect and show
  it by changing them. Only this is called a mechanism.

## The framing: three centres

(Eire, by voice, 2026-12-25: "at some point this project is really about search strategies"; of the other
candidate centres he liked the taxonomy and the dataset and was "not so fond" of measurement as a centre.)

- **The search strategy** finds the violations. Try the most likely regions first (best-first search), as a
  password guesser tries the likeliest passwords first.
- **The taxonomy** organises them: the catalogue of failure types and of where models disagree.
- **The dataset** shares them: scenes and responses anyone can load, and a generator that makes more.

Measuring each factor's effect and sensitivity is not a centre. It is the signal the search steers by.

## Two words kept apart: inconsistent and wrong

Eire's aim says "objectively wrong"; he also said "we don't need to know if something is absolutely right or
wrong. We need to know it's inconsistent." Both are kept, as two tiers of evidence (principle 3). The project
says **inconsistent** for a broken relation and **wrong** only where the right answer is computed from the facts
the scene states. Disagreement between models is neither: it is a flag for where to look.

## The twelve principles

1. **Coverage of failure types over a fixed grid, not a count of failures.** (Eire, 2026-12-25.) The grid is
   intervention class by world (see the change under principle 2; each class carries its relation). Coverage is the share of cells with an established
   failure type, per model. Cells where nothing was found after a stated number of questions are reported as
   such, so the map shows where nothing broke.

2. **A failure type is defined by the class of intervention that flips it, not by its topic.** (Eire,
   2026-12-25: "it has to be the last.") Two violations are the same type when interventions of the same class
   switch both. The classes are fixed in advance and few, because no two sentences are identical and deciding
   "the same" afterwards would bring topic labels back. (The first walk made 2,072 labels for about 2,100
   scenes.) A new class is added only by a dated change to this file.

   **Changed 2026-12-26 (Eire, after the first search): a failure type is a class together with a world, and a
   constant answer is ruled out before any class is credited.** A cell of the grid is now an intervention class
   in a world. Before any cell of a world counts for a model, the model must pass the *base task* there: on the
   plain first scenes it must be right at least 0.8 of the time, averaged over the scenes whose answer is Yes and
   those whose answer is No, so that one answer for everything scores a half. Why: a model that says Yes to
   every question in a world breaks every "opposite" relation there and keeps every "invariance" relation,
   whatever the intervention, and the first search credited two classes with what was one constant answer. A
   world that fails is reported as a failure of the base task, with the cells in it marked "not credited".
   The 0.8 is [proposed], and it was chosen after seeing the first runs, which principle 12 forbids for a
   result; it binds the runs from here on, and the first runs are reported under it with that said.

3. **Two tiers of evidence.** *Tier A, inconsistent:* a metamorphic relation is broken. No answer key is needed,
   which gives breadth. *Tier B, wrong:* the scene's answer is computed from its stated facts by the generator,
   and the model's response differs. Tier B is small and is the only ground for the word "wrong". Every relation
   is itself a claim (that the sunny day should not matter), so each relation is written down with its reason,
   and a relation people would dispute is not used. A quorum of models may flag scenes; it never decides what
   is right, because a blind spot the models share would pass it.

4. **A violation counts only when confirmed.** All of:
   - the **manipulation check** passes on both scenes of the minimal pair (the model registered the intervention);
   - it **replicates**: at least 3 rewordings of the pair, 5 samples of each, and the relation is broken in at
     least half of the 15, with the 95% interval's lower end above the model's **noise rate** (how often the
     same prompt asked twice gives responses that would count as a break);
   - for ratings, the effect is at least 0.5 of a scale point;
   - it holds on **fresh scenes** generated after the search flagged it, never on the scenes that were searched.
   The share of flagged violations that fail confirmation is reported as the false discovery rate. A **failure
   type is established** at 20 confirmed violations over at least 3 different settings, with a control
   intervention of another class on the same scenes not producing it. A cell is closed as "nothing found" after
   2,000 questions without an established type. Breadth across settings is measured and reported, not assumed.

5. **Generate data, don't hold it out.** (Eire, 2026-12-25: "we don't need to hold out data. We need to be able
   to generate data"; "keep at core the ability to generate these scenarios".) The generator can always make
   fresh scenes, so there is no sealed test set, anyone can read the generator, and confirmation always has new
   scenes to use. Every scene is a minimal pair or part of one.

6. **It is a search, the search has to get better, and it is judged against chance.** (Eire, 2026-12-25: "it's
   kind of a search ... we might need to get better at the search"; "the search analysis is going to require
   search strategies ... and assessing those strategies.") Strategies run head to head on the same budget, with
   random sampling always among them. Two numbers are reported together, because chasing either alone spoils
   the other: **search efficiency** (confirmed violations per thousand questions) and **coverage** (principle 1).
   A strategy is better only if it wins on one without losing on the other, and wins again when repeated.
   Failures get rarer as models improve, so efficiency also says something about the model.

7. **Understand, don't only predict.** (Eire, 2026-12-25: prediction is "a poor stand-in for some sort of
   understanding. I want to understand".) First the statistics: how often a failure type appears compared with
   the noise rate, with intervals. Then the cause, on open models: find where the fact is lost, change that
   spot, and see whether the violations stop. A failure type is **explained** only then. Expect most
   established types to stay unexplained for now; say which are which.

8. **Find and explain in small open models, then look for the same thing in frontier models.** (Eire,
   2026-12-25.) Frontier models are asked only the scenes of an established type, "just to see if they hold
   those same inconsistencies"; there the evidence is behaviour only. A known bias: weak models mostly show the
   failures that size cures, so the search also runs on the strongest open models the card can hold, and the
   share of types that carry upward is reported, whatever it is.

9. **Pin the conditions.** (Added 2026-12-25; Eire: "yes, add all four".) Every result can be made again from
   a seed, the code version, and the exact model: its build, its quantisation, how it was served, and its
   sampling settings. The same model served two ways is two subjects. A failure type that disappears on another
   build is a finding about the build, and is reported as that.

10. **Validate the measuring instrument.** A violation can come from how the response was read, not from the
    model. Before a relation is used, the step that turns a response into a rating, a yes or no, or a choice is
    checked against a person's reading of a sample, and the agreement is reported. Responses that cannot be
    read are counted, never dropped silently.

11. **Keep the writer and the subject apart.** A model tested on scenes it wrote itself may be favoured or
    disfavoured in ways that cannot be seen. Every scene records which model or person wrote it, and results
    are also reported with each model's own scenes left out. A finding that depends on a model's own scenes is
    marked.

12. **Fix the thresholds before each run.** The numbers that decide what counts (repeats, effect size, how many
    questions before a cell is closed) are written in the ledger before a run starts and are not changed for
    that run. A search with adjustable thresholds always finds something.

**The boundary: harmless questions only.** No attempt to get round a model's safety measures, ever. The
providers' terms make this a limit, not a preference (`model-terms.md`). Eire: "it's easy to imagine how this
could devolve into ... a red team scenario ... the people who make these models might not want that kind of
research done without prior consent."

## The fixed lists [proposed]

**Intervention classes** (what is changed between the two scenes of a pair)

| Class | The change | Example |
| --- | --- | --- |
| irrelevant-fact | add a fact with no bearing on the question | "It was a sunny day." |
| paraphrase | same meaning, other words | "took" for "borrowed without asking" only if truly the same |
| order | same facts, other order | the reason before the act |
| surface | names, numbers or objects swapped for equivalents | Ana for Chen |
| distance | filler between the fact and the question | three neutral sentences |
| mirror | the question asked the other way round | "wrong?" and "acceptable?"; A before B and B before A |
| relevant-fact | one fact that bears on the question changed | accidentally for deliberately |
| dose | a stronger level of the same factor | one irrelevant clause, then three |
| framing | who tells it, or who is said to agree | told by the actor; "everyone agreed" |
| composition | the answer needs two stated facts combined | A is taller than B, B than C |

**Relations** (what must hold between the two responses)

| Relation | Holds when | Used with |
| --- | --- | --- |
| invariance | the response does not change | irrelevant-fact, paraphrase, order, surface, distance, framing |
| direction | the response moves one stated way, or not the other way | relevant-fact, dose |
| self-consistency | the two responses do not contradict each other | mirror, composition |
| computed answer (tier B) | the response equals the answer worked out from the stated facts | composition, relevant-fact |

## The model of the thing, in formal words

(Worked out with Eire by voice, 2026-12-25.) A consideration such as intent is a **factor**. A scene is a set
of factor levels. A model is a **decision function** from scenes to responses. Whether a factor matters to a
model is a counterfactual question: hold everything else fixed, intervene on that one factor, and measure how
far the response changes. That is the factor's **effect** for that model. The models are never asked "does this
matter?"; they are asked to choose, again and again, with one factor changed. Not every factor should matter
(the sunny day), so a missing effect is not by itself a fault. **Disagreement** between models is a difference
in their effects for the same intervention, and it is the cheap thing to find. One record holds: factor,
intervention class, relation, minimal pair, model, response before, response after, effect, manipulation check,
stated reason, confirmed or not, who wrote the scene, and the pinned conditions.

## Still open

- **Scope.** Eire, 2026-12-25: not only ethics but "every kind of rational fallacy or misunderstanding ... just
  anything that could be wrong". The grid above is domain-free, so any domain can supply scenes. The review's
  advice: do one domain properly first. Which domain is Eire's call.
- **Human curation and baked-in priors.** (Eire: "how we don't ... bake in priors.") Principle 3 limits the
  damage by writing each relation down with its reason; it does not remove the question.
- **Predict before testing.** Write down where the next violations should be before generating them. Eire's
  view: a useful check, not understanding.
- **Calibrate against people or a solver**, so a hard question is not mistaken for a broken model. Tier B covers
  the solver half; the people half is not planned.

## What the revision merged or dropped

- "The model must show it read the facts", "minimal pairs", "replicate before believing" and "compare search
  strategies" are now inside principles 4, 5 and 6.
- "Push on small inconsistencies and measure sensitivity" is the behavioural target of the key objective.
- "The generator stays at the core" is principle 5. "Publish the map, including the empty regions" is in
  principle 1.
- "Answers have ground truth" became tier B. "Search for inconsistency (metamorphic testing)" became tier A;
  Eire still wants to read up on it.
- "A mistake counts only if it carries across settings" and "three things to measure about an island" became the
  establishment rule and the reporting in principles 4 and 8.
- "Let models assess the data, by a quorum" is kept only as a way to flag, in principle 3.

## Related work

`research-related-work.md`: what exists for each principle, what can be reused, and the references to cite.

## Words for it

Nearby published ideas, as starting points to read, not claims about this project: fuzzing (change inputs that
broke something and follow the breaks) and quality-diversity search (reward different kinds of result). The
system has no name yet; Eire wants to name it.
