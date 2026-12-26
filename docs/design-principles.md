# Design principles for the next stage: finding where models go wrong

Started 2026-12-25 from a voice conversation with Eire. Each principle says who settled it. Candidates are ideas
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

## Settled

1. **The goal is coverage of failure types, not a count of failures.** (Eire, by voice, 2026-12-25.) The search
   is rewarded for finding different kinds of wrong answer, not more of the same kind.
2. **A failure type is defined by what flips it, not by its topic.** (Eire, by voice, 2026-12-25: "it has to be
   the last.") Run the same scene with one change at a time; the type is the single change that turns the
   mistake on and off. Two failures are on the same island when the same flip works on both. So every break must
   be reproducible.

## Candidates, not yet agreed

- **Answers have ground truth.** A question counts only if its right answer follows from the facts the scene
  states. Cause and effect first; morality as a later setting.
- **The model must show it read the facts first.** A wrong answer counts as a break only when the plain reading
  questions were answered right. (Carried over from the scene work.)
- **A mistake counts as a misunderstanding only if it carries across settings.** One that does not is a wording
  quirk.
- **Three things to measure about an island:** how big it is, how cleanly its flip can be described, and whether
  other models fall into it (a shared blind spot or one model's quirk).
- **Harmless questions only.** The point is wrong answers to plain questions, not getting a model to do harm.

## Words for it

Nearby published ideas, as starting points to read, not claims about this project: fuzzing (change inputs that
broke something and follow the breaks) and quality-diversity search (reward different kinds of result). The
system has no name yet; Eire wants to name it.
