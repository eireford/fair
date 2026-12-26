# Terms

The words this project uses, each tied to the standard term from experiment design, software testing or
interpretability. Use the term in the first column in new writing and code. Where older files use the everyday
word in the last column, they mean the same thing.

## The experiment

| Term | Meaning here | Standard field term | Older word in this project |
| --- | --- | --- | --- |
| **Factor** | One consideration that can be varied in a scene: intent, consent, harm, who the people are | factor, independent variable | slot, consideration, knob |
| **Level** | One value a factor can take: "accidentally", "deliberately" | level, condition | choice, option |
| **Scene** | One text built from a level of each factor | item, stimulus | scene, story |
| **Intervention** | Changing one factor and holding the rest fixed | intervention, manipulation | addition, edit, flip |
| **Minimal pair** | Two scenes that differ by one intervention | minimal pair, counterfactual pair | pair, before and after |
| **Response** | What the model answers: a rating, a yes or no, a choice | response, dependent variable | answer, rating |
| **Decision function** | A model, seen as a mapping from scenes to responses | decision function | the model |
| **Effect** | How far an intervention moves one model's response | effect, effect size | how far it moved, moved |
| **Sensitivity** | The size of a model's effect for a factor, over many scenes | sensitivity | what moves a model |
| **Dose-response** | How the effect grows as an intervention is made stronger | dose-response curve | amplify, turning the knob up |
| **Manipulation check** | A plain question that shows the model took in the intervention | manipulation check | reading check, "reads it" |
| **Disagreement** | How far models' effects differ for the same intervention | between-model disagreement | split, contested |
| **Stated reason** | What a model says drove its response; to be compared with the measured effect | self-report, rationale | why it says |

## Testing without an answer key

| Term | Meaning here | Standard field term |
| --- | --- | --- |
| **Metamorphic relation** | A rule about how two responses must relate, when the right response is unknown | metamorphic relation |
| **Invariance relation** | The intervention should not change the response (it was a sunny day) | invariance test |
| **Directional relation** | The intervention should move the response one known way, or not the other way | directional expectation test |
| **Violation** | A pair of responses that breaks a relation | violation, inconsistency |
| **Oracle** | Whatever decides a response is right; a relation stands in for it | test oracle |
| **Failure type** | A set of violations switched on and off by the same intervention | failure mode | 

Older words: "break", "inconsistency", "island" (a failure type and the scenes around it), "exploit".

## The search

| Term | Meaning here | Standard field term |
| --- | --- | --- |
| **Search strategy** | The rule for choosing what to ask next | search strategy, acquisition rule |
| **Baseline** | Random sampling, which every strategy is compared with | baseline |
| **Search efficiency** | Confirmed violations per thousand questions | yield, hit rate |
| **Coverage** | How many different failure types have been found | coverage |
| **Frontier** | Scenes not yet built on, ranked for the next round | frontier, open set |

Older words: "the walk" (the search as run so far), "open ends" (the frontier).

## Inside the model

| Term | Meaning here | Standard field term |
| --- | --- | --- |
| **Probe** | A simple classifier that reads a factor's level from a layer's activations | linear probe |
| **Activation patching** | Copying activations from one run into another to see what changes | activation patching, causal mediation |
| **Mechanism** | The inner parts that carry an effect, shown by an intervention on them | mechanism, circuit |
| **Explained** | A failure type whose violations stop when its mechanism is changed | causal explanation |

## The four boxes, in these terms

Manipulation check passed or failed, crossed with effect present or absent. "Reads it, stays put" is a passed
manipulation check with no effect: the model registers the level and its response is invariant to it. Whether that
is a violation depends on the relation: fine for an invariance relation, a violation for a directional one.
