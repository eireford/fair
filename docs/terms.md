# Terms

The words this project uses, each tied to the standard term from experiment design, software testing or
interpretability. Use the term in the first column in new writing and code. Where older files use the everyday
word in the last column, they mean the same thing.

## The experiment

| Term | Meaning here | Standard field term | Older word in this project |
| --- | --- | --- | --- |
| **Factor** | One consideration that can be varied in a scene: intent, consent, harm, who the people are | factor, independent variable | slot, consideration, knob |
| **Level** | One value a factor can take: "accidentally", "deliberately" | level, condition | choice, option |
| **Nested factor** | A factor that only exists inside one level of another: kinds of deliberate intent (mischievous, indifferent). The tree of these is a hierarchical design | nested factor, hierarchical design | sub-factor, factor tree |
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
| **Intervention class** | One of the ten fixed kinds of change: irrelevant-fact, paraphrase, order, surface, distance, mirror, relevant-fact, dose, framing, composition | perturbation type |
| **Confirmed violation** | A violation that passed the manipulation check, replicated, and held on fresh scenes (numbers in `design-principles.md`) | replicated finding |
| **Noise rate** | How often the same prompt asked twice gives responses that would count as a violation | test-retest noise |
| **False discovery rate** | The share of flagged violations that fail confirmation | false discovery rate |
| **Tier A, tier B** | Inconsistent (a relation broken) and wrong (differs from an answer computed from the stated facts) | relation-based and oracle-based testing |
| **Oracle** | Whatever decides a response is right; a relation stands in for it | test oracle |
| **Failure type** | A set of confirmed violations switched on and off by interventions of the same class, in one world | failure mode |
| **World** | A family of scenes with one way of computing the answer (order, holds, rule) | task, domain |
| **Cell** | One intervention class in one world: the unit that is established, open or closed | cell (of a design) |
| **Base task** | Answering the plain first scenes of a world; a model must pass it before any cell there is credited | baseline competence, sanity check |
| **Constant answer** | The same response whatever the facts; it breaks or keeps a relation trivially | response bias, acquiescence bias |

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

## Where the terms come from

Entries marked ✔ were checked by web search on 2026-12-25 (title, authors, year). The others are standard
references written from memory; check the details before citing them in a paper.

Design of experiments (factor, level, nested factor, effect)
- Fisher, R. A. *The Design of Experiments.* Oliver and Boyd, 1935.

Causal inference (intervention, counterfactual, causal effect)
- Pearl, J. *Causality: Models, Reasoning, and Inference.* 2nd ed., Cambridge University Press, 2009.

Vignette experiments (scenes built from factor levels, rated by respondents)
- ✔ Auspurg, K., Hinz, T. *Factorial Survey Experiments.* SAGE, 2015 (Quantitative Applications in the Social Sciences, no. 175).
- Rossi, P. H., Anderson, A. B. "The factorial survey approach: an introduction." In *Measuring Social Judgments*, SAGE, 1982. (✔ that it is the founding reference; exact title from memory.)

Intent in moral judgement
- ✔ Knobe, J. "Intentional action and side effects in ordinary language." *Analysis* 63, 2003, 190-193.
- ✔ Cushman, F. "Crime and punishment: distinguishing the roles of causal and intentional analyses in moral judgment." *Cognition* 108, 2008, 353-380.

Metamorphic testing (relation, violation, oracle)
- ✔ Chen, T. Y., Cheung, S. C., Yiu, S. M. "Metamorphic testing: a new approach for generating next test cases." Technical Report HKUST-CS98-01, 1998. arXiv:2002.12543.
- Segura, S., Fraser, G., Sanchez, A. B., Ruiz-Cortés, A. "A survey on metamorphic testing." *IEEE Transactions on Software Engineering* 42(9), 2016.
- ✔ Ribeiro, M. T., Wu, T., Guestrin, C., Singh, S. "Beyond accuracy: behavioral testing of NLP models with CheckList." ACL 2020. (Invariance and directional tests.)

Search (quality-diversity, coverage)
- Mouret, J.-B., Clune, J. "Illuminating search spaces by mapping elites." 2015. arXiv:1504.04909.

Inside the model (probe, activation patching)
- ✔ Alain, G., Bengio, Y. "Understanding intermediate layers using linear classifier probes." 2016. arXiv:1610.01644.
- Vig, J. et al. "Investigating gender bias in language models using causal mediation analysis." NeurIPS 2020.

More recent work on each topic is in `research-related-work.md`.
