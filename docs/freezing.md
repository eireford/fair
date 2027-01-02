# When a test is frozen

The project owner's decision (2027-01-01): "use best practice on when to freeze". This page says what that means here. The numbers in it are [proposed].

**The rule in one sentence:** use pilots to fix the test, freeze it when it measures well, and only then ask the models that will be compared, on questions no model has been asked.

Frozen means the questions, the thresholds, the scoring and the list of what counts are fixed, and a digest covers every question. A frozen version is never edited. A mistake found later is written beside the version, and the mended test gets a new version number. Scores of different versions are never compared.

## A single experiment

Frozen just before its first question: rules, predictions and the digest of the questions go into the ledger and are pushed first. Any later change is reported as a deviation. Anything noticed afterwards is marked as seen after the run.

## A benchmark version

Frozen when every line below is true. What the scores say about any model is not on the list, on purpose: freezing because a result looks good, or waiting because it does not, would bias the test.

| Check | Passes when |
| --- | --- |
| The questions can be read | at most 5% unreadable replies in every arm, for at least six of the eight pilot models |
| The controls are quiet | a control breaks at most 5 of 100 pairs for models that pass the base task, or the arm is left out |
| There is enough evidence | at least 100 different first scenes in every world, and intervals computed over first scenes, not pairs |
| It repeats | the same model asked twice gives arm scores inside each other's intervals |
| Nothing is left to choose | the scoring code is finished, tested on made-up models, and says what happens to failed wordings, failed worlds and high controls |
| The questions are fresh | the final seeds were never used in a pilot; a second set of seeds is kept back, unpublished, to check later for models trained on the public one |

## Where the versions stand

- **0.1**: stays a draft. It asks one way only, and its `rule` world has ten different first scenes.
- **0.2**: stays a draft, and becomes the pilot. Controls in `rule` on yes or no break 12 to 36 of 100 pairs in several models, `rule` has 70 different first scenes, two scoring choices are open, and its questions have been used to find all this.
- **0.3**: the candidate. It mends those points, gets a short pilot on its own seeds, and is frozen on fresh ones when the table is met. The draft is written (2027-01-02: `fair/pairs3.py`, `experiments/benchmark3.py`) and its first pilot did not pass.
  It has ten devices in `rule`, 100 different first scenes in every arm, and by-name questions asked with the two answers in both orders. It leaves out arms with a noisy control, wordings a model cannot read, and wordings that fail the reading check.
  The first pilot (168,000 answers) was readable and repeated well, but too many arms had noisy controls. The bar for the base task was the cause: a model that misses one plain scene in ten
  breaks a pair by missing either scene. It is now 0.95. That was chosen after seeing the answers, so a second pilot tries it on fresh scenes.
- **The fairness test**: `fair-1` is a pilot. It may become a part of the benchmark only after passing the same table.

## Why this is the practice

Separating what was explored from what was confirmed is the point of preregistration, in [predictive modelling](https://arxiv.org/abs/2311.18807) as elsewhere. A test used while it is being developed gives scores that are too good. Questions that are public can end up in training data, so [reviews of benchmarks](https://arxiv.org/abs/2511.04703) advise keeping some back.
