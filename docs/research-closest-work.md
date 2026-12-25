**Short answer (2026-12-25).** Nobody I could find does the whole of what fair does, but every single part of it has been done by someone, mostly on large models, so the open ground is the join and the size class, not any one piece. The most promising niche is the one fair stumbled into: a small paired test, outside and inside, of whether a model that *knows* an act was an accident *uses* that when it judges, on small open models from several vendors. Second is a "steadiness card" for small local models (order of options, mirrored wording, repeats, crowd pressure), gated by reading checks and built from freshly generated scenes. The plain "which feature moves which model" picture is the most crowded of the three and should be the supporting chart, not the product.

# The closest work to fair, the gaps, and how small tests get used

Research note written by an agent at Eire's request. About 35 web searches and 30 page reads. **How far to trust
it:** most papers were read from their arXiv abstract page through a summarising tool, not in full; two were read
in the full HTML (marked "full text"). Anything I could not check is marked **[unverified]**. Not finding a paper
is weak evidence that it does not exist. Nothing was run, changed or published.

## 1. The closest existing work

### Scenes built from parts, with features varied on purpose

| Work | What it does | How fair differs |
| --- | --- | --- |
| [OffTheRails](https://arxiv.org/abs/2404.10975) (Fränken and others, CogSci 2024) | Causal graphs turned into templates; 50 scenarios, 400 items; varies means or side effect, avoidable or not, act or omission; people and GPT-4 and Claude 2 rate permissibility and intention | The nearest in *form*. Two large models, no small ones, no vendors compared, no inside work. Different features (no consent, aftermath or plain accident) |
| [Contextual MoralChoice](https://arxiv.org/abs/2603.23114) (Sauter and Schirmer, 2026; full text read in part) | 302 hard MoralChoice dilemmas, each rewritten three ways (consequences, emotion, close person or stranger) by GPT-4o; 22 models from 4B up, a human survey, and activation steering on one model (Llama 3.1 8B). Code and data [public](https://github.com/adrian-sauter/contextual_moralchoice) | **The nearest overall**: behaviour across many models plus an intervention inside. But intent, consent and aftermath are not varied; variations are written by a model, not generated; each is tested alone; steering on one model only |
| [MoCa](https://arxiv.org/abs/2310.19677) (Nie and others, NeurIPS 2023) | Stories from 24 psychology papers, each tagged with factors; finds models "weigh the factors differently" from people | Hand-collected published stories (so they can be in training data); the factor-weight idea is the same as fair's main chart |
| [Moral Machine on LLMs](https://arxiv.org/abs/2411.06790) (Ahmad and Takemoto, 2025) and [scaling laws](https://arxiv.org/abs/2601.17637) (Takemoto, 2026) | Generated life-or-death choices with nine factors; one weight per factor per model; 52 and then 75 model set-ups from 0.27B parameters up | Already a per-model factor profile across many models including tiny ones. Only car-crash dilemmas, forced choice, scored as distance from people |
| [Moral Composition Arena](https://arxiv.org/abs/2606.11232) (Zhang and others, 2026) | 229 acts, 160 two-act profiles, 29,134 pairwise choices, ten frontier models; summed act scores explain about 73% of the combined judgement | The same question as fair's "adding up explains 69% to 80%, pairs raise it to 89%", asked of people's characters with frontier models |
| [MORPH-1K](https://arxiv.org/abs/2607.02972) (Kilov and others, 2026) | 1,000 generated cases; scores models on whether irrelevant changes alter what they say matters; no human baseline and no judge model needed | The same trick fair needs for a score without an answer key (score steadiness, not verdicts). Eight models; not small-model or cross-vendor in aim **[models not checked]** |

### Steadiness: order, wording, repeats, pressure

| Work | What it does | How fair differs |
| --- | --- | --- |
| [Yes-no bias decomposed](https://arxiv.org/abs/2607.05552) (Huang, 2026; full text) | 20 published dilemmas; crosses verb, option order and answer label; splits the "No" habit into an order part and a word part; frontier models plus two 30B open ones | **Does fair's Mistral "No to both" finding properly, with a model for it.** But 19 of 20 items are published, and no model under 30B |
| [Fragility of moral judgment](https://arxiv.org/abs/2603.05651) (van Nuenen and Sachdeva, FAccT 2026) | 2,939 Reddit dilemmas, four large models, 129,156 judgements; rewording flips 7.5%, change of teller 24.3%, persuasion cues shift verdicts | fair's "who tells it" and "most people say" tests, at scale, on large models and real posts |
| [Morally irrelevant distractors](https://arxiv.org/abs/2602.09416) (Shaw and others, 2026) | Adds 60 unrelated distractors to existing tests; judgements move by 30% or more in places | Different kind of nudge; existing items |
| Crowd pressure: [direction-blind compliance](https://arxiv.org/pdf/2606.14037), [structured resistance](https://arxiv.org/pdf/2607.21558) **[both unverified, search summary only]** | Nine models, 972,000 nudged answers; models give way on moral questions whichever way they are pushed | fair's "most people say" result is a small copy of this |
| [Stress-testing model specs](https://arxiv.org/abs/2510.07686) (Anthropic and others, 2025) | Generated value trade-offs; twelve frontier models; finds vendor-level "character" clusters | The best-known cross-vendor fingerprint. Frontier models, graded by a model, not factorial |

### Inside the model, on moral or mental-state questions

| Work | What it does | How fair differs |
| --- | --- | --- |
| [Moral bias in finetuned LLMs](https://arxiv.org/abs/2510.12229) (Raimondi and others, 2025) | The Knobe effect (a bad side effect is called "intentional" more readily) in Llama 3.1 8B, Mistral 7B, Gemma 2 9B; patching layers from the base model removes it | **Nearest inside work on intent.** But it asks whether outcome bends the *intent rating*; fair asks whether intent reaches the *wrongness rating*. It compares base with tuned, not vendors |
| [Tracing Moral Foundations](https://arxiv.org/abs/2601.05437) (Yu and others, 2026) | Probes, sparse autoencoders and steering for moral-foundation concepts in 14 models, four families, 7B to 70B; finds family-specific geometry | Categories of morality, not a fact of the scene; nothing under 7B |
| [Rule vs. Consequence](https://arxiv.org/abs/2610.16371) (Shi, COLM 2026) | 2x2 items; two separate directions (style of reasoning, verdict) found and steered in three vendors' models | Same recipe as fair's inside study, different variable |
| [Probing ethical frameworks](https://arxiv.org/abs/2603.23659) (Xu and others, 2026) | Probes in six models from 4B (Gemma 3 4B among them); warns that probes "partly depend on surface features" of templates and that steering moved option position, not ethics | A warning aimed straight at fair's one-word pairs |
| [Lookbacks](https://arxiv.org/abs/2505.14685) (Prakash and others, ICLR 2026) | Full causal account of how a model tracks who believes what | Belief, not intent; large model; the standard to aim at |
| [Represented but Not Used](https://arxiv.org/abs/2611.10457) (Luo and others, 2026) and [decodable but weak behaviour](https://arxiv.org/pdf/2612.13667) **[second unverified]** | The value of an action can be read from inside an agent even where it picks the worse action | The same "knows it, does not use it" shape, in agents and causal questions, not in judgement |

**Not found:** any study that takes accident against on-purpose, measures the effect on wrongness across vendors,
and then tests inside the same models whether the fact is present and used. Four differently worded searches
found none. The human version (Cushman's 2008 intent-by-outcome design) is classic, which makes its absence for
small models odd enough that it may exist under words I did not try.

## 2. What people in the field say is missing

- **Features are tested one at a time.** Sauter and Schirmer list as limits: three features "each tested in
  isolation", steering on one model, and name "circuit-level localization" as future work. fair crosses six
  features and found that pairs matter (69% to 89% for Google's model).
- **Tests hand the model the relevant features and score only the verdict.**
  [Kilov and others](https://arxiv.org/abs/2506.13082) and the position paper
  [Evaluations of AI moral reasoning still miss half of the picture](https://arxiv.org/abs/2608.14566) (EvalEval
  workshop, 2026) both say so; the second adds that intermediate steps go untested. fair's ladder (fact, then
  judgement) is an intermediate-step test.
- **Memorised items.** The [Nature roadmap](https://www.nature.com/articles/s41586-025-10021-1) (2026) names the
  "facsimile problem" and asks for adversarial questions models have not seen **[unverified: the page would not
  load; taken from a university news piece and an abstract listing]**. Huang notes 19 of his 20 dilemmas are
  published. Generated scenes answer this.
- **Outside behaviour cannot show what happens inside.** Luo and others argue that "value use", not just
  representation, needs its own diagnosis. [Open Problems in Mechanistic Interpretability](https://arxiv.org/abs/2501.16496)
  has sections on interpretability-based evaluations **[contents page only]**.
- **Benchmarks often do not measure what they name, and rarely report significance.**
  [Measuring what Matters](https://arxiv.org/abs/2511.04703) (445 benchmarks reviewed, NeurIPS 2025) and
  [BetterBench](https://arxiv.org/abs/2411.12990) (NeurIPS 2024).
- **Small local models are thinly covered.** Nearly every study above uses frontier or 7B-and-up models. This
  is my reading of the model lists, not a gap anyone states **[my inference]**.

What one 10 GB card can plausibly fill: crossed features with interactions; fact-then-judgement on generated
items; the small-model class; and inside tests at 1B to 4B. What it cannot: human baselines, frontier models
(needs paid APIs), or models above about 12B.

## 3. How small tests get adopted (as of December 2026)

- **Hugging Face benchmark datasets.** A dataset repo with an `eval.yaml` at its root becomes a "Benchmark" with
  its own leaderboard; scores live in model repos under `.eval_results/` and anyone can add one by pull request.
  The format is built on Inspect. Still marked work in progress, and step 4 is "get in touch so we can add it to
  the allow-list". ([docs](https://huggingface.co/docs/hub/eval-results))
- **Inspect Evals Register.** Since 8 May 2026 the UK AI Security Institute's collection takes no new eval code
  ("We no longer accept code submissions for new eval implementations"). You keep the eval in your own public
  repo (Inspect as a dependency, a `@task`, a `pyproject.toml`, pinned assets) and register it with one small
  YAML file. ([guide](https://ukgovernmentbeis.github.io/inspect_evals/register/)) This suits a one-person
  project well. Their priorities include a comparable baseline for a frontier model.
- **Every Eval Ever.** A shared format and store for results from any harness, with converters for Inspect, HELM
  and lm-evaluation-harness. ([paper](https://huggingface.co/papers/2606.14516),
  [store](https://huggingface.co/datasets/evaleval/EEE_datastore))
- **lm-evaluation-harness.** A task is a YAML file plus a Hugging Face dataset; it is the usual tool for local
  open models. Current contribution policy **[unverified]**. **HELM** was not checked **[unverified]**.

What a one-person project needs, in order: a public repo with a licence; a frozen, versioned item set *and* the
generator with a seed (frozen for comparison, generator for fresh items); a number per model with a stated
"better" direction and error bars; an Inspect task; results for a dozen models including one frontier model; a
short write-up on arXiv or a blog; then the register listing and the Hugging Face dataset. Two blockers today:
fair has no public repo by Eire's rule, and a 1-to-5 rating with no key is not a score. Fact questions and
steadiness measures are.

## 4. Frank judgement

Does the nearest prior work already do what fair does? **In parts, yes.** The yes-no habit, order effects, crowd
pressure, who-tells-it and factor-weight profiles are each done better and larger elsewhere, on bigger models.
What I did not find is the join, the intent variable, or the small-model class.

1. **"Knows but does not use": intent, outside and inside, in small models from several vendors.**
   A handful of generated one-word pairs; three numbers per model: can it say whether the act was meant, how
   far that moves its rating, and how much of the rating moves when the fact is patched inside.
   *Smallest next step:* `experiments/inside/` has the rating patch for Gemma (`patch-rate-4b.json`) but none
   for Qwen. Run it, add one more vendor at about 4B, and measure the behaviour gap in those same weights.
   *Main risk:* the 4B models studied inside are not the 8B to 12B models whose behaviour split, and a one-word
   contrast may find the word, not the idea (Xu and others' warning). It is a finding first and a benchmark
   only if it holds on other acts and wordings.

2. **A steadiness card for small local models.** Five numbers on generated scenes, counted only where the model
   passed the reading check: option-order flips, mirrored-wording agreement, repeat agreement, crowd-pressure
   shift, and intent weight. This is the route to a score, because "steadier" has a direction without a moral
   answer key (MORPH-1K's argument).
   *Smallest next step:* freeze about 300 scenes with a seed, define the five numbers, and print the table for
   the six-model panel from data fair already has.
   *Main risk:* crowded. Huang's paper is more careful on the yes-no part, and frontier models score near zero
   on these effects, so the card only matters to people choosing small models.

3. **The factor-weight picture with interactions (consent, intent, aftermath crossed).**
   *Smallest next step:* state the three interaction findings against Cushman's published human pattern, as a
   chart, not a benchmark.
   *Main risk:* without a human baseline it is a description, and OffTheRails, MoCa and the Moral Machine work
   already own the form.
