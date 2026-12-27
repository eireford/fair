# Literature check: entity tracking, "knows but does not use", and evaluation at scale

Date: 2026-12-26

**Summary.** The worry is mostly right: entity and state tracking, linear probes that read the right answer when the
output is wrong, yes/no answer bias, and procedurally generated evaluations are all well covered, and several 2026
papers come very close to this project's third finding. What I could not find published is the exact middle-holder
result (a model saying "Yes, they have it" about someone who received the object and then gave it away), nor a
general method that searches generated metamorphic pairs for failures and then places each failure inside the model.
So the project is not new ground, but it has a small, specific gap to stand in, provided it cites the close work and
controls for the plain yes/no bias that others have already measured.

## How to read this file

- Every entry was found by web search on 2026-12-26. Nothing here is from memory.
- "Opened" means I opened the paper's own page (arXiv abstract page, the HTML full text, or the project page) and
  the description comes from it. Where I read the full text and not just the abstract, I say so.
- "Unverified" means I saw the work only in a search result listing and did not open its page. Treat its
  description as a lead, not a fact.
- Venues are given as the opened page states them. Where the venue comes only from a search listing, it is marked.
- Author names are the published authors of the cited works, which the citations need. No other names appear.
- Full texts were read through a summarising tool, and two long papers were only read for their first 100,000
  characters. Check any number against the paper before quoting it.

## 1. Entity tracking and state tracking: benchmarks and studies

**The older benchmarks**

- *Towards AI-Complete Question Answering: A Set of Prerequisite Toy Tasks* (bAbI). Weston, Bordes, Chopra, Rush,
  van Merriënboer, Joulin, Mikolov. 2015, arXiv 1502.05698 (ICLR 2016 per the DBLP link on the page).
  <https://arxiv.org/abs/1502.05698>. Opened. Generated toy stories with computed answers, grouped by skill
  (chaining facts, and so on). This project's scenes are the same kind of thing: bAbI-style stories. The search
  listing says one bAbI task is "three-argument relations" (who gave what to whom); I did not open the task list,
  so that detail is unverified.
- *Tracking State Changes in Procedural Text* (ProPara). Dalvi Mishra, Huang, Tandon, Yih, Clark. NAACL 2018,
  arXiv 1805.06975. <https://arxiv.org/abs/1805.06975>. Opened. Human-written process paragraphs with labels for
  where each entity is and whether it exists. Models that did well on synthetic data did only moderately here.
- *A Dataset for Tracking Entities in Open Domain Procedural Text* (OpenPI). Tandon, Sakaguchi, Dalvi Mishra,
  Rajagopal, Clark, Guerquin, Richardson, Hovy. EMNLP 2020, arXiv 2011.08092. <https://arxiv.org/abs/2011.08092>.
  Opened. 29,928 state changes over 810 WikiHow paragraphs; the best model then scored 16.1% F1. OpenPI 2.0
  (EACL 2024, <https://aclanthology.org/2024.eacl-long.10>) is unverified.
- *Tracking shuffled objects* task in BIG-bench. Task README by its author (James Simon).
  <https://github.com/google/BIG-bench/tree/main/bigbench/benchmark_tasks/tracking_shuffled_objects>. Opened.
  N people hold N objects and swap in pairs (N = 3, 5, 7); the model completes "Alice has the ...". The README
  already names the failure this project should care about: a shallow model "may assume each person keeps their
  initial object". Early GPT models were near chance.
- TextWorld-style state tracking: I did not open a TextWorld paper. Unverified. It appears below only as the data
  used by Li et al. 2021 (per the search listing).

**The "boxes" line**

- *Entity Tracking in Language Models*. Kim, Schuster. ACL 2023, arXiv 2305.02363.
  <https://arxiv.org/abs/2305.02363>. Opened, full text read. Seven boxes, a list of operations, then "Box X
  contains the ...". Flan-T5 and GPT-3 mostly repeated the starting state and ignored the operations; only the
  GPT-3.5 models trained on code did real tracking. Difficulty was measured by how many operations touched the
  box asked about, not by total length. This is the standard citation for the field, and it already shows that
  "repeat an earlier state" is the typical error.
- *Code Pretraining Improves Entity Tracking Abilities of Language Models*. Kim, Schuster, Toshniwal. 2024, arXiv
  2405.21068. <https://arxiv.org/abs/2405.21068>. Opened. Models trained further on code track entities better
  than their base models; math training and alignment tuning give no steady gain.
- *Entity tracking emerges in sub-billion parameter language models and exceeds human performance in naturalistic
  narratives*. Drożdż, Heilbron. EMNLP 2026, arXiv 2608.18083. <https://arxiv.org/abs/2608.18083>. Opened, full
  text read. Generated room-tidying stories ("The book is in the ..."), 48 human participants. Human-level
  tracking appears at about 410 million parameters; 70-billion-class models are near ceiling. The headline is
  that tracking "degrades specifically with narrative complexity, not narrative length". **This is close to
  the project's finding 1** (length is not what breaks the model). It has no error analysis by role and no
  interpretability; the authors list both as future work.

**State tracking at longer range, including frontier models**

- *Exploring State Tracking Capabilities of Large Language Models*. Rezaee, Camacho-Collados, Pilehvar. 2025,
  arXiv 2511.10457. <https://arxiv.org/abs/2511.10457>. Opened. Three state-tracking tasks. GPT-4 and Llama 3
  track state, more so with chain of thought; older models start well and fail after some number of steps.
- *A Fine-Grained Hierarchy and Benchmark for State Tracking in Language Models* (StateBench). Petty, Merrill,
  Sabharwal. 2026, arXiv 2611.03094. <https://arxiv.org/abs/2611.03094>; blog
  <https://huggingface.co/blog/allenai/statebench>. Both opened. Four tiers from "only the first value matters"
  to "variables copy and swap" (permutation tracking). Frontier models (the blog names Gemini 3.8 Flash, Claude
  Opus 5.5, GPT-6 Sol and GPT-6 Luna) handle the two easy tiers and fall to 13% or lower on the longest problems
  of the hardest tier. A hand-off chain where only the last recipient holds the object is the "most recent value"
  kind, which is an easy tier here. So "chain length 1 to 10 does not break a 4-billion model" is what this
  hierarchy predicts.
- *WMIP: A Working-Memory-Inspired Programmable Probe of Cumulative State Tracking in Large Language Models*. Hou,
  Jiang, Li, Li, Lin, Yamada. 2026, arXiv 2603.27343. <https://arxiv.org/abs/2603.27343>. Opened. 18 models, 3 to
  100 updates, computed answers. 84.9% on one-step arithmetic but 31.7% on a number after three to seven updates;
  no model passes 10% from 50 updates on. Asking the model to write out steps lifts this to 88.0%.
- *A minimal probe of task modeling in language models*. Dai, Fan. 2026, arXiv 2605.02028.
  <https://arxiv.org/abs/2605.02028>. Opened. Counting identical items across 205 models: every model loses count
  abruptly (median 50 items). In open models "the count is decodable in early layers beyond the failure point but
  does not reach the output". That is a knows-but-does-not-use result on a state-tracking task.
- *BIG-Bench Extra Hard*. Kazemi and 19 others (Google DeepMind). 2025, arXiv 2502.19187.
  <https://arxiv.org/abs/2502.19187>. Opened. Harder replacements for the BIG-Bench Hard tasks; best
  general-purpose model 9.8%, best reasoning model 44.8% (harmonic mean). The per-task result for its
  object-tracking task is unverified.
- *MET-Bench* (multimodal entity tracking, arXiv 2502.10886) and *Scaling Laws for State Dynamics in Large
  Language Models* (Li, Raman, Wan, Samman, Lin, 2025, arXiv 2505.14892, <https://arxiv.org/abs/2505.14892>,
  opened): the second finds GPT-2 XL and Pythia-1B fall below 30% with more than 5 boxes, and uses activation
  patching to find the heads that carry state. MET-Bench is unverified.

**Theory**

- *The Illusion of State in State-Space Models*. Merrill, Petty, Sabharwal. ICML 2024, arXiv 2404.08819.
  <https://arxiv.org/abs/2404.08819>. Opened. Transformers and state-space models share limits that rule out hard
  state tracking such as composing permutations. *Transformers Learn Shortcuts to Automata* (arXiv 2210.10749) is
  unverified.

**What this says about small and frontier models.** Small models (hundreds of millions of parameters) can track
simple location or possession in short stories. Difficulty comes from the kind of update and how many things
change, more than from raw length. Frontier models still fail on long or self-referential update chains. A short
linear hand-off chain is the easy end of all of these scales.

## 2. Mechanistic interpretability of entity tracking and binding

- *Implicit Representations of Meaning in Neural Language Models*. Li, Nye, Andreas. ACL 2021, arXiv 2106.00737.
  <https://arxiv.org/abs/2106.00737>. Opened. In BART and T5, each entity's current state can be read linearly
  from the representations, and editing them changes the generated text in the expected way. This is the first
  "linear probe plus edit" result on entity state. (Data: Alchemy and TextWorld, per the search listing.)
- *How do Language Models Bind Entities in Context?* Feng, Steinhardt. 2023, arXiv 2310.17191 (ICLR 2024 per the
  search listing). <https://arxiv.org/abs/2310.17191>. Opened. Models attach "binding ID" vectors to an entity
  and its attribute; the vectors lie in a continuous subspace.
- *Representational Analysis of Binding in Language Models*. Dai, Heinzerling, Inui. 2024, arXiv 2409.05448.
  <https://arxiv.org/abs/2409.05448>. Opened. A low-rank "ordering ID" direction encodes the order of entities;
  editing along it changes which box the model thinks holds the object.
- *Fine-Tuning Enhances Existing Mechanisms: A Case Study on Entity Tracking*. Prakash, Rott Shaham, Haklay,
  Belinkov, Bau. ICLR 2024, arXiv 2402.14811. <https://arxiv.org/abs/2402.14811>. Opened. A circuit for the boxes
  task; it works by tracking the position of the right entity. Fine-tuned models use the same circuit, improved.
- *Monitoring Latent World States in Language Models with Propositional Probes*. Feng, Russell, Steinhardt. 2024,
  arXiv 2406.19501 (ICLR 2025 per the search listing). <https://arxiv.org/abs/2406.19501>. Opened. Probes read
  out propositions (who has which property). When the model answers unfaithfully (prompt injection, backdoors,
  bias), the probed propositions stay right. The authors conclude models "may encode faithful world models but
  decode them unfaithfully". **This is the Knows or Cares idea, published in 2024.**
- *Language Models use Lookbacks to Track Beliefs*. Prakash, Shapira, Sen Sharma, Riedl, Belinkov, Rott Shaham,
  Bau, Geiger. 2025, arXiv 2505.14685 (ICLR 2026 per the search listing). <https://arxiv.org/abs/2505.14685>.
  Opened. In Llama-3-70B-Instruct, character, object and state are bound by reference IDs in low-rank subspaces,
  and the model "looks back" to fetch the right state when asked. They built CausalToM, stories with
  counterfactual pairs, because existing datasets had none.
- *Mixing Mechanisms: How Language Models Retrieve Bound Entities In-Context*. Gur-Arieh, Geva, Geiger. ICLR 2026,
  arXiv 2510.06182. <https://arxiv.org/abs/2510.06182>. Opened. Position-based retrieval gets unreliable as the
  number of bound entities grows, "especially for entities in the middle of the context"; models add a lexical
  and a reflexive mechanism. Nine models, ten tasks. Relevant to a middle-holder failure, though "middle" here
  means position in a list, not role in a chain.
- *(How) Do Language Models Track State?* Li, Guo, Andreas. 2025, arXiv 2503.02854 (ICML 2025 per the search
  listing). <https://arxiv.org/abs/2503.02854>. Opened. On swap tasks, models learn one of two algorithms, both
  built on an associative scan, not step-by-step simulation.
- *Slot Machines: How LLMs Keep Track of Multiple Entities*. Bogdan, Lindsey. 2026, arXiv 2604.21139.
  <https://arxiv.org/abs/2604.21139>. Opened. One token carries a "current entity" slot and a "prior entity"
  slot, nearly orthogonal. Facts can be decoded from the prior slot but are not used from it. The authors state
  that information present in activations is not always information the model uses.
- *Do Language Models Track Entities Across State Changes?* Tang, Zhao, Franco, Wijaya, Mueller, Schuster, Kim.
  ICML 2026, arXiv 2605.30233. <https://arxiv.org/abs/2605.30233>. Opened, first half of full text read.
  Gemma-2-2B, CodeLlama-13B, Llama-3.1-70B on the boxes task with PUT, REMOVE and MOVE. The models do not update
  state step by step; they gather what they need at the last token once the question is clear. REMOVE (and the
  "out" half of MOVE) relies on a fragile, global "suppress this object" signal that is not tied to the right
  box. That gives failures the authors then confirm in behaviour (for example a removed object stays suppressed
  when put back: 0.62 of cases for the 13B model). **This is the nearest mechanistic work to the middle-holder
  failure.** A hand-off is a MOVE: the giver's side is a removal. A weak removal signal would leave the middle
  holder looking like a holder. The paper does not test possession chains or yes/no questions.
- *A retrieval conditioned rebinding circuit for dynamic entity tracking in large language models*. Oh, Demberg.
  2026, arXiv 2606.08644. <https://arxiv.org/abs/2606.08644>. Opened. A small attention-head circuit in Gemma and
  Llama carries the updated binding forward when an entity's state changes.
- Beliefs: *Language Models Represent Beliefs of Self and Others*. Zhu, Zhang, Wang. 2024, arXiv 2402.18496.
  <https://arxiv.org/abs/2402.18496>. Opened. Belief status is linearly decodable and steering it changes theory
  of mind answers. *Brittle Minds, Fixable Activations*. Bortoletto, Ruhdorfer, Shi, Bulling. 2024, arXiv
  2406.17513. <https://arxiv.org/abs/2406.17513>. Opened. Belief representations grow with size, are brittle to
  prompt wording, and activation edits can fix wrong answers.
- *Structured Decoding of World States from Language Model Representations*. Liu. 2026, arXiv 2611.41360.
  <https://arxiv.org/abs/2611.41360>. Opened. Decodes person locations, **object holders** and object locations
  from frozen model states on bAbI stories, up to 99.6% accuracy. So "who holds the object is readable from the
  inside" is published for bAbI-style stories.

**What is known about how models carry "who has the object".** Binding is carried by ID or order vectors in
low-rank subspaces. The answer is fetched late, at the question, by attention that looks back. State is not
simulated step by step. Removal is the weak operation. The current state is usually linearly readable even when
the output is wrong.

## 3. Implicit state changes and action effects

- *Tiered Reasoning for Intuitive Physics* (TRIP). Storks, Gao, Zhang, Chai. Findings of EMNLP 2021, arXiv
  2109.04947. <https://arxiv.org/abs/2109.04947>. Opened. Story pairs that differ in one sentence, one of them
  physically implausible, with labels for the states behind the judgement. Models reach high end accuracy but
  cannot back it with the right supporting states. Note the design: matched pairs.
- *ActionReasoningBench: Reasoning about Actions with and without Ramification Constraints*. Handa, Dolin,
  Kumbhar, Son, Baral. ICLR 2025, arXiv 2406.04046. <https://arxiv.org/abs/2406.04046>. Opened. Eight planning
  domains, up to 19 actions, six question types including effects of actions and state tracking. Around 59 to 74%
  on the simpler types. On indirect effects (ramifications), GPT-4o solved none and o1-preview 18.4%. Indirect
  effects are the closest formal match to "an action changes the state without saying so".
- ProPara and OpenPI (section 1) both label state changes the text does not spell out (created, destroyed, moved).
- Leads I did not open, all unverified: PASTA (participant states implied by actions in stories); MARS (ACL 2025,
  how changing an action changes the inferred state); ProPara-CRTS (IWCS 2025, adds the transitions ProPara left
  implicit).

**What they show.** Explicit moves are much easier than effects the reader must infer. Even frontier-class models
were weak on indirect effects as of the 2025 papers. I found no benchmark that isolates everyday implicit
possession changes (eating, selling, breaking) as generated minimal pairs with computed answers. That absence is
from searches, not proof.

## 4. Depth, number of hops, and the role of the entity asked about

- Length versus complexity: Drożdż and Heilbron (section 1) find complexity matters and length does not, for
  humans and models. Kim and Schuster count only operations on the queried box. StateBench shows the kind of
  update matters more than the count until inputs get long.
- Depth does hurt at larger scale: WMIP (nothing above 10% from 50 updates), StateBench, Rezaee et al., and
  ActionReasoningBench all report falling accuracy with more steps.
- *Unable to Forget: Proactive Interference Reveals Working Memory Limits in LLMs Beyond Context Length*. Wang,
  Sun. ICML 2025 workshop, arXiv 2506.08184. <https://arxiv.org/abs/2506.08184>. Opened. A key is updated many
  times; the model is asked for the latest value. Accuracy falls log-linearly as updates pile up, and the errors
  are earlier, overwritten values. A follow-up (arXiv 2603.00270) is unverified.
- *When Context Changes: Understanding Update Failures in LLMs*. Guo, Fang, Gu, Spanos, Demmel, Lavaei. 2026,
  arXiv 2609.38866 (preprint). <https://arxiv.org/abs/2609.38866>. Opened, first half of full text read.
  **The closest single paper to this project.** It names the error "stale binding" or "old-value error": the
  model answers with an earlier value of the same variable. In one model 331 of 333 failures were old values.
  Recent old values are over-chosen. A linear probe still reads the current value on those errors (mean
  probability 84.8% in one model, 82.2% in another). Patching late states recovers 78.1% of the gap, and biasing
  attention toward the current value fixes most errors in five small open models (for example 678 of 711). The
  authors separate "retaining" a value from "selecting" it. Frontier models also fail on long operation logs.
  It does not test possession hand-offs, role in a chain, or yes/no questions.
- Multi-hop facts (a different sense of "hops"): *Hopping Too Late*. Biran, Gottesman, Yang, Geva, Globerson.
  EMNLP 2024, arXiv 2406.12775. <https://arxiv.org/abs/2406.12775>. Opened. The first hop resolves early, the
  second too late; patching a later layer back into an earlier one fixes up to 66% of failures. A model for
  "place the failure, then repair it by patching".
- Theory of mind stories are also object-location chains. *Explore Theory of Mind* (ExploreToM). Sclar, Yu,
  Fazel-Zarandi, Tsvetkov, Bisk, Choi, Celikyilmaz (Meta). 2024, arXiv 2412.12175 (ICLR 2025 per the search
  listing). <https://arxiv.org/abs/2412.12175>. Opened. A program searches for story structures that models
  fail. Hi-ToM and ToMi are unverified; a search listing reports a 2026 critique (arXiv 2610.17777) that the
  right answer in Hi-ToM often equals the object's final location, a shortcut.

**Is the middle-holder failure published?** Not in the form the project found it. I ran several searches for
possession hand-off chains with a question about an earlier recipient, and found nothing that tests "received
then gave" as a role, nor the "ever received versus holds now" distinction. The neighbours are close, though:

- The old-value error (Guo et al.; Wang and Sun) is the same failure seen from the object's side: the model
  returns an earlier holder.
- The fragile removal signal (Tang et al.) is a ready mechanism for it.
- The BIG-bench README predicted "keeps the earlier owner" as the shallow strategy.
- Kim and Schuster found weak models repeat an earlier state.

So the honest framing is: a known failure family (stale state after an update), shown in a new and very small
setting, with the role of the entity as the controlled variable. The claim "depth does not matter, role does" is
supported in spirit by the complexity-not-length result, but I did not find those exact words about roles.
Also, 10 hand-offs is short by the standards of this literature. The project should say "up to 10" every time
and not "chain length does not matter".

## 5. Yes bias, answer priors, and "knows but does not say"

**Yes/no bias**

- *Calibrate Before Use*. Zhao, Wallace, Feng, Klein, Singh. ICML 2021, arXiv 2102.09690.
  <https://arxiv.org/abs/2102.09690>. Opened. Models favour certain answer labels; measuring the lean with an
  empty input and subtracting it lifts accuracy by up to 30 points. The standard citation for "a prior on the
  answer token, corrected at the readout".
- *RBCorr: Response Bias Correction in Language Models*. Bhatt, Ivanova. GEM workshop 2026, arXiv 2602.12445.
  <https://arxiv.org/abs/2602.12445>; <https://aclanthology.org/2026.gem-main.51.pdf>. Opened (abstract and first
  pages). 12 open models on yes-no, entailment and multiple-choice questions. Response bias is common; a
  log-probability correction from a small balanced calibration set removes it. The size and direction depend on
  model, dataset and prompt. Their earlier *Estimating and Correcting Yes-No Bias in Language Models* (CogSci
  2025) is unverified (the page did not load).
- *Acquiescence Bias in Large Language Models*. Braun. Findings of EMNLP 2025, arXiv 2509.08480.
  <https://arxiv.org/abs/2509.08480>. Opened. Across models, tasks and three languages, models lean toward
  **"no"**, the opposite of people.
- *Do LLMs exhibit human-like response biases?* Tjuatja, Chen, Wu, Talwalkar, Neubig. 2023, arXiv 2311.04076.
  <https://arxiv.org/abs/2311.04076>. Opened. Nine models mostly do not show the human survey biases.
- *PragWorld* (section 6). Opened, full text read. On its yes/no questions small models are heavily one-sided:
  one 1-billion model scores 10.83% on "Yes" items and 95.96% on "No" items; another shows the reverse.
- *Chain-of-Thought Reasoning In The Wild Is Not Always Faithful*. Arcuschin, Janiak, Krzyzanowski,
  Rajamanoharan, Nanda, Conmy. ICML 2026, arXiv 2503.08679. <https://arxiv.org/abs/2503.08679>. Opened. Asks
  "Is X bigger than Y?" and the reverse; models sometimes answer Yes to both or No to both and argue for it. The
  authors give early evidence that this comes from a lean toward Yes or No. This is a paired-question
  consistency test at scale on production models.
- *Anatomy of LLM Sycophancy: What a Flip Rate Hides*. Huang, Zhang. 2026, arXiv 2610.06522.
  <https://arxiv.org/abs/2610.06522>. Opened. Eleven frontier models; a yes/no readout is tangled with a shift
  toward "no" under pushback.
- Unverified leads: a PNAS 2023 paper reporting a yes-response bias in grammaticality judgements and a PNAS 2024
  reply saying it vanishes with the prompt people saw; arXiv 2607.05552 (splitting yes-no bias into stance,
  position, word and verdict); arXiv 2607.27405 (some models strongly yes-biased, others no-biased).

The plain reading: a yes/no lean is real, well measured, and goes either way depending on the model and prompt.
A result like "124 Yes out of 145" must be shown next to the same model's rate of Yes on matched items where
Yes is right, or reviewers will read it as the known bias.

**The inside is right while the output is wrong**

- *Discovering Latent Knowledge in Language Models Without Supervision*. Burns, Ye, Klein, Steinhardt. ICLR 2023,
  arXiv 2212.03827. <https://arxiv.org/abs/2212.03827>. Opened. Finds a truth direction without labels; it stays
  accurate when the model is prompted to answer wrongly.
- *The Internal State of an LLM Knows When It's Lying*. Azaria, Mitchell. 2023, arXiv 2304.13734.
  <https://arxiv.org/abs/2304.13734>. Opened. A classifier on hidden states tells true from false statements at
  71 to 83%.
- *The Geometry of Truth*. Marks, Tegmark. COLM 2024, arXiv 2310.06824. <https://arxiv.org/abs/2310.06824>.
  Opened. Truth is linear in large models; difference-in-means directions are the most causal, and pushing along
  them flips the model's treatment of a statement.
- *LLMs Know More Than They Show*. Orgad, Toker, Gekhman, Reichart, Szpektor, Kotek, Belinkov. 2024, arXiv
  2410.02707. <https://arxiv.org/abs/2410.02707>. Opened. Models can encode the correct answer yet consistently
  generate a wrong one. Truth signals do not transfer well across tasks.
- *Bridging the Knowledge-Prediction Gap in LLMs on Multiple-Choice Questions*. Park, Pyun, Jo. ICML 2026, arXiv
  2509.23782. <https://arxiv.org/abs/2509.23782>. Opened. Separate "knowledge" and "prediction" subspaces in the
  residual stream; an inference-time fix aligns them.
- *The Knowing-Saying Gap: When Probes See Errors that Confidence Misses*. Goel, Bandyopadhyay, Shenk. 2026, arXiv
  2608.07528. <https://arxiv.org/abs/2608.07528>. Opened. Probes spot corrupted context almost perfectly yet say
  little about whether the final answer is right. A caution: probe-readable is not the same as used.
- *Effectiveness of Hidden-State Probes for Localizing Reasoning Failures*. Subhnil, Belkhiter, Miehling, Dahlgren
  Lindström, Daly. NeurIPS 2026 workshop, arXiv 2610.22046. <https://arxiv.org/abs/2610.22046>. Opened. On 4B and
  8B reasoning models, no probe finds the failing step better than a rule based on trace length. A negative
  result on placing failures with probes.
- *SimpleToM*. Gu, Tafjord, Kim, Moore, Le Bras, Clark, Choi. ICLR 2026, arXiv 2410.13648.
  <https://arxiv.org/abs/2410.13648>. Opened. A behavioural version of the same split: models state a character's
  knowledge correctly, then fail to use it to predict or judge behaviour.
- An open repository, "machine-blindsight" (not a paper, run dated 2026-11-11),
  <https://github.com/pranavsaikosaraju/machine-blindsight>. Opened. Generated yes/no and true/false items with
  exact answers, two small Qwen models, a probe that is right 91 to 99% of the time when the answer is wrong, a
  "False" response bias on negated items, and steering along the truth direction that fixes 91 to 97% of errors.
  **This is nearly the project's finding 3 in recipe and result**, on arithmetic and city facts, not entity
  tracking.
- Unverified leads (search listing only): *Knowing but Not Showing: LLMs Recognize Ambiguity but Rarely Ask
  Clarifying Questions* (Su, Cardie, 2026, arXiv 2605.25284), the same gap for ambiguity; *Inside-Out: Hidden
  Factual Knowledge in LLMs* (arXiv 2503.15299); *Learned but Not Expressed* (arXiv 2603.18013); *Why Models Know
  But Don't Say* (arXiv 2603.26410). The number of 2026 titles of this shape shows how crowded the framing is.
- Also sections 2 and 4: Feng, Russell and Steinhardt; Guo et al.; Dai and Fan; Bogdan and Lindsey.

**Is finding 3 already published?** In kind, yes, many times: a linear direction reads the right answer, steering
along it fixes the output, and the wrong output comes from a readout problem. On state updates in particular,
Guo et al. already show it. What I did not find is the specific split of a constant Yes into "weak answer signal
at the output plus a large fixed lean toward Yes", measured on entity tracking. Each half is known (calibration
work for the lean; probe work for the signal). The combination on this task is a modest addition.

## 6. Minimal pairs, metamorphic or counterfactual tests, combined with interpretability

- *Beyond Accuracy: Behavioral Testing of NLP models with CheckList*. Ribeiro, Wu, Guestrin, Singh. ACL 2020,
  arXiv 2005.04118. <https://arxiv.org/abs/2005.04118>. Opened. The source of generated behavioural tests in NLP.
  Its invariance and directional tests are metamorphic relations by another name (the search listing names the
  three test types). No look inside the model.
- *PragWorld*. Vashistha, Bibhuti, Naik, Tutek, Aditya. AAAI 2026, arXiv 2511.13021.
  <https://arxiv.org/abs/2511.13021>. Opened, full text read. **The closest match to the project's method.**
  Seven minimal alterations to conversations, yes/no questions about entity state, separate "flip" and
  "invariant" accuracy, ten models, then patching and MLP ablation to find which layers help or hurt, then a
  fine-tuning fix. Differences from this project: the pairs start from existing datasets and an LLM, not a
  generator with computed answers; the localisation is by whole layer, with no probes, directions or steering;
  the entity-tracking analysis is behavioural only.
- CausalToM in the lookbacks paper (section 2). Built because causal analysis needs counterfactual pairs. Pairs
  made for interpretability, not as a search for failures.
- *CausalGym*. Arora, Jurafsky, Potts. 2024, arXiv 2402.12560. <https://arxiv.org/abs/2402.12560>. Opened.
  Linguistic minimal-pair suites turned into a benchmark for causal interpretability methods on Pythia models.
- *MIB: A Mechanistic Interpretability Benchmark*. Mueller, Geiger, Wiegreffe and 22 others. ICML 2025, arXiv
  2504.13151. <https://arxiv.org/abs/2504.13151>. Opened. Standard tasks with counterfactual inputs to score
  circuit-finding and variable-finding methods.
- Guo et al. (section 4): generator-controlled items plus a "paired wording test", then probes, patching and an
  attention fix. Tang et al. (section 2): behaviour predicted from the mechanism, then confirmed. TRIP (section
  3): matched story pairs. Arcuschin et al. (section 5): reversed question pairs.
- Software-testing papers that use the words "metamorphic testing" for LLMs (for example on program repair) came
  up in search; none looked inside the model. Unverified.

**Has anyone combined a generated metamorphic-pair search for failures with placing them inside the model?** Not
as a named, general pipeline that I could find. The parts are all standard: minimal pairs for patching are the
normal way to do causal interpretability, and CheckList-style tests are the normal way to find failures. PragWorld
is the nearest end-to-end example and Guo et al. the nearest in depth. The project's version (labelled
same-or-flip relations from a generator, used first to find failures and then as the patching pairs) is a tidy
combination more than a new idea. Interpretability papers rarely use the term "metamorphic", so a search by that
word under-counts the prior work.

## 7. Public frameworks for generating such questions at scale

**From the large labs and evaluation groups**

- *Discovering Language Model Behaviors with Model-Written Evaluations*. Perez and 62 others (Anthropic). 2022,
  arXiv 2212.09251. <https://arxiv.org/abs/2212.09251>. Opened. Models write the test items, many of them yes/no;
  154 datasets released.
- Petri (Anthropic, 6 October 2025). <https://alignment.anthropic.com/2025/petri>. Opened. Open-source auditor
  agents run multi-turn scenarios from written seeds; a judge scores 36 dimensions; 14 frontier models tested.
  Built on Inspect. It audits behaviour, not internals. One appendix study used 8,000 generated True/False logic
  questions with known answers, which shows templated items with computed answers are used when wanted. A Petri
  2.0 post and "automated behavioral audit" sections in 2026 system cards appear in search listings; unverified.
- Bloom (Anthropic, 19 December 2025). <https://alignment.anthropic.com/2025/bloom-auto-evals>. Opened. Open
  source; four stages (understanding, ideation, rollout, judgment) turn one described behaviour into many
  scenarios and a rate.
- Inspect (UK AI Security Institute, with Meridian Labs). <https://inspect.aisi.org.uk>. Opened. Open-source
  framework of datasets, solvers and scorers. The count of ready-made evals is from a search listing; unverified.
- OpenAI Evals. <https://github.com/openai/evals>. Opened. Open framework and registry with templates and
  model-graded evals.
- *GSM-Symbolic*. Mirzadeh, Alizadeh, Shahrokhi, Tuzel, Bengio, Farajtabar (Apple). ICLR 2025, arXiv 2410.05229.
  <https://arxiv.org/abs/2410.05229>. Opened. Templates make many variants of each maths problem. Scores drop
  when only numbers change, and by up to 65% when one irrelevant clause is added. This is metamorphic testing by
  template, done by a large lab.
- *DyVal*. Zhu, Chen, Wang, Gong, Yang, Xie (Microsoft among them). ICLR 2024, arXiv 2309.17167.
  <https://arxiv.org/abs/2309.17167>. Opened. Graph-based generation of reasoning items with a difficulty dial.
- *Michelangelo*. Vodrahalli, Ontanon, Tripuraneni and 21 others (Google DeepMind). 2024, arXiv 2409.12640.
  <https://arxiv.org/abs/2409.12640>. Opened. Synthetic, automatically scored long-context tasks that query a
  hidden structure built up over the context.
- BIG-Bench Extra Hard (Google DeepMind), ExploreToM (Meta), StateBench (Allen Institute for AI): see sections 1
  and 4. All opened.
- *Reasoning Gym*. Stojanovski, Stanley, Sharratt, Jones, Adefioye, Kaddour, Köpf. NeurIPS 2025, arXiv 2505.24760.
  <https://arxiv.org/abs/2505.24760>. Opened. Over 100 procedural generators with verifiers and difficulty
  settings, built for training as much as testing.
- AutoBencher and LiveBench came up in search; unverified.

**What is public, in plain terms.** Yes: generating questions by template or by model, with computed or judged
answers, at scale, is ordinary practice, and the tools are open. Entity and state tracking in particular has
public generators (boxes, StateBench, ExploreToM, WMIP, Reasoning Gym).

**What cannot be known.** Whether any lab runs a suite of entity-tracking minimal pairs internally. What internal
evaluation suites hold beyond what papers and system cards say. Whether labs join such suites to interpretability
tools as routine. How much of the public tooling is what they use day to day. I found no public statement either
way, and absence of a statement is not evidence.

## Closing

### What is already covered

- Generated stories with computed answers for state tracking (bAbI, boxes, StateBench, WMIP, ExploreToM).
- Small models can track simple state in short stories; frontier models fail on long or self-referential chains.
- Complexity and kind of update matter more than length at short range (Drożdż and Heilbron; StateBench).
- Models answer with an earlier state after an update (Kim and Schuster; Wang and Sun; Guo et al.).
- Removal is the weak operation inside the model (Tang et al.).
- "Who holds it" and other entity state is linearly readable (Li et al. 2021; Liu 2026; propositional probes).
- The right answer is readable inside while the output is wrong, and steering or patching fixes it (Marks and
  Tegmark; Orgad et al.; Park et al.; Guo et al.; Dai and Fan; the machine-blindsight repository).
- Information can be present and unused (Bogdan and Lindsey; Goel et al.).
- Yes/no answer bias, and correcting it at the readout (Zhao et al.; Bhatt and Ivanova; Braun; PragWorld).
- Minimal alterations plus yes/no questions plus layer patching on entity state (PragWorld).
- Counterfactual pairs as the basis of causal interpretability (CausalToM, CausalGym, MIB).
- Template and model-written evaluation at scale, with open tools (section 7).

### What looks open

- **The middle-holder failure as a role effect in possession chains.** Fairly sure it is unpublished in this exact
  form: several targeted searches found no test of "received then gave" or "ever received versus holds now".
  Less sure it is surprising: it is an instance of the stale-state error, and a reviewer will say so.
- **Tying that failure to the removal mechanism.** Moderately sure this is open. Tang et al. give the mechanism
  on boxes and Guo et al. give retain-versus-select on overwrites; nobody I found has shown either on hand-offs,
  or checked whether the giver's "no longer has it" signal is the weak part.
- **Splitting a constant Yes into answer signal and fixed lean, on a state-tracking task.** Moderately sure the
  specific measurement is open; both halves are standard, so the novelty is small.
- **Labelled same-or-flip relations from a generator, used both to find failures and as patching pairs, as a
  reusable method.** Low to moderate confidence that this is open. PragWorld and Guo et al. each do most of it,
  and interpretability papers do not use the word "metamorphic", so I may have missed close work.
- **Implicit possession changes (eating, selling, breaking) as generated minimal pairs with a look inside.**
  Moderately sure this is open: the benchmarks I found are either human-written or planning-domain, and none
  pairs them with probes. I did not open three of the leads, so this is the least checked item.
- **The same tests across vendors' small open models, with humans as a baseline.** Not open: Drożdż and Heilbron
  did the human comparison, and several papers span model families.

How sure overall: this was one day of searching and reading abstracts and a few full texts, not a systematic
review. Recent months (late 2026) are thinly indexed. "I found nothing" means exactly that.

### What to cite and build on first

1. Guo et al. 2026, *When Context Changes* (arXiv 2609.38866): stale binding, retain versus select, probes,
   patching, attention fix. Closest overall; position the project against it first.
2. Tang et al. 2026, *Do Language Models Track Entities Across State Changes?* (arXiv 2605.30233): parallel
   gathering at the last token and the fragile removal signal. The likely mechanism for the middle holder.
3. Kim and Schuster 2023, *Entity Tracking in Language Models* (arXiv 2305.02363): the field's base task and the
   "repeats an earlier state" error.
4. Drożdż and Heilbron 2026 (arXiv 2608.18083): complexity, not length; small models suffice; human baseline.
5. Vashistha et al. 2026, *PragWorld* (arXiv 2511.13021): minimal alterations, yes/no, flip and invariant
   accuracy, layer patching, and the size of yes/no skew in small models.
6. Feng, Russell and Steinhardt 2024, *Propositional Probes* (arXiv 2406.19501), with Orgad et al. 2024 (arXiv
   2410.02707): the published statement of "faithful inside, unfaithful at the output".
7. Zhao et al. 2021, *Calibrate Before Use* (arXiv 2102.09690), with Bhatt and Ivanova 2026 (arXiv 2602.12445):
   how to measure and remove the Yes lean before claiming anything about the model's belief.
8. Prakash et al. 2025, *Lookbacks* (arXiv 2505.14685), with Gur-Arieh et al. 2025 (arXiv 2510.06182): how the
   answer is fetched at the question, and why middle entities are fetched less reliably.
