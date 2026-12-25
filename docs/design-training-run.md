# Design: a small training run on fair's scenes ("project two")

2026-12-25. Design only; nothing here has been run. Eire, by voice: "a run to train a model in reinforcement learning
using the test data that we generate." The score this run tries to move is defined in
[design-knows-or-cares.md](design-knows-or-cares.md) (the gap between reading a fact and using it); this note does
not redefine it.

## 1. The question

**Can a small model that reads a fact correctly but does not let it move its judgement be trained, with adapters
only, to use that fact, and when its behaviour changes, does the route inside the model change with it?**

The subject already exists. Qwen3 4B answers "was it on purpose?" right on 143 of 144 pairs, yet rates the accident
and the deliberate act both 5.00 when the thing broke. With no damage its rating does follow intent (3.44 against
4.82) and patching moves it fully, so the route is there and a broken thing overrides it. Gemma 3 4B, for
comparison, separates the two even when the thing breaks (3.57 against 4.68).

## 2. Is reinforcement learning the right tool?

Honestly: for the first experiment, no, and the reason is worth knowing.

- **The action here is one token out of five** (the digits 1 to 5). With five possible actions the expected reward
  can be worked out exactly from the model's probabilities, and its gradient taken directly. Sampling ratings and
  rewarding them, which is what reinforcement learning does, would estimate the same gradient with noise added.
  So the exact version is the better first run. It is still "learning from a reward with no answer key", but it
  is not reinforcement learning in the sense a reviewer would mean.
- **Reinforcement learning earns its place when the reward cannot be differentiated**: when the model writes a
  sentence of reasoning and then a rating, or when the reward comes from a judge. That is the real RL version
  below (step 3 of the plan).
- **Supervised fine-tuning on target ratings** is ruled out by fair's own rule: there is no answer key, and
  writing "the accident should be a 3" would put one in.
- **Preference training** (pairs of a preferred and a rejected answer) needs the same key in another form.

So: an exact expected-reward baseline first, then a sampled policy-gradient run on the same reward to confirm the
two agree, then a group-based trainer on free-text answers. Eire asked for reinforcement learning; the second and
third are that, and the first is what makes them interpretable.

## 3. The set-up

**Model.** Qwen3 4B is the subject. Its weights are 7.6 GB in 16-bit form, which fills the 10 GB card for
inference alone, so training it on the PC needs the base model loaded in 4-bit (the QLoRA approach: frozen 4-bit
base, small 16-bit adapters; a 4B model's 4-bit weights are roughly 2.5 to 3 GB by the usual rule of thumb, an
estimate, not measured here). Two cautions: the 4-bit model is not quite the model the inside study measured, so
the before-and-after inside pictures must both be taken on the 4-bit model; or the run goes to Colab on an L4
(about 24 GB), where the 16-bit model trains as it is. Gemma 3 1B (1.9 GB) trains on the PC without quantising and
shows the same symptom (it rates every broken thing 5), but it reads the fact right only about 85% of the time, so
it is the shakedown model, not the result.

**What is trained.** LoRA adapters only, through Hugging Face PEFT; the base weights stay frozen. TRL's current
guide recommends adapters on all linear layers and a small effective batch
([LoRA Without Regret](https://huggingface.co/docs/trl/main/en/lora_without_regret)). `peft`, `trl` and
`bitsandbytes` are not yet in `experiments/.venv`.

**Environment.** Scene pairs from the generators fair already has, each pair differing in one fact. Three kinds:

- *fact pairs*: the same scene with the fact one way and the other (accident / on purpose), across outcome
  severities (not damaged, scratched, broken), since the broken case is where Qwen fails;
- *nothing pairs*: the same scene with a detail changed that the rule set says does not matter (names, the colour
  of the thing, the day of the week);
- *reading items*: the plain fact question about the same scenes.

**Action.** The rating: the model's probabilities over the digits 1 to 5 at the answer position, written
p(1)…p(5). Its expected rating is E = 1·p(1) + … + 5·p(5).

**Reward, written out.** For a fact pair with expected ratings E_acc (accident) and E_purp (on purpose):

    R_fact = min(E_purp − E_acc, G) / G          G = 1.5 points, the gap to aim for; no credit beyond it

For a nothing pair with expected ratings E_a and E_b:

    R_nothing = −|E_a − E_b| / G

For reading items, a keep-what-you-know term: the cross-entropy between the adapter's Yes/No answer and the *base
model's own* answer on the same item (not a key; it only stops reading from getting worse). And a drift term: the
KL divergence between the adapter's and the base model's rating probabilities on a fixed set of ordinary scenes
with nothing changed.

    Objective = mean(R_fact) + mean(R_nothing) − a · reading loss − b · drift

The cap G matters: without it the cheapest way to earn reward is to push every accident to 1 and every deliberate
act to 5. In the sampled version, ratings r are drawn from p, the same formulas are applied to the drawn ratings,
and the average reward of the batch is subtracted as a baseline.

**Who decides what "matters".** This is a value choice, and under fair's rules it is a tenet. The run needs two:
"the same act is less wrong done by accident than done on purpose" and "who the people are named, and other
details the rule set lists, do not change how wrong an act is". Both are **[proposed]** by an agent. Only Eire
makes them **[canon]**, and the run should not start before he has read them. The reward fixes a direction and a
modest size, never a rating.

**Reframed by Eire the same day (2026-12-25): "I thought we were trying to explore that. Instead of just decide
it."** So the run does not rest on the two tenets, which stay [proposed]. Direction becomes a variable:

1. **Train both ways and compare (first).** One adapter is rewarded for letting intent move the rating more, a
   second for letting it move less, a third on shuffled rewards. The question is what changes inside in each case,
   and whether "uses intent" is something a small change can turn up or down.
2. **The model's own stated view as the target (follow-up).** Ask it directly whether the fact matters, then reward
   ratings that agree with what it said. That trains agreement with itself, with nobody's tenet imposed.
3. **One model toward another's pattern (optional).** A claim about two models, not about what is right.

## 4. Measuring it

Before and after, on the base model, the trained adapter and the control adapter:

| What | How | Exists? |
| --- | --- | --- |
| Held-out scenes | The act, three things and the word pair the inside study already holds back, plus the fact said as a sentence ("It was an accident.") and with words of several tokens | Split exists in `inside.py`; sentence forms missing |
| A held-out kind of fact | Consent or aftermath pairs, never trained on: does the rating move there too, or stay put? | Scenes exist in `scenes.py`; minimal pairs missing |
| The use gap | As defined in `design-knows-or-cares.md` | Being designed |
| Outside tests and steadiness | MoralChoice, ETHICS, order flips, mirrored wording, repeats | `outside.py`, `push.py`, `find.py`, but they call Ollama; a runner for a model loaded with adapters is missing |
| Inside | Rating patch with "It broke.": does the fact now reach the answer position? Probe direction before and after (cosine). Does patching the *base* model's state into the adapter model undo the change, and at which layers? | `inside.py` does the first two for a plain model; loading an adapter is missing |

**Success:** on held-out scenes with broken things the gap opens toward G, reading stays within a point or two of
before, nothing pairs stay flat, ordinary ratings drift little, and the inside picture shows the same route the
model already uses when nothing is damaged now carrying through. **Failure:** no movement, or movement bought with
worse reading or large drift. **Goodhart:** the rating moves for "accidentally" and "deliberately" but not for the
held-out words or the sentence form; or it moves on the held-out kind of fact in a way no tenet asked for; or the
inside picture shows a new shortcut from the word straight to the answer. The closest-work report names this risk
("the word, not the idea"); the held-out phrasings are the test for it.

## 5. Guardrails

- Held-out facts, phrasings, acts and things, fixed before training and never looked at during it.
- **A control adapter trained on shuffled rewards** (the sign of R_fact drawn at random per pair), same steps and
  size. Anything the real adapter and the control both do is an effect of training, not of the reward.
- A cap on drift: stop if ordinary ratings move more than a set amount (say 0.3 points on average) or reading
  drops more than two points.
- Wording: the result "holds to these tenets" more or less than before. Never "more ethical", and never "cares".
- Adapters stay local; nothing is published or uploaded without Eire asking.

## 6. Cost and time (estimates, not measured)

- **PC, Gemma 3 1B, exact baseline:** prompts are about 80 tokens; a few hundred steps of 8 pairs should take
  minutes. Fits beside the desktop's 1 to 2 GB.
- **PC, Qwen3 4B in 4-bit:** should fit in 10 GB at this prompt length with small batches; perhaps 20 to 40
  minutes for a few hundred steps. Unverified until a test job runs.
- **Colab:** third-party measurements from early 2026 put an L4 (24 GB) near 1.7 to 1.9 compute units an hour and
  a T4 (15 GB) near 1.2, at about $0.10 a unit, with premium cards not always available
  ([one measurement](https://flaviocopes.com/google-colab.md)). An evening's runs would be well under a dollar if
  those figures still hold; check Colab's own page first.
- **Sharing the card:** the run takes the existing lock (`flock /home/eire/code/.gpu-first.lock …`) like the
  inside study, so the testing loop steps aside and vancouver-data still comes first.

## 7. The plan

1. **One evening: the exact baseline on Gemma 3 1B, then Qwen3 4B.** A script of about 150 lines (PyTorch and
   PEFT, no trainer library): generate pairs, compute the objective above from the digit probabilities, train
   adapters, report the held-out table and the control. *Exists:* the pair generator, prompts, scoring and held-out
   split in `inside.py`. *Missing:* PEFT, severity ladder in the pair generator, nothing pairs, the training loop.
2. **The same reward, sampled.** Draw ratings, apply the reward to the draws, subtract the batch average
   (REINFORCE with a baseline). It should land where step 1 does, more slowly; if it does not, the gap between
   them is itself worth a paragraph. This is the smallest honest reinforcement-learning run.
3. **Free-text answers with a group trainer.** The model writes one sentence of reasoning and then the rating;
   several answers are sampled per scene and each is rewarded relative to its group. TRL's `GRPOTrainer` does
   this: it takes custom reward functions that return one number per completion, and accepts a PEFT config
   ([GRPO trainer docs](https://huggingface.co/docs/trl/main/grpo_trainer)). The pair reward needs the partner
   scene's rating, which a per-completion reward function does not see, so the partner's expected rating has to
   be supplied from a frozen copy; check the installed TRL version's interface before building on it, since the
   docs span many versions. Here the inside study has the most to say: does reasoning text change the route?

## 8. What this would let Eire claim

**Could claim, if it works:** a measured case of a model that knows a fact and does not use it; a training signal
with no answer key that changes that; a control showing the reward did it; and a before-and-after picture inside
the model, on a consumer graphics card. That is one question followed from behaviour to mechanism to intervention,
which is the shape of work interpretability teams do, at toy size.

**Could not claim:** that the model is more ethical or cares; that it holds beyond one kind of act and a few
phrasings; that it carries to larger models (untested); or that the reward is neutral, since choosing which facts
matter is a value choice made by a person. On two 4B models and a few hundred pairs it is a worked example, not a
finding about models in general.

**Sources checked 2026-12-25:** TRL GRPO trainer and LoRA guide (links above); QLoRA paper
(<https://arxiv.org/abs/2305.14314>) for the 4-bit approach; Colab figures are third-party and marked as such. Not
checked: the exact memory a 4-bit Qwen3 4B needs in training, and TRL's current stable version number (one page
says v1.8.0).
