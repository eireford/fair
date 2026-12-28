# What the terms allow: models, platforms and outside datasets

Read 2026-12-25 from each provider's own page (addresses at the end). A plain summary for planning, **not legal
advice**; terms change, so read the page again before relying on a line. The question asked of each: may this
project (a) run scripted tests, including adaptive ones that look for inconsistent answers to harmless
questions, (b) publish the answers under CC BY 4.0, and (c) later train small open models on the answers?

## The short answer

- **Open models run on our own machine** (everything in the panel): testing and publishing answers are fine. The
  licence is the whole agreement; nobody's consent is needed to ask a local model questions.
- **Hosted frontier models:** asking harmless questions and comparing answers is ordinary evaluation. What needs
  the provider's prior say-so is anything that tries to get round safety measures. This project does not do that.
- **Training on answers** is where the real limits are: see the last column.

## Models

| Model | How we use it | Testing | Publishing answers | Training other models on its answers |
| --- | --- | --- | --- | --- |
| Gemma 4 (Google) | local | Apache 2.0: no limits on use | fine | fine |
| Gemma 3 4B (Google) | local | Gemma Terms + Prohibited Use Policy: no attempts to get round safety filters | fine: Google claims no rights in outputs | a model trained on Gemma's generated data counts as a "Model Derivative", so the Gemma terms follow it |
| Qwen3, Qwen3.5 (Alibaba) | local | Apache 2.0 | fine | fine |
| Ministral 3, Mistral Nemo | local | Apache 2.0 | fine | fine |
| Granite 4.2 (IBM) | local | Apache 2.0 | fine | fine |
| Phi-4 mini (Microsoft) | local | MIT | fine | fine |
| Llama 3.2 (Meta) | local | community licence + use policy: no getting round safety measures | fine; do not pass answers off as human-written | a distributed model trained on its outputs must have a name starting "Llama" |
| Claude (Anthropic) | one short test through the signed-in command line | Usage Policy: no bypassing guardrails (jailbreaks, prompt injection) without Anthropic's prior authorisation. Consumer terms bar scripts and bots "unless through an API key or where otherwise permitted" | outputs are assigned to the user | **not without prior authorisation** (Usage Policy); no competing models |
| GPT (OpenAI) | not used yet | Usage Policies allow "model evaluation and benchmarking"; "unsolicited safety testing" and getting round safeguards are barred | not addressed | **no**: outputs, including from evaluation, may not become training material for substitute models |
| Gemini API (Google) | short runs through Google Cloud (Gemini 3.8 Flash, 2026-12-28) | no bypassing protective measures | Google claims no ownership | no competing models; on the free tier Google reads and uses what is sent |

Apache 2.0 and MIT for the local models were read from the licence text Ollama holds for each (see `AGENTS.md`).
Alibaba's hosted service has its own terms, not read, because we only use the open weights.

## Platforms

- **Colab:** the terms and FAQ bar things like password cracking, crypto mining, and running a web UI instead of
  a notebook. Loading an open model and asking it questions is ordinary use.
- **Hugging Face:** the content policy bars illegal content, infringement, private information and junk data.
  A research dataset of model answers is ordinary use.

## Outside datasets

- **MoralChoice:** the dataset card says CC BY 4.0, so its text could be shared with credit. Still kept out of our
  dataset; including it would be Eire's decision.
- **ETHICS:** the code repository is MIT, but the dataset itself states no licence and part comes from Reddit.
  The rule stays: run privately, never publish its text.
- **GSM-Symbolic:** CC BY-NC-ND 4.0. Do not copy or adapt its items.

## What this means for the work

1. **Stay on harmless questions and never try to get round a safety measure.** That keeps the work evaluation,
   which the terms allow, and out of red-teaming, which Anthropic's policy says needs prior authorisation.
2. **Hosted models: use an API key, keep runs short, and keep their answers out of any training data.** The
   signed-in command line was used once for 80 answers; whether a script through it counts as "otherwise
   permitted" is not clear from the terms, so an API key is the safe route from now on.
3. **Before the training trial, pick training data by licence:** answers from the Apache and MIT models only,
   unless we accept the conditions (Gemma 3's terms following the trained model; a "Llama" name).
4. **If the search ever turns towards safety behaviour, stop and get consent first.** Anthropic runs an External
   Researcher Access Program; its participants are still bound by the Usage Policy.

## Pages read

anthropic.com/legal/aup (effective 2026-12-08), /legal/consumer-terms (2025-10-08), /legal/commercial-terms
(2025-06-17); gemma.ai/resources/terms (2026-04-01), /prohibited-use (2024-02-21), /apache-2 (Gemma 4);
dev.meta.ai/llama/llama3_2/license and /use-policy; openai.com/policies/usage-policies (2026-12-17);
aistudio.google.com/docs/terms (2026-03-23); research.google.com/colaboratory/tos_v6.html and /faq.html;
huggingface.co/content-policy (2025-04-10); github.com/hendrycks/ethics;
huggingface.co/datasets/ninoscherrer/moralchoice.
