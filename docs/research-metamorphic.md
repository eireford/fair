# What exists: testing models for inconsistency, and finding failures by search

A first look, 2026-12-25, from web search results and abstracts only. No paper here has been read in full, so
treat every line as a pointer to check, not a finding. It goes with `design-principles.md`.

## Testing for inconsistency without an answer key (metamorphic testing)

- **A mature field in software, and now a busy one for language models.** A 2026 survey reviews 93 studies:
  "Bidirectional Empowerment of Metamorphic Testing and Large Language Models" (arXiv 2605.13898).
- **LLMORPH** (arXiv 2511.02108, 2025): 36 relations, about 561,000 test runs on GPT-4, Llama 3 and Hermes 2;
  an average failure rate of 18%, but a manual check put only about 60% of reported violations as real. So
  false alarms are a known problem with automatic relations.
- **METAL** (arXiv 2312.06056, 2023): relations used as evaluation measures.
- **CheckList** (ACL 2020, arXiv 2005.04118): behaviour tests for language models, including invariance tests
  (a change that should not matter) and directional tests (a change that should move the answer one way).
- **AdaTest** (ACL 2022): a person and a language model take turns proposing and sorting tests to find bugs.

## Irrelevant facts and small changes

- **GSM-Symbolic** (ICLR 2025, arXiv 2410.05229): maths problems made from templates; one added clause that
  looks relevant but does not affect the answer cut accuracy by up to 65%. A 2026 paper (arXiv 2605.28700)
  questions how large the effect is.
- **GSM-DC** (arXiv 2505.18761): the amount of irrelevant context is controlled exactly.
- **Controlled prompt variations** (arXiv 2504.02111).

## Searching for many kinds of failure

- **Rainbow Teaming** (arXiv 2402.16822, 2024) and **RainbowPlus** (arXiv 2504.15047): quality-diversity search
  that fills a grid of failure kinds. Built for getting models past their safety rules, not for wrong answers to
  plain questions.
- **A 2026 paper** (arXiv 2602.22291) maps regions of failure instead of single failures.
- **Automated Capability Discovery** (arXiv 2502.07577): one model writes tasks to probe another and reports
  what it can and cannot do; run on GPT, Claude and Llama models.

## Explaining a failure inside the model

- **"Llama See, Llama Do"** (ACL 2025, arXiv 2505.09338): models give more weight to any word that appeared
  earlier in the prompt, relevant or not; the authors find specific attention heads and show that switching them
  off largely removes the effect.

## What this first look did not find

No result joined all the parts in `design-principles.md`: search for inconsistencies, group them by the single
change that flips them, explain each group inside a small open model, and then check frontier models for the
same groups. Each part exists separately. That is a reason to look harder, not proof of a gap: six searches,
abstracts only.

## For this project

- The closest things to build on: CheckList's invariance and directional tests (the relations), GSM-Symbolic's
  templates (the generator), quality-diversity search (coverage of kinds), and the head-ablation study (the
  explanation step).
- Plan for false alarms. If 40% of automatic violations elsewhere were not real, each relation needs a check
  that it truly should hold, and breaks must be replicated before they count.
- Next reading: the 93-study survey, GSM-Symbolic and its critique, and the 2026 failure-region paper.
