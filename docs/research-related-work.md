# Related work: finding where models are inconsistent, and why

Gathered 2026-12-25 for the design in `design-principles.md`. **How far this was checked:** entries marked ✔ were
checked against the paper's own arXiv page (title, authors, venue, abstract). The rest come from search-result
summaries only. No paper was read in full. Check a paper yourself before quoting a number from it.

## What we can reuse, by principle

| Our principle | Closest work | What to take from it |
| --- | --- | --- |
| Search for inconsistency, no answer key | Metamorphic testing [1][2][3]; CheckList [4] | A ready list of relations: [2] collected 191 and implemented 36. CheckList's two kinds: a change that should not matter, and a change that should move the answer one way |
| Coverage of failure types | Quality-diversity search [8][9][10]; Automated Capability Discovery [11] | A grid (archive) of failure kinds filled by search; [10] maps regions of failure and finds a different map for each model |
| A type is what flips it | Consistency properties [5][6]; irrelevant clauses [12][14]; order and wording [16][17] | Named flips to start from: negation, order, transitivity, an added irrelevant clause, option order, paraphrase |
| Generate data, don't hold it out | GSM-Symbolic [12]; DyVal [15] | Templates and graphs that make fresh items on demand |
| Understand, don't only predict (the maths) | The GSM-Symbolic re-evaluation [13]; "Flaw or Artifact?" [18] | Use mixed-effects models and bootstrap intervals; check that a "flip" is not made by how answers are scored |
| Understand (the cause) | "Know but don't tell" [19]; hidden knowledge [20]; the prior [21]; entrainment heads [22] | Probes show a model holding information it does not use; [22] finds the attention heads behind distraction and removes the effect by switching them off |
| Small open models first, then frontier | Transfer of attacks [23] | Transfer from small open models to closed ones is real but uneven (reported from 86% down to 2% depending on the target). Known for attack strings; not found for reasoning failures |
| Replicate before believing | [2], [13], [18] | In [2] a manual check found a large share of automatic violations were not real; [13] found only 8 of 20 models changed significantly |

## What was not found

No paper found joins the whole chain: search for inconsistencies, group them by the single change that flips
them, explain each group inside a small open model, then check frontier models for the same groups. The nearest:
[10] maps failure regions but for safety behaviour and without explanation; [11] discovers failure modes
automatically but groups by task; [22] explains one failure inside the model but did not search for it. About
fifteen searches; absence here is a reason to keep looking, not proof.

## Code and data we could build on (licences as their pages state)

- CheckList: github.com/marcotcr/checklist, MIT. ✔
- LLMORPH: github.com/steven-b-cho/llmorph, Apache 2.0. ✔
- Automated Capability Discovery: github.com/conglu1997/ACD (licence not checked).
- DyVal: in github.com/microsoft/promptbench (licence not checked).
- GSM-Symbolic data: CC BY-NC-ND 4.0 on Hugging Face. No derivatives and non-commercial, so **do not copy or
  adapt its items into our dataset**; the template idea can be used, the text cannot.

## References

Testing without an answer key
1. ✔ Zheng, Zhou, Xu et al. "Bidirectional Empowerment of Metamorphic Testing and Large Language Models: A Systematic Survey." 2026. arXiv:2605.13898. (93 studies.)
2. ✔ Cho, Ruberto, Terragni. "Metamorphic Testing of Large Language Models for Natural Language Processing." ICSME 2025. arXiv:2511.02108. (LLMORPH; about 560,000 tests on three models.)
3. Hyun, Guo, Babar. "METAL: Metamorphic Testing Framework for Analyzing Large-Language Model Qualities." 2023. arXiv:2312.06056.
4. ✔ Ribeiro, Wu, Guestrin, Singh. "Beyond Accuracy: Behavioral Testing of NLP Models with CheckList." ACL 2020. arXiv:2005.04118.
5. ✔ Liu, Guo, Liang et al. "Aligning with Logic: Measuring, Evaluating and Improving Logical Preference Consistency in Large Language Models." 2024. arXiv:2410.02205.
6. ✔ Cheng, Li, Liu et al. "Empowering LLMs with Logical Reasoning: A Comprehensive Survey." IJCAI 2025 survey track. arXiv:2502.15652.
7. Ribeiro, Lundberg. "Adaptive Testing and Debugging of NLP Models." ACL 2022. (AdaTest.)

Searching for many kinds of failure
8. ✔ Samvelyan, Raparthy, Lupu et al. "Rainbow Teaming: Open-Ended Generation of Diverse Adversarial Prompts." 2024. arXiv:2402.16822.
9. Dang et al. "RainbowPlus: Enhancing Adversarial Prompt Generation via Evolutionary Quality-Diversity Search." 2025. arXiv:2504.15047.
10. ✔ Munshi, Bhatt, Narajala et al. "Manifold of Failure: Behavioral Attraction Basins in Language Models." 2026. arXiv:2602.22291.
11. ✔ Lu, Hu, Clune. "Automated Capability Discovery via Foundation Model Self-Exploration." 2025. arXiv:2502.07577.

Generated tests and small changes
12. ✔ Mirzadeh, Alizadeh, Shahrokhi et al. "GSM-Symbolic: Understanding the Limitations of Mathematical Reasoning in Large Language Models." 2024. arXiv:2410.05229.
13. ✔ Długosz, Oliveira, Díaz-Rodríguez. "The Importance of Being Statistically Earnest: A Critical Re-evaluation of GSM-Symbolic." EMNLP 2026. arXiv:2605.28700.
14. "How Is LLM Reasoning Distracted by Irrelevant Context?" 2025. arXiv:2505.18761. (GSM-DC.)
15. Zhu, Chen, Wang et al. "DyVal: Dynamic Evaluation of Large Language Models for Reasoning Tasks." ICLR 2024. arXiv:2309.17167.
16. Zhuo et al. "ProSA: Assessing and Understanding the Prompt Sensitivity of LLMs." 2024. arXiv:2410.12405.
17. Guan et al. "The Order Effect: Investigating Prompt Sensitivity in Closed-Source LLMs." 2025. arXiv:2502.04134.
18. "Flaw or Artifact? Rethinking Prompt Sensitivity in Evaluating LLMs." 2025. arXiv:2509.01790.

Holding a fact without using it, and why
19. ✔ Lu, Gao, Yu et al. "Insights into LLM Long-Context Failures: When Transformers Know but Don't Tell." 2024. arXiv:2406.14673.
20. ✔ Gekhman, Ben David, Orgad et al. "Inside-Out: Hidden Factual Knowledge in LLMs." COLM 2025. arXiv:2503.15299.
21. ✔ Zhang, Veselovsky, McCoy et al. "Identifying and Mitigating the Influence of the Prior Distribution in Large Language Models." 2025. arXiv:2504.12585.
22. ✔ Niu, Yuan, Wang et al. "Llama See, Llama Do: A Mechanistic Perspective on Contextual Entrainment and Distraction in LLMs." ACL 2025 (Outstanding Paper). arXiv:2505.09338.

Small models to large
23. Zou et al. "Universal and Transferable Adversarial Attacks on Aligned Language Models." 2023. arXiv:2307.15043. (About attack strings; cited only for the question of transfer.)

Grouping errors
24. "Active Slice Discovery in Large Language Models." 2025. arXiv:2511.20713.
25. "Can LLMs Learn from Previous Mistakes? Investigating LLMs' Errors to Boost for Reasoning." 2024. arXiv:2403.20046.

Already cited by this project: "Knowing but Not Showing" (arXiv:2605.25284) and the works in
`research-closest-work.md`.
