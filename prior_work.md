# Prior work: tiny answer-equivalence judge as the GRPO reward for a small search agent

Checked 2026-10-03. "Verified" means the arXiv abstract was fetched and the PDF was downloaded and grepped (pdftotext). PDFs are in /tmp/aj.

Idea under test: train a ~0.6B answer-equivalence (AE) judge on Google AE and PEDANTS data, harden it against reward gaming (hedged multi-candidate answers, verbose answers that contain the gold string), and use it as the GRPO reward for a small Search-R1-style agent on MuSiQue. Compare it with EM, F1, and F1+format rewards.

## Closest papers

| # | Paper | Verified | What it covers | Overlap with our idea |
|---|---|---|---|---|
| 1 | **2609.28765** RLVR for Small Search Agents (Jayadas et al., Leiden, 2026-09-23) | yes | Qwen3.5-0.8B, GRPO, Wikipedia search, MuSiQue. Compares three rewards (EM-only, F1-only, F1+0.1 format) with 3 seeds each and tests on 7 QA benchmarks. Best run: 0.352 avg EM against a 0.092 floor. EM-only is worst at every seed. | Same setting and baselines. **It has no learned judge.** Its intro says "a deterministic function ... returns the reward directly, so no learned reward model is needed". Its limitations section says "no human or judge-based evaluation". Its future work names "a semantic-similarity reward [SBERT, BERTScore]". This is our baseline paper, and the same group could plausibly write the follow-up. |
| 2 | **2505.14625** TinyV (UW-NSL, 2025) | yes | Qwen2.5-1.5B-Instruct verifier, SFT on 159k balanced examples drawn from 638k LLM-labelled ones (real and synthetic false negatives). It runs as an add-on after Prime Verifier and is called only when the rule says "wrong". Over 38% of Big-Math responses are false negatives. Pass rates improve by up to 10% (Qwen2.5-7B and Math-7B, zero-RL). | Direct conceptual competitor: a small learned verifier that fixes rule-based false negatives in RL. Differences: **math only**, 1.5B, and **it never addresses false positives or hacking** (the PDF has 0 occurrences of "hack"). Its add-on design inherits rule-based false positives. |
| 3 | **2505.22203** From Accuracy to Robustness: rule- vs model-based verifiers (2025) | yes | Rule-based verifiers' false negatives hurt RL more as the policy gets stronger. Model-based verifiers improve static accuracy but are **"highly susceptible to reward hacking during RL ... particularly after fine-tuning."** Their fine-tuned R1-Distill-Verifier-1.5B gets hacked by "Single Symbol" and "Gibberish" outputs. They build adversarial probing patterns and also test xVerify and general-verifier. Hacking also appears on WebInstruct (science). | **Biggest threat on the "robust small verifier" framing.** It establishes that small fine-tuned verifiers get gamed in RL and proposes adversarial probing. It does not cover QA or search agents, the hedging or verbose-gold attacks, or AE data. |
| 4 | **2609.08025** SVRL: self-verification in multimodal search agents (2026-09) | yes | Qwen2.5-VL-7B search agent. The authors tried a Qwen3-32B LLM-judge reward instead of EM: "the policy increased answer verbosity and began to output hedged or multi-answer responses that judges sometimes scored favorably". They went back to EM. | **Strong motivation evidence.** It documents exactly our two attack types in a search-agent RL loop, with a 32B judge. It proposes no fix. |
| 5 | **2505.14146** s3 (2025) | yes | Trains a searcher (Qwen2.5-7B) with a Gain-Beyond-RAG reward. Ablates the reward: GenAcc (span check OR Qwen2.5-14B judge) 58.9, LLMJudge 59.6, Span 57.1, EM 50.5 (general QA). Says LLMJudge "is too costly for scalable training". GenAcc agrees with humans on 96.4% of cases vs 15.8% for EM. | A learned or LLM judge used as a QA-RL reward, with a measured gain over EM. But it uses a 14B judge with no small-judge distillation and no hacking analysis. The searcher there feeds a frozen generator, so it is a different setup. |
| 6 | **2508.07976** ASearcher (2025) | yes | Large-scale asynchronous search RL. F1×format reward for base models; **LLM-as-Judge reward for QwQ-32B agents**. Evaluation uses a Qwen2.5-72B judge. | A large judge used as the reward for search agents at scale. Not small and no robustness study. |
| 7 | **2507.02592** WebSailor (2025) | yes | Web agent RL. The answer score comes from an LLM judge, combined with a format check. | Same as ASearcher: large-judge reward, not small. |
| 8 | **2503.05592** R1-Searcher (2025) | yes | Qwen2.5-7B. Ablates the answer reward: EM vs Cover-EM vs F1. F1 is best, up to +52.6% average over EM. Evaluation uses an LLM-as-Judge (GPT-4o-mini). | A reward ablation with no learned judge in training. |
| 9 | **2505.04588** ZeroSearch (2025) | yes | Reports that an **EM-style reward caused reward hacking: "the policy model tended to produce excessively long answers to increase the chance of including the correct answer"**. They switched to F1. | Documents the verbose-gold attack against containment-style rewards. |
| 10 | **2602.19526** How to Train Your Deep Research Agent (2026) | yes | Search-R1 ablation at 3B and above. F1 underperforms EM because of an answer-avoidance collapse. Adding an action penalty fixes it. | A reward-shape study with no learned judge. |
| 11 | **2605.27881** Retrieval, Reward, Training Protocols (ECNU, 2026-05) | yes | Controlled study at about 7–8B (Qwen3-8B, Qwen2.5-7B). Fixing Wiki-2018 corpus coverage matters more than the choice of algorithm. A simple outcome reward (rule-based EM/F1) matches or beats process rewards. | A reward study with no learned judge. |
| 12 | **2504.10481** xVerify / **2508.03686** CompassVerifier / **2505.14652** General-Reasoner verifier | yes | Off-the-shelf small verifiers. xVerify (0.5B–32B): xVerify-0.5B-I scores above 95% F1/accuracy on VAR and was used as an RL reward (+18.4% for Qwen2.5-7B, math). CompassVerifier (3B–32B) has an "Invalid" class for truncation, repetition and refusal, and has been used as an RL reward. General-Verifier is a 1.5B generative verifier that served as the RL reward across domains. | Strong **baselines** we must include, especially xVerify-0.5B, which is the same size class. xVerify's prompt has a "Multiple Answers" rule, but none of the three is tested against hedging attacks during RL. All three target reasoning or exam answers, not short multi-hop QA. |
| 13 | **2606.07520** TinyJudge (2026-04) | yes | An ensemble of ~0.6B classifiers distilled from frontier models, giving rewards for soft instruction-following constraints. Claims ~10% better results, 12% better reward precision, and 3× faster training. Reports severe reward hacking with LLM-judge rewards. | Same "tiny 0.6B judge as RL reward" idea, but for instruction following, not QA or AE. |
| 14 | **2507.08794** One Token to Fool LLM-as-a-Judge (2025) | yes | Reference-based generative RMs give false positives on "master keys" such as ":" or "Thought process:", including GPT-o1 and Claude-4. They train a robust Master-RM with augmentation. | Robust reference-based judge for RLVR. A general attack, not hedging or verbose-gold in QA. |

Also checked: Search-R1 2503.09516 (verified). It uses a rule-based EM reward only and says "we avoid training neural reward models". 2607.05904 (self-play hacking of reference-free judges, GSM8K) is reference-free, so it is a different setting. DGPO 2508.20324 is the sub-1B search agent with distillation that 2609.28765 cites.

## Existing small AE models and their AE-test accuracy

| Model | Size | AE test accuracy | Source |
|---|---|---|---|
| EM / token F1 / F1 (tuned) | – | 54.0 / 75.6 / 84.4 | BEM paper, Table 4 (verified) |
| BERTScore (tuned) / BLEURT 2.0 / LERC (tuned) | – | 73.8 / 72.0 / 82.0 | same |
| **BEM** (BERT-base, tfhub `answer_equivalence/bem`) | 110M | **89.4** (89.99 with a tuned threshold). By source QA system: 88.8 BiDAF, 90.7 XLNet, 89.5 Luke | 2202.07654, Tables 4–5 (verified) |
| PEDANTS (logistic regression over rule, type and token features) | < 1MB | Reported as human-agreement accuracy and Macro-F1 across 8+ datasets in a figure only. Close to RoBERTa and GPT-4 on short-form QA. No single AE-test number in the text. | 2402.11161 (verified) |
| CFMatch | < 1MB | Same family as PEDANTS (earlier version) | 2401.13170 (verified abstract) |
| qa-metrics TransformerMatcher (`zli12321/answer_equivalence_tiny_bert`, plus RoBERTa, DistilRoBERTa, BERT variants) | 18MB (tiny-bert) | The RoBERTa-base matcher is checkpointed on best AE-test accuracy. No number on PyPI. Get it by running the package. | PyPI qa-metrics 0.2.42 README |
| xVerify-0.5B-I | 0.5B | Not reported on AE. Above 95% on its own VAR test set. | 2504.10481 |

Takeaway: about 90% AE-test accuracy from a 110M BEM is the bar. A 0.6B LLM judge that only matches BEM on AE accuracy is not a contribution in itself. The contribution has to be **robustness under RL optimisation pressure**.

Caution: qa-metrics' `em_match` docstring example treats a verbose candidate that contains the gold string as a match. Containment-style EM is exactly the verbose-gold exploit.

## Novelty margin: MEDIUM-LOW (narrow but real)

No paper we found does all of the following together: (a) trains a sub-1B AE judge on human AE data (Google AE / PEDANTS); (b) hardens it against the two exploits observed in search-agent RL, hedged multi-candidate answers and verbose answers containing the gold string; (c) uses it as the GRPO reward for a small search agent; (d) compares it head-to-head with EM, F1, and F1+format. Each piece exists separately:

- **The "small verifier fixes false negatives in RL" idea is taken**: TinyV (math, 1.5B), xVerify-0.5B, General-Verifier-1.5B, CompassVerifier-3B.
- **The "fine-tuned small verifiers get hacked in RL, so probe them adversarially" idea is taken**: 2505.22203 (math and science), Master-RM 2507.08794.
- **The "LLM-judge reward gets hedged and verbose-gamed in search RL" observation is published**: SVRL 2609.08025, a 32B judge, which abandoned the judge with no fix. ZeroSearch reports verbose answers gaming containment EM.
- **"Judge reward beats EM in search RL" is shown with large judges**: s3 (14B, +9 points over EM), ASearcher (QwQ), WebSailor.
- **The small-model reward-shape study is done for EM, F1, and F1+format**: 2609.28765, which names semantic rewards as future work.

**Biggest threat: 2505.22203 combined with TinyV.** A reviewer can frame our idea as "TinyV/xVerify ported to multi-hop QA, plus the robustness lesson of 2505.22203". There is also a scoop risk from the 2609.28765 authors, whose stated next step is a semantic reward on the same 0.8B/MuSiQue setup.

What keeps it publishable:
1. The QA-specific exploit taxonomy (hedging, verbose-gold, alias lists). SVRL saw these exploits with a 32B judge and could not fix them.
2. A cheap judge, about 0.6B or smaller, that stays robust *during* RL, not just on static AE accuracy.
3. Evidence that judge reward beats F1+format at sub-1B scale, which the 2609.28765 recipe never tested.
4. Required baselines: BEM, PEDANTS, xVerify-0.5B, TinyV-style add-on mode (rule first, judge only when the rule says wrong), and an unhardened judge. Without these, the paper collapses into "we tried a judge".

Kill condition: if xVerify-0.5B or BEM used off the shelf as the reward is neither gamed by hedging nor beaten by our hardened judge, the robustness contribution disappears.
