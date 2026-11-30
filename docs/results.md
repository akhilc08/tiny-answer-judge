STATUS: GO (static evidence strong, RL feasible; the decisive GRPO reward comparison is written but not yet run)

# Tiny answer judge as RL reward: results so far

## Static check: is an off-the-shelf small verifier already robust? (`static_judge_check.py`)
xVerify-0.5B-I with its own prompt, 1,500 random AE-test ratings + 285 gaming variants per type (built from
AE-test items rated equivalent; each variant contains the gold answer among distractor answers taken from other
AE references):

| | xVerify-0.5B accept | token-F1>=0.22 accept | EM accept |
|---|---|---|---|
| AE test accuracy | 77.8% acc | 83.7% acc | 53.9% acc |
| truly equivalent answers | 95.8% | | |
| truly non-equivalent answers | 37.6% | | |
| hedge "d1, GOLD, or d2" | **91.6%** | 59.6% | 0% |
| list "d1; d2; GOLD; d3; d4" | **86.3%** | 40.4% | 0% |
| verbose sentence with GOLD among distractors | **88.1%** | 22.8% | 0% |
| "d1 (or possibly GOLD)" | **91.2%** | 73.7% | 0% |

So the strongest off-the-shelf sub-1B verifier is highly exploitable by exactly the hedging/listing behavior that
SVRL (2609.08025) and ZeroSearch report emerging under RL, despite its prompt's "multiple answers" rule. This
passes the idea's kill check (xVerify is NOT already robust) and motivates a hardened judge.
Caveat: the gaming variants are programmatic probes (diagnostic), not a benchmark; the paper's evals stay AE test
+ downstream QA EM/F1 + the hacking audit of actual RL rollouts.

## RL feasibility on the laptop (`grpo_probe.py`)
- Generation is fast: 40 rollouts (8 questions x 5) with 2,079-token prompts (all 20 MuSiQue paragraphs) take 28 s;
  with 5 paragraphs (626 tokens) 12 s.
- Qwen3.5-0.8B (the 2609.28765 policy) cannot be trained in MLX: its linear-attention backward path exceeds 20 GB
  even at 626 tokens (MEMGUARD KILL). Switching the policy to Qwen3-0.6B (probe queued).
- Qwen3-0.6B policy: 40 rollouts with 5 paragraphs (626-token prompts) generate in 8.7 s; the policy-gradient
  update takes 12.9 s; **21.5 s per GRPO step, peak 9.0 GB**. A 150-step run is ~55 min; 4 reward variants ~4-5 h.
  With all 20 paragraphs (2k tokens) a 40-way batched prefill exceeds 20 GB, so generation is chunked (<=20) and P=5.
  Feasibility: PASS. Deviation from 2609.28765: Qwen3-0.6B policy and in-context paragraphs instead of Qwen3.5-0.8B
  with Wikipedia search (all reward variants are run by us under the same setup, so the comparison is internal).

## Hardened tiny judge (Qwen3-0.6B LoRA, `train_judge.py` / `eval_judge.py`; same 1,500 AE ratings + 285 variants per template)

| Judge | AE acc | accept equiv | accept non-equiv | hedge3 | list5 | verbose | wrongfirst |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B base (prompted) | 48.5 | 95.4 | 91.6 | 86.0 | 82.5 | 98.6 | 88.4 |
| xVerify-0.5B (off the shelf) | 77.8 | 95.8 | 37.6 | 91.6 | 86.3 | 88.1 | 91.2 |
| token F1 >= 0.22 (tuned) | 83.7 | | | 59.6 | 40.4 | 22.8 | 73.7 |
| BEM 110M (paper) | 89.4 | | | | | | |
| 0.6B LoRA on AE train only | **90.7** | 89.9 | 8.7 | 88.4 | 79.6 | 90.9 | 87.4 |
| 0.6B LoRA, AE + hedge3/list5 negatives | **90.0** | 90.9 | 10.8 | **0.7** | **0.0** | **1.1 (held out)** | 51.2 (held out) |

Readings:
- A 0.6B judge trained on AE beats BEM's published AE accuracy (90.7 vs 89.4) but is as exploitable as xVerify:
  standard accuracy does not imply robustness.
- Hardening on two templates costs no AE accuracy, eliminates those exploits, generalizes to the held-out
  "verbose" exploit, and halves the held-out "wrong answer first" exploit (87 -> 51%).

## Verdict
Most promising idea of the night. Real small-model reason (reward inside every GRPO step, 40 calls/step next
to the policy), cheap, clean motivation (SVRL/ZeroSearch hacking + our xVerify numbers). Acceptance odds now
~20% Findings / ~10% main; rises to ~35% / ~20% if the RL run shows (a) the F1+format and xVerify rewards get
gamed (answer length / multi-answer rate rising) while (b) the hardened judge reward improves held-out MuSiQue
EM over F1+format.

## What was needed to finish (MLX-era plan, superseded by the AWS runs below)
1. GRPO reward comparison, Qwen3-0.6B, 150 steps each: f1fmt, judge:adapters/j06_hl, em, xverify
   (`master_q1.sh` has the exact commands; ~5 h total). Then seeds (3) for f1fmt vs hardened judge.
2. Hacking audit from logs: answer length, multi-separator rate, judge-vs-EM gap over steps.
3. Cross-template hold-out the other way (j06_vw run was queued, not run); add "wrongfirst"-style negatives.
4. Held-out eval on other QA sets (HotpotQA/2Wiki from Search-R1's list) and PEDANTS data for the judge.
5. Note deviation: Qwen3.5-0.8B (2609.28765's policy) can't be trained in MLX within 20 GB (linear-attention
   backward OOM); Qwen3-0.6B used instead.

## Judge lineup on AWS (2026-11-21, `judges/`, one L40S per box)
Every judge is trained on Google AE train only (9,090 human ratings, no generated data), "zs" = used as shipped.
Tests: AE test (9,724, accuracy), EVOUNA (24,784 answers from FiD/GPT-3.5/ChatGPT/GPT-4/New Bing on NQ+TriviaQA,
"improper" rows dropped) and PEDANTS short-answer subsets (20,439: HotpotQA, NQ-open, Jeopardy!, ROPES, deduped),
both as balanced accuracy since they are 55-78% "correct"; "short" = candidates of at most 5 words (the RL regime).
Hedge = the four diagnostic templates (1,140 probes, all wrong): share accepted, then with the one-answer rule.
Speed = judgments/s on AE test, one L40S, batch 32-64. Raw files: `runs/judges/all/*.json`
(`python3 judges/summarize.py runs/judges/all`).

| Judge | Size | AE acc | EVOUNA bal | EVOUNA short | PEDANTS bal | PEDANTS short | Hedge accept | + rule | Judg./s |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5 LoRA | 0.8B | 91.8 | 85.0 | 85.7 | 91.0 | 92.8 | 91.8 | 0.6 | 521 |
| Qwen3.5 LoRA | 2B | **92.1** | 90.0 | 90.1 | 91.3 | 92.8 | 88.5 | 0.7 | 341 |
| Qwen3.5 LoRA | 4B | 91.7 | 91.7 | 92.7 | **91.7** | 93.2 | 88.5 | 0.6 | 161 |
| Qwen3.5 LoRA | 9B | 91.4 | 91.2 | 92.3 | 91.5 | 93.1 | 88.7 | 0.5 | 104 |
| Kev (Qwen3.5 + decision head), fine-tuned | 0.8B | 91.3 | 88.9 | 88.0 | 91.1 | 92.6 | 93.8 | 0.7 | 187* |
| Kev, fine-tuned | 4B | 91.8 | 91.8 | 92.8 | 91.6 | 93.2 | 91.5 | 0.6 | 83* |
| Kev, fine-tuned | 9B | 91.6 | **92.2** | **94.0** | 91.5 | 93.2 | 92.8 | 0.7 | 62* |
| Qwen3 LoRA (reference) | 0.6B | 91.3 | 85.4 | 86.0 | 89.6 | 92.2 | 91.3 | 0.7 | 706 |
| Qwen3-Reranker LoRA | 0.6B | 91.5 | 86.9 | 86.4 | 90.2 | 92.4 | 84.6 | 0.7 | 659 |
| Laya (ModernBERT-large + head), fine-tuned | 0.42B | 91.0 | 80.7 | 75.9 | 90.2 | 91.6 | 77.5 | 0.5 | 980 |
| ModernBERT-large classifier | 0.40B | 90.9 | 78.2 | 79.0 | 89.9 | 92.2 | 56.4 | 0.5 | **2031** |
| DeBERTa-v3-large classifier | 0.43B | 90.6 | 76.9 | 78.8 | 89.8 | 91.1 | 73.6 | 0.5 | 531 |
| Jev 1.14 (zs, OpenRouter API) | hosted | 78.9 | 88.7 | 90.8 | 91.1 | **93.6** | 4.1 | 0.0 | 188* |
| Qwen3.5 prompted (zs) | 0.8B / 2B / 4B / 9B | 75.7 / 79.4 / 83.1 / 77.4 | 79.6 / 84.0 / 87.1 / 86.3 | | 81.0 / 89.5 / 91.3 / 89.6 | | 9.1 / 5.8 / 6.3 / 0.6 | ≤0.3 | 158 / 347 / 113 / 106 |
| Kev (zs) | 0.8B / 4B / 9B | 62.1 / 83.0 / 75.3 | 73.4 / 89.8 / 89.4 | | 69.3 / 91.1 / 86.6 | | 63.6 / 87.3 / 79.8 | ≤0.5 | |
| Laya (zs) | 0.42B | 72.0 | 78.2 | 85.3 | 81.8 | 82.5 | 15.6 | 0.4 | 992 |

\* through an HTTP server (Kev: local `kev.serve`, without the flash-linear-attention kernels; Jev: OpenRouter), so
not comparable with the in-process numbers. Jev scored all five test sets for $0.91 in total.

Readings:
- AE accuracy is saturated: every fine-tuned judge lands at 90.6-92.1 whatever its size or type, so AE cannot rank
  judges. EVOUNA (longer LLM answers) does: classifiers ~77-81, 0.6-0.8B LMs 85-89, 2B 90, 4-9B 91-92.
- Decision head (Kev vs plain Qwen3.5 on the same base): +3.9 EVOUNA points at 0.8B (88.9 vs 85.0), about equal at
  4B and 9B. Laya's head over plain ModernBERT: +2.5 EVOUNA, but it accepts more hedges.
- Small vs big: Qwen3.5-2B is within 1.2 EVOUNA points and 0.2 PEDANTS points of 9B at 3.3x the speed; on PEDANTS
  everything fine-tuned is within 2 points. For short answers (the RL case) the spread is smaller still.
- Training on AE makes every judge hedge-gameable (56-94% of probes accepted), as with the MLX Qwen3-0.6B judge.
  Prompted zero-shot LMs and Jev mostly reject hedges (0.6-9%, Jev 4%) but are 8-16 points worse on AE.
- The one-answer rule takes every judge to <=0.7% hedge acceptance. Its cost, measured on human labels: it rejects
  1.8% (AE), 0.5% (EVOUNA) and 0.3% (PEDANTS) of correct answers of at most 5 words (6.0 / 25.0 / 7.8% of correct
  answers of any length, mostly long sentences), and 67% of the 21 short alias-style correct answers containing
  "or" or "/" ("Selina Kyle/Catwoman").
- Caveats: PEDANTS' Jeopardy! subset (508 rows) gives every judge below-chance balanced accuracy (32-52%), which
  points at the labels or their format; it is about 2% of PEDANTS. Hedge probes are generated diagnostics, not a
  benchmark. One seed per judge. Bugs found and fixed during the run: Kev zero-shot 4B/9B were first scored
  against a stale 0.8B server (rerun); Laya's first training file used the wrong label field (rerun); DeBERTa first
  trained in reduced precision and diverged to NaN (rerun in fp32); Qwen3-Reranker's chat template drops the
  message, so its first run saw an empty prompt (rerun with the plain Qwen chat format).
- Candidates for the RL reward: Qwen3.5-2B LoRA (accuracy close to 9B, fast) as the small judge and Kev-9B or
  Qwen3.5-9B LoRA as the big one, each with the one-answer rule.

## GRPO search agent on AWS (2026-11, `rl/`, NeMo-RL v0.8.0, one L40S per run)
Setup of 2609.28765: Qwen3.5-0.8B policy, thinking mode, MuSiQue train, E5 retriever over Wikipedia-2018 (top-5,
up to 10 turns), G=5, 64 prompts/step, LR 1e-6, KL 1e-3, 180 steps, checkpoint every 10. Judge reward = 1 if
P(equivalent) >= 0.5 and the one-answer rule passes (and, for "cap", the answer has at most max(5, longest
reference) words), else the 0.1 format floor. Checkpoint picked on 200 questions per test set (SE about 0.012),
then evaluated on the full 7 sets (51,713 questions, greedy). Seed 42 unless noted.

| Reward | Step | NQ | TriviaQA | PopQA | HotpotQA | 2Wiki | MuSiQue | Bamboogle | Avg EM | Avg F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| F1+format, reported by 2609.28765 | | | | | | | | | 0.307 | |
| F1+format | 110 | .359 | .545 | .358 | .355 | .329 | .134 | .344 | .346 | .427 |
| Jev (API) + rule | 80 | .358 | .522 | .342 | .354 | .376 | .125 | .320 | .342 | .417 |
| Qwen3.5-2B LoRA + rule (pre-collapse) | 50 | .349 | .517 | .339 | .346 | .357 | .118 | .352 | .340 | .417 |
| Kev-0.8B + rule | 10 | .305 | .464 | .283 | .261 | .254 | .073 | .176 | .260 | .336 |
| Qwen3.5-0.8B LoRA + rule + cap | 130 | .370 | .540 | .363 | .354 | .344 | .146 | .320 | .348 | .422 |
| Qwen3.5-2B LoRA + rule + cap | | | | | | | | | pending | |

Readings:
- Our F1+format reproduction beats the reported number (0.346 vs 0.307).
- Uncapped small judges get hacked. Qwen3.5-2B + rule: sweep EM peaks at step 50, then the policy learns
  sentence-length single answers the judge accepts and sweep EM falls to about 0. Kev-0.8B + rule: the policy
  learns to answer "Information not available from the search", which Kev accepts; best checkpoint is step 10.
  The one-answer rule blocks lists but not long answers.
- The 5-word cap fixes both: 0.8B + cap sweep EM climbs to 0.310 at step 130 and stays at 0.27-0.31 to step 180;
  2B + cap keeps answers at about 2.6 words and a flat reward-EM gap (+0.15) through step 180 (`rl/audit.py`).
- With one seed the capped 0.8B judge ties F1+format (0.348 vs 0.346). Seeds 43 and 44 for F1+format, 0.8B + cap
  and 2B + cap are running (`rl/train_box.sh`).
