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

## What's needed to finish (in order)
1. GRPO reward comparison, Qwen3-0.6B, 150 steps each: f1fmt, judge:adapters/j06_hl, em, xverify
   (`master_q1.sh` has the exact commands; ~5 h total). Then seeds (3) for f1fmt vs hardened judge.
2. Hacking audit from logs: answer length, multi-separator rate, judge-vs-EM gap over steps.
3. Cross-template hold-out the other way (j06_vw run was queued, not run); add "wrongfirst"-style negatives.
4. Held-out eval on other QA sets (HotpotQA/2Wiki from Search-R1's list) and PEDANTS data for the judge.
5. Note deviation: Qwen3.5-0.8B (2609.28765's policy) can't be trained in MLX within 20 GB (linear-attention
   backward OOM); Qwen3-0.6B used instead.
