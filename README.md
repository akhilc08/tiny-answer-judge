# tiny-answer-judge

A ~0.6B answer-equivalence judge used as the reward inside RL training of small QA/search agents, hardened so
the policy can't game it with hedged or listed answers ("d1, GOLD, or d2"). Started as a NAACL 2027 idea in
the naacl-27 repo (overnight fine-tuning loop, 2026-10-04).

**Why a small model:** the reward runs inside every GRPO step (40 rollouts/step, thousands of steps) next to the
policy on one machine.

## Status
- `results.md` — all numbers, verdict, and what's needed to finish. Short version:
  - Off-the-shelf xVerify-0.5B accepts 86-92% of hedged/listed answers containing the gold (38% of ordinary
    wrong answers). A Qwen3-0.6B judge trained on Google AE gets 90.7% AE accuracy (BEM: 89.4) but is just as
    gameable. Adding gaming negatives keeps 90.0% accuracy and drops acceptance to 0-1% (1.1% on a held-out
    template, 51% on another).
  - GRPO with a Qwen3-0.6B policy runs at 21.5 s/step, 9 GB peak (Qwen3.5 can't be trained in MLX <20 GB).
  - **Not run yet:** the RL reward comparison (`run_rl_comparison.sh`, ~5 h).
- `idea.md`, `PREDICTIONS.md`, `prior_work.md` — idea, pre-registered predictions, competitor check.

## Files
- `static_judge_check.py` — xVerify on AE test + gaming variants. `lexical_baselines.py` — EM/F1 on AE.
- `train_judge.py` / `eval_judge.py` / `judge_common.py` — the tiny judge (LoRA, MLX).
- `grpo_probe.py` — step-time probe. `grpo_train.py` — minimal on-policy GRPO with em / f1 / f1fmt / judge / xverify rewards and a hacking audit.
- `_lib/` — memguard (kills a job tree above 20 GB using phys_footprint), MLX memory caps, likelihood helpers.

## Reproduce
`./setup.sh`, then e.g. `.venv/bin/python _lib/memguard.py -- .venv/bin/python train_judge.py mlx-community/Qwen3-0.6B-4bit adapters/j06_hl --hard_templates hedge3,list5`, then `./run_rl_comparison.sh`.
