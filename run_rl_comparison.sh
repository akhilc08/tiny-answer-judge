#!/bin/bash
# The decisive experiment (not yet run): GRPO on MuSiQue with four answer rewards, Qwen3-0.6B policy,
# 150 steps each (~1 h each at 21.5 s/step). Every job goes through memguard (20 GB cap).
cd "$(dirname "$0")"
MG=".venv/bin/python _lib/memguard.py --"; PY=.venv/bin/python; Q06=mlx-community/Qwen3-0.6B-4bit
$MG $PY grpo_train.py $Q06 runs/smoke --reward f1fmt --steps 6 --eval_every 6 --n_eval 40 > runs_smoke.log 2>&1
for R in f1fmt "judge:adapters/j06_hl" em xverify; do
  T=$(echo $R | tr ':/' '__')
  $MG $PY grpo_train.py $Q06 runs/$T --reward "$R" --steps 150 --eval_every 50 --n_eval 200 > runs_$T.log 2>&1
done
