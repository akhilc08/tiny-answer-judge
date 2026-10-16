#!/bin/bash
# Environment + data. Apple silicon (MLX). Adapters are not committed: re-train with train_judge.py.
cd "$(dirname "$0")"
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python mlx-lm datasets psutil scikit-learn numpy
mkdir -p data && git clone --depth 1 https://github.com/google-research-datasets/answer-equivalence-dataset data/ae
.venv/bin/python -c "from datasets import load_dataset; load_dataset('dgslibisey/MuSiQue').save_to_disk('data/musique/hf')"
