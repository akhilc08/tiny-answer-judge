#!/bin/bash
# One-time setup on a fresh AWS GPU box (Deep Learning AMI, Ubuntu). Run from the repo root.
# Creates .venv-gpu (our judges + Laya) and ext/kev (Kev's own uv environment), and downloads the data.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

uv venv --python 3.12 .venv-gpu
uv pip install --python .venv-gpu/bin/python torch transformers peft accelerate sentencepiece tiktoken \
  protobuf safetensors huggingface_hub "laya" flash-linear-attention causal-conv1d || \
uv pip install --python .venv-gpu/bin/python torch transformers peft accelerate sentencepiece tiktoken \
  protobuf safetensors huggingface_hub "laya"   # fast kernels are optional

mkdir -p ext
[ -d ext/kev ] || git clone --depth 1 https://github.com/jaredpalmer/kev.git ext/kev
(cd ext/kev && uv sync --extra serve)

mkdir -p data/evouna data/pedants
[ -d data/ae ] || git clone --depth 1 https://github.com/google-research-datasets/answer-equivalence-dataset data/ae
[ -f data/evouna/NQ.json ] || curl -sL -o data/evouna/NQ.json https://raw.githubusercontent.com/wangcunxiang/QA-Eval/main/EVOUNA/NQ.json
[ -f data/evouna/TQ.json ] || curl -sL -o data/evouna/TQ.json https://raw.githubusercontent.com/wangcunxiang/QA-Eval/main/EVOUNA/TQ.json
[ -f data/pedants/answer_equivalence_dataset.jsonl ] || curl -sL -o data/pedants/answer_equivalence_dataset.jsonl \
  https://huggingface.co/datasets/zli12321/pedants_qa_evaluation_bench/resolve/main/answer_equivalence_dataset.jsonl
.venv-gpu/bin/python -m unittest tests/test_judges.py
nvidia-smi --query-gpu=name,memory.total --format=csv
echo SETUP_OK
