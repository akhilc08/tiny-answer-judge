#!/bin/bash
# Prepare a GPU box for search-agent GRPO: data + index from S3, host venv for the retriever and judge servers,
# the NeMo-RL container. Idempotent.   bash /work/rl/box_setup.sh s3://taj-rl-36287b6e
set -euo pipefail
B=$1; D=/data; mkdir -p $D/qa $D/wiki18 $D/judges $D/runs
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
aws s3 sync --quiet $B/qa $D/qa
aws s3 sync --quiet $B/judges $D/judges
[ -f $D/wiki18/e5_IVF4096_SQ8.index ] || aws s3 cp --quiet $B/wiki18/e5_IVF4096_SQ8.index $D/wiki18/
if [ ! -f $D/wiki18/wiki-18.jsonl ]; then
  aws s3 cp --quiet $B/wiki18/wiki-18.jsonl.gz $D/wiki18/
  # the released file is a gzipped tar holding one jsonl
  tar -xzf $D/wiki18/wiki-18.jsonl.gz -O > $D/wiki18/wiki-18.jsonl && rm $D/wiki18/wiki-18.jsonl.gz
fi
if [ ! -x $D/venv/bin/python ]; then
  uv venv -q -p 3.12 $D/venv
  uv pip install -q -p $D/venv/bin/python torch transformers peft accelerate safetensors sentencepiece \
     huggingface_hub faiss-cpu numpy
  uv pip install -q -p $D/venv/bin/python flash-linear-attention || echo "fla not installed (judge slower)"
fi
sudo docker image inspect nvcr.io/nvidia/nemo-rl:v0.8.0 >/dev/null 2>&1 || sudo docker pull -q nvcr.io/nvidia/nemo-rl:v0.8.0
echo BOX_OK
