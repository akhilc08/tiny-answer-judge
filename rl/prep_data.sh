#!/bin/bash
# Download the corpus, Search-R1's E5 flat index, the 7 test sets and MuSiQue train; build IVF4096-SQ8; push to S3.
#   bash rl/prep_data.sh s3://bucket
set -euo pipefail
B=$1; D=/data; sudo mkdir -p $D && sudo chown $USER $D; cd $D
export PATH="$HOME/.local/bin:$PATH"
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv -q -p 3.12 $D/venv 2>/dev/null || true; . $D/venv/bin/activate
uv pip install -q faiss-cpu numpy huggingface_hub hf_transfer
export HF_HUB_ENABLE_HF_TRANSFER=1
FR=RUC-NLPIR/FlashRAG_datasets
python - <<PY
from huggingface_hub import hf_hub_download as g
files=["nq/test.jsonl","triviaqa/test.jsonl","popqa/test.jsonl","hotpotqa/dev.jsonl","2wikimultihopqa/dev.jsonl",
       "musique/dev.jsonl","bamboogle/test.jsonl","musique/train.jsonl"]
for f in files: g("$FR", f, repo_type="dataset", local_dir="$D/qa")
g("PeterJinGo/wiki-18-corpus","wiki-18.jsonl.gz",repo_type="dataset",local_dir="$D/wiki18")
for p in ["part_aa","part_ab"]: g("PeterJinGo/wiki-18-e5-index",p,repo_type="dataset",local_dir="$D/wiki18")
PY
wc -l qa/*/*.jsonl
[ -f wiki18/e5_Flat.index ] || { cat wiki18/part_aa wiki18/part_ab > wiki18/e5_Flat.index && rm wiki18/part_aa wiki18/part_ab; }
python ~/rl/build_index.py wiki18/e5_Flat.index wiki18/e5_IVF4096_SQ8.index
aws s3 cp --recursive qa $B/qa
aws s3 cp wiki18/wiki-18.jsonl.gz $B/wiki18/
aws s3 cp wiki18/e5_IVF4096_SQ8.index $B/wiki18/
echo PREP_OK
