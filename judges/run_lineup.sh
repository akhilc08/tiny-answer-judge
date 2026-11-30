#!/bin/bash
# Train and test the judge lineup on one GPU box. Resumable: a step whose result file exists is skipped, and a
# failed step is logged to runs/judges/FAILED and the script moves on.
#   bash judges/run_lineup.sh A    # plain Qwen LMs (zero-shot + LoRA on AE) and the Qwen3 references
#   bash judges/run_lineup.sh B    # Jev and Kev (zero-shot + fine-tuned)
#   bash judges/run_lineup.sh C    # Laya, DeBERTa, ModernBERT
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH" HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false
[ -f .env ] && set -a && . ./.env && set +a
PY=.venv-gpu/bin/python; R=runs/judges; mkdir -p $R/logs
OPENROUTER=https://openrouter.ai/api/alpha/decisions

step() {  # step <name> <command...>
  local name=$1; shift
  if [ -f "$R/done/$name" ]; then echo "skip $name"; return; fi
  echo "=== $name $(date -u +%H:%M:%S)"; mkdir -p $R/done
  if "$@" > "$R/logs/$name.log" 2>&1; then touch "$R/done/$name"; echo "ok $name";
  else echo "$name $(date -u)" >> $R/FAILED; echo "FAILED $name (see $R/logs/$name.log)"; tail -5 "$R/logs/$name.log"; fi
}
ev() { $PY judges/evaluate.py --judge "$1" --tag "$2"; }

kev_stop() {  # stop whatever listens on 8009 and wait until the port is free
  pkill -f "python -m kev.serve" 2>/dev/null
  for i in $(seq 1 60); do curl -sf localhost:8009/v1/models >/dev/null || return 0; sleep 2; done
  return 1
}

kev_eval() {  # kev_eval <run dir or hub id> <tag>
  kev_stop || { echo "port 8009 still busy"; return 1; }
  (cd ext/kev && exec uv run --extra serve python -m kev.serve --run "$1" --port 8009) > "$R/logs/$2.server.log" 2>&1 &
  for i in $(seq 1 180); do curl -sf localhost:8009/v1/models >/dev/null && break; sleep 5; done
  # refuse to score if the server is not serving the run we asked for
  curl -s localhost:8009/v1/models | grep -qF "$(basename "$1")\"" || { echo "server not serving $1"; curl -s localhost:8009/v1/models; kev_stop; return 1; }
  ev "api:kev-latest@http://127.0.0.1:8009/v1/systemone" "$2"; local rc=$?
  kev_stop; return $rc
}

kev_train() {  # kev_train <size> <base revision> <batch> <accum> <checkpointing>
  (cd ext/kev && uv run python -m kev.train --data ../../$R/decision_data/kev_train.jsonl \
     --base Qwen/Qwen3.5-$1-Base --base_revision $2 --init_from jaredpalmer/kev-$(echo $1 | tr A-Z a-z) \
     --epochs 2 --lr 2e-5 --batch $3 --accum $4 --dtype bf16 --checkpointing $5 --device cuda \
     --out ../../$R/kev-$1-ae)
}

if [ "$1" = A ]; then
  for m in 0.8B 2B 4B 9B; do
    step zs-qwen35-$m ev lm:Qwen/Qwen3.5-$m zs-qwen35-$m
  done
  step train-qwen35-0.8B $PY judges/train_lm.py Qwen/Qwen3.5-0.8B $R/qwen35-0.8B --lr 1e-4
  step train-qwen35-2B   $PY judges/train_lm.py Qwen/Qwen3.5-2B   $R/qwen35-2B   --lr 1e-4
  step train-qwen35-4B   $PY judges/train_lm.py Qwen/Qwen3.5-4B   $R/qwen35-4B   --lr 5e-5 --grad_ckpt 1
  step train-qwen35-9B   $PY judges/train_lm.py Qwen/Qwen3.5-9B   $R/qwen35-9B   --lr 5e-5 --grad_ckpt 1 --bs 8 --accum 2
  for m in 0.8B 2B 4B 9B; do
    step ft-qwen35-$m ev lm:Qwen/Qwen3.5-$m@$R/qwen35-$m ft-qwen35-$m
  done
  step train-qwen3-0.6B $PY judges/train_lm.py Qwen/Qwen3-0.6B $R/qwen3-0.6B --lr 1e-4
  step ft-qwen3-0.6B ev lm:Qwen/Qwen3-0.6B@$R/qwen3-0.6B ft-qwen3-0.6B
  step train-reranker-0.6B $PY judges/train_lm.py Qwen/Qwen3-Reranker-0.6B $R/reranker-0.6B --lr 1e-4
  step ft-reranker-0.6B ev lm:Qwen/Qwen3-Reranker-0.6B@$R/reranker-0.6B ft-reranker-0.6B
fi

if [ "$1" = B ]; then
  step jev ev "api:typesafe/jev-1.14@$OPENROUTER" jev-1.14
  step export $PY judges/export_decisions.py $R/decision_data
  step zs-kev-0.8B kev_eval jaredpalmer/kev-0.8b zs-kev-0.8B
  step zs-kev-4B   kev_eval jaredpalmer/kev-4b   zs-kev-4B
  step zs-kev-9B   kev_eval jaredpalmer/kev-9b   zs-kev-9B
  step train-kev-0.8B kev_train 0.8B dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68 8 1 0
  step train-kev-4B   kev_train 4B   1001bb4d826a52d1f399e183466143f4da7b741b 4 2 1
  step train-kev-9B   kev_train 9B   68c46c4b3498877f3ef123c856ecfde50c39f404 2 4 1
  for m in 0.8B 4B 9B; do step ft-kev-$m kev_eval $PWD/$R/kev-$m-ae ft-kev-$m; done
fi

if [ "$1" = D ]; then  # zero-shot Kev 4B/9B, split from B so they can run on a second box
  step zs-kev-4B kev_eval jaredpalmer/kev-4b zs-kev-4B
  step zs-kev-9B kev_eval jaredpalmer/kev-9b zs-kev-9B
fi

if [ "$1" = E ]; then  # reruns: DeBERTa in fp32 (bf16 gave NaN), reranker on its own lowercase yes/no tokens
  step train-deberta-fp32 $PY judges/train_encoder.py microsoft/deberta-v3-large $R/deberta-v3-large-fp32 --lr 1e-5
  step ft-deberta-fp32 ev enc:$R/deberta-v3-large-fp32 ft-deberta-v3-large
  step train-reranker-fix $PY judges/train_lm.py Qwen/Qwen3-Reranker-0.6B $R/reranker-0.6B-fix --lr 1e-4
  step ft-reranker-fix ev lm:Qwen/Qwen3-Reranker-0.6B@$R/reranker-0.6B-fix ft-reranker-0.6B
fi

if [ "$1" = C ]; then  # encoders and Laya; split from B so they can run on a second box
  step export $PY judges/export_decisions.py $R/decision_data
  step zs-laya ev laya:convaiinnovations/laya zs-laya
  step train-laya $PY -c "from laya.train import finetune; print(finetune('$R/decision_data/laya_train.jsonl', 'convaiinnovations/laya', '$R/laya-ae', device='cuda'))"
  step ft-laya ev laya:$R/laya-ae ft-laya
  step train-deberta $PY judges/train_encoder.py microsoft/deberta-v3-large $R/deberta-v3-large --lr 1e-5
  step ft-deberta ev enc:$R/deberta-v3-large ft-deberta-v3-large
  step train-modernbert $PY judges/train_encoder.py answerdotai/ModernBERT-large $R/modernbert-large --lr 2e-5
  step ft-modernbert ev enc:$R/modernbert-large ft-modernbert-large
fi
echo "LINEUP $1 FINISHED $(date -u)"; touch $R/LINEUP_$1_FINISHED
