#!/bin/bash
# Unattended GRPO run on a fresh GPU box (run as root from EC2 user data): setup from S3, optional judge server,
# train to 180 steps, sweep checkpoints, full eval of the best one, everything synced to S3, then power off.
#   bash train_box.sh <run name> <judge spec or "none"> [Hydra overrides...]
# The retriever is served by the main box (RETRIEVER, private IP); the judge shares this box's GPU.
set -x
RUN=$1; JUDGE=$2; shift 2
B=s3://taj-rl-36287b6e; D=/data/runs/$RUN
RETRIEVER=${RETRIEVER:-http://172.31.10.36:8100/search}
mkdir -p /work /data/qa /data/judges $D
aws s3 sync --quiet $B/code/work /work
aws s3 sync --quiet $B/qa /data/qa
[ "$JUDGE" != none ] && aws s3 sync --quiet $B/judges /data/judges
chown -R ubuntu /data /work

# 32 GB RAM boxes need swap for the step-10 checkpoint save (Ray's OOM killer is disabled below).
if [ "$(free -g | awk '/Mem:/{print $2}')" -lt 100 ] && ! swapon --show | grep -q .; then
  fallocate -l 32G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile; sysctl vm.swappiness=60
fi
docker pull -q nvcr.io/nvidia/nemo-rl:v0.8.0

( while true; do aws s3 sync --quiet $D $B/runs/$RUN/ --exclude "hf/*" --exclude "ckpt/tmp_*"
  aws s3 cp --quiet /var/log/taj-train.log $B/runs/$RUN/box.log; sleep 900; done ) &

if [ "$JUDGE" != none ]; then
  export PATH="/root/.local/bin:$PATH"
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  uv venv -q -p 3.12 /data/venv
  uv pip install -q -p /data/venv/bin/python torch transformers peft accelerate safetensors sentencepiece huggingface_hub numpy
  uv pip install -q -p /data/venv/bin/python flash-linear-attention || true
  cd /work && (HF_HOME=/data/hf nohup /data/venv/bin/python rl/judge_server.py --judge "$JUDGE" --port 8200 \
    > /data/judge.log 2>&1 < /dev/null &)
  until curl -s -m5 localhost:8200 >/dev/null; do sleep 10; done; sleep 30
fi

RAY_memory_monitor_refresh_ms=0 bash /work/rl/launch.sh $RUN cluster.gpus_per_node=1 grpo.max_num_steps=180 \
  env.search.cfg.retriever_url=$RETRIEVER policy.offload_optimizer_for_refit=false \
  policy.generation.vllm_cfg.gpu_memory_utilization=0.5 "$@"
sleep 60
while docker ps --format '{{.Names}}' | grep -qx grpo-$RUN; do sleep 120; done
pkill -f "^/data/venv/bin/python rl/judge_server.py"   # free the GPU for evaluation
sleep 20

USER=root EVAL_ARGS="--retriever $RETRIEVER" bash /work/rl/sweep.sh $RUN 180 > $D/sweep.out 2>&1
aws s3 sync --quiet $D $B/runs/$RUN/ --exclude "hf/*" --exclude "ckpt/tmp_*"
echo TRAIN_BOX_DONE
aws s3 cp --quiet /var/log/taj-train.log $B/runs/$RUN/box.log
shutdown -h now
