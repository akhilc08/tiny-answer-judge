#!/bin/bash
# Run a GRPO job in the NeMo-RL container with /data and /work mounted; extra args are Hydra overrides.
#   bash /work/rl/launch.sh <run name> [overrides...]
set -uo pipefail
NAME=$1; shift
mkdir -p /data/runs/$NAME /data/hf
sudo docker rm -f grpo-$NAME >/dev/null 2>&1
sudo docker run -d --name grpo-$NAME --gpus all --ipc=host --network host --ulimit memlock=-1 --ulimit stack=67108864 \
  -v /data:/data -v /work:/work -e HF_HOME=/data/hf -e PYTHONUNBUFFERED=1 -e RAY_memory_monitor_refresh_ms=${RAY_memory_monitor_refresh_ms:-250} -w /opt/nemo-rl \
  nvcr.io/nvidia/nemo-rl:v0.8.0 \
  bash -c "uv run python /work/rl/run_grpo_search.py --config /work/rl/grpo_search.yaml \
    checkpointing.checkpoint_dir=/data/runs/$NAME/ckpt logger.log_dir=/data/runs/$NAME/logs $* \
    > /data/runs/$NAME/train.log 2>&1"
echo "started grpo-$NAME"
