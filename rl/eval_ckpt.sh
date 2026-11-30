#!/bin/bash
# Convert a GRPO Megatron checkpoint to HF and run the 7-benchmark greedy eval in the NeMo-RL container.
#   bash /work/rl/eval_ckpt.sh <run name> <step> [extra eval args]     (step 0 = the untrained base model)
set -euo pipefail
RUN=$1; STEP=$2; shift 2
OUT=/data/runs/$RUN/eval/step_$STEP.json
[ -f $OUT ] && { echo "exists $OUT"; exit 0; }
VLLM_PY=/opt/ray_venvs/nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker/bin/python
if [ "$STEP" = 0 ]; then MODEL=Qwen/Qwen3.5-0.8B; CONVERT=true; else
  C=/data/runs/$RUN/ckpt/step_$STEP; MODEL=/data/runs/$RUN/hf/step_$STEP
  IT=$(ls -d $C/policy/weights/iter_* | tail -1)
  CONVERT="[ -f $MODEL/config.json ] || uv run --extra mcore python examples/converters/convert_megatron_to_hf.py \
    --config $C/config.yaml --hf-model-name Qwen/Qwen3.5-0.8B --megatron-ckpt-path $IT --hf-ckpt-path $MODEL"
fi
sudo docker run --rm --gpus ${GPUS:-all} --ipc=host --network host -v /data:/data -v /work:/work -e HF_HOME=/data/hf \
  -w /opt/nemo-rl nvcr.io/nvidia/nemo-rl:v0.8.0 bash -c "$CONVERT && \
  $VLLM_PY /work/rl/eval_search.py --model $MODEL --tokenizer Qwen/Qwen3.5-0.8B --out $OUT $*"
