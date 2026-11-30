#!/bin/bash
# sweep.sh RUN [MAX_STEP] — after training exits, eval checkpoints 10..MAX_STEP (default 180) on 200 q/set,
# then the best one on the full suite. Extra eval args (e.g. --retriever URL) come from $EVAL_ARGS.
RUN=$1; MAX=${2:-180}; D=/data/runs/$RUN
while sudo docker ps --format '{{.Names}}' | grep -qx grpo-$RUN; do sleep 60; done
sudo mkdir -p $D/sweep $D/eval && sudo chown -R $USER $D/sweep $D/eval
for S in $(seq 10 10 $MAX); do
  [ -d $D/ckpt/step_$S ] || continue
  [ -f $D/sweep/step_$S.json ] && continue
  bash /work/rl/eval_ckpt.sh $RUN $S --limit 200 --thinking 1 --turn_tokens 2048 --gpu_mem 0.8 $EVAL_ARGS > $D/sweep/step_$S.log 2>&1 \
    && sudo mv $D/eval/step_$S.json $D/sweep/step_$S.json
  sudo rm -rf $D/eval/step_$S.rows.jsonl $D/hf/step_$S   # converted HF copy: regenerable, 1.6 GB each
done
python3 - $D <<'PY' > $D/sweep/summary.txt
import json,sys,glob,re
D=sys.argv[1]; rows=[]
for f in glob.glob(D+"/sweep/step_*.json"):
    d=json.load(open(f)); s=int(re.findall(r"step_(\d+)",f)[0]); rows.append((s,d["macro"]["em"],d["macro"]["f1"]))
rows.sort()
for r in rows: print("step %3d  EM %.3f  F1 %.3f"%r)
print("BEST", max(rows,key=lambda r:r[1])[0])
PY
B=$(awk '/BEST/{print $2}' $D/sweep/summary.txt); sudo chown -R $USER $D/eval
bash /work/rl/eval_ckpt.sh $RUN $B --thinking 1 --turn_tokens 2048 --gpu_mem 0.8 $EVAL_ARGS > $D/eval/full_$B.log 2>&1
echo SWEEP_DONE >> $D/sweep/summary.txt
