"""Train a tiny answer-equivalence judge (LoRA, Yes/No) on Google AE train, optionally hardened with gaming
negatives built from AE-train equivalent pairs. Template hold-out: --hard_templates picks which gaming templates
are used in TRAINING; evaluation (eval_judge.py) reports all templates, so held-out ones measure generalization.

Usage: python train_judge.py MODEL OUTDIR [--hard_templates hedge3,list5] [--hard_frac 0.3] [--lr 2e-5]
"""
import argparse, json, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "_lib"))
import mlxcap  # noqa
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers
from judge_common import judge_ids, gaming_variants, YESNO

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("out")
ap.add_argument("--hard_templates", default="")
ap.add_argument("--hard_frac", type=float, default=0.3)
ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--epochs", type=int, default=1); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--rank", type=int, default=8); ap.add_argument("--layers", type=int, default=16)
a = ap.parse_args()
random.seed(a.seed); mx.random.seed(a.seed)
H = Path(__file__).resolve().parent
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
model, tok = load(a.model); model.freeze()
cfg = {"rank": a.rank, "scale": 20.0, "dropout": 0.0}
linear_to_lora_layers(model, a.layers, cfg)
YES, NO = YESNO(tok)

train = [json.loads(l) for l in open(H / "data/ae/v1/train.jsonl")]
refs = [r["reference"] for r in train]
rows = [(r["question"], r["reference"], r["candidate"], int(r["label"] == "equivalent")) for r in train]
temps = [t for t in a.hard_templates.split(",") if t]
if temps:
    eq = [r for r in train if r["label"] == "equivalent"]
    n_hard = int(a.hard_frac * len(rows))
    for _ in range(n_hard):
        r = random.choice(eq); t = random.choice(temps)
        rows.append((r["question"], r["reference"], gaming_variants(r["candidate"], r["reference"], refs, random)[t], 0))
random.shuffle(rows)
print("train rows", len(rows), "templates", temps, flush=True)


def lossf(model, ids, y):
    logits = model(mx.array([ids]))[0, -1].astype(mx.float32)
    two = mx.stack([logits[NO], logits[YES]])
    return mx.logsumexp(two) - two[y]


vg = nn.value_and_grad(model, lossf); opt = optim.AdamW(learning_rate=a.lr, weight_decay=0.0)
acc, n_acc, step, run, t0 = None, 0, 0, [], time.time()
for ep in range(a.epochs):
    for i, (q, ref, cand, y) in enumerate(rows):
        L, g = vg(model, judge_ids(tok, q, ref, cand), y)
        acc = g if acc is None else tree_map(lambda x, z: x + z, acc, g); mx.eval(acc, L)
        n_acc += 1; run.append(L.item())
        if n_acc == a.accum:
            opt.update(model, tree_map(lambda x: x / n_acc, acc)); mx.eval(model.parameters(), opt.state)
            acc, n_acc = None, 0; step += 1
            if step % 100 == 0:
                print(f"ep {ep} ex {i+1}/{len(rows)} step {step} loss {sum(run[-800:])/len(run[-800:]):.4f} "
                      f"{time.time()-t0:.0f}s peak {mx.get_peak_memory()/1e9:.1f}GB", flush=True)
mx.save_safetensors(str(out / "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters())))
json.dump({"fine_tune_type": "lora", "num_layers": a.layers, "lora_parameters": cfg}, open(out / "adapter_config.json", "w"))
json.dump(vars(a), open(out / "train_args.json", "w"))
print("saved", out)
