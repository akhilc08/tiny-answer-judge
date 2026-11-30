"""Feasibility probe: seconds per GRPO step on the laptop (rollouts + one policy-gradient update).

Single-turn MuSiQue reading QA with the 20 given paragraphs in context (upper bound on prompt length
vs a search agent that sees top-k retrieved paragraphs). Usage: python grpo_probe.py MODEL [Q=8] [G=5] [PARAS=20]
"""
import ast, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "_lib"))
import mlxcap  # noqa
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from datasets import load_from_disk
from mlx_lm import load
from mlx_lm.generate import batch_generate
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx.utils import tree_map

model_id = sys.argv[1]; Q = int(sys.argv[2]) if len(sys.argv) > 2 else 8
G = int(sys.argv[3]) if len(sys.argv) > 3 else 5; P = int(sys.argv[4]) if len(sys.argv) > 4 else 20
model, tok = load(model_id)
model.freeze(); linear_to_lora_layers(model, 16, {"rank": 16, "scale": 20.0, "dropout": 0.0})
ds = load_from_disk(str(Path(__file__).resolve().parent / "data/musique/hf"))["train"].select(range(Q))


def prompt(r):
    paras = r["paragraphs"]; paras = (ast.literal_eval(paras) if isinstance(paras, str) else paras)[:P]
    ctx = "\n\n".join(f"[{p['title']}] {p['paragraph_text']}" for p in paras)
    msg = f"{ctx}\n\nQuestion: {r['question']}\nThink briefly, then give the final answer as <answer>...</answer>."
    s = tok.apply_chat_template([{"role": "user", "content": msg}], add_generation_prompt=True, tokenize=False,
                                enable_thinking=False)
    return tok.encode(s, add_special_tokens=False)


prompts = [prompt(r) for r in ds for _ in range(G)]
print("mean prompt tokens", sum(map(len, prompts)) / len(prompts), flush=True)
t0 = time.time()
res = batch_generate(model, tok, prompts, max_tokens=256, sampler=make_sampler(temp=1.0), return_token_ids=True)
t_gen = time.time() - t0
outs = res.token_ids if hasattr(res, "token_ids") else [tok.encode(t) for t in res.texts]
ntok = sum(len(o) for o in outs)
print(f"generation: {len(prompts)} rollouts, {ntok} new tokens, {t_gen:.1f}s, peak {mx.get_peak_memory()/1e9:.1f}GB", flush=True)
print("sample:", tok.decode(outs[0])[:300].replace("\n", " "), flush=True)

adv = [((i % G) - (G - 1) / 2) / G for i in range(len(prompts))]  # dummy advantages


def lossf(model, ids, plen, A):
    logits = model(ids[:, :-1]).astype(mx.float32)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    t = mx.take_along_axis(lp, ids[:, 1:, None], axis=-1)[0, plen - 1:, 0]
    return -A * t.mean()


model.train()  # qwen3_5 uses a non-differentiable Metal kernel unless training=True
vg = nn.value_and_grad(model, lossf); opt = optim.AdamW(learning_rate=1e-6)
t0 = time.time(); acc = None
for p, o, A in zip(prompts, outs, adv):
    L, g = vg(model, mx.array([p + list(o)]), len(p), A)
    acc = g if acc is None else tree_map(lambda x, y: x + y, acc, g); mx.eval(acc)
opt.update(model, acc); mx.eval(model.parameters())
t_tr = time.time() - t0
print(f"update: {t_tr:.1f}s, peak {mx.get_peak_memory()/1e9:.1f}GB", flush=True)
print(f"STEP_SECONDS {t_gen + t_tr:.1f} (Q={Q} G={G} paragraphs={P})", flush=True)
