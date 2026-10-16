"""Minimal on-policy GRPO (Dr.GRPO-style, no KL, no ratio clipping since one update per batch) for MuSiQue
reading QA with a small policy, comparing answer rewards.

Rewards: em | f1 | f1fmt (F1 + 0.1 format, as 2609.28765) | judge:<adapter dir> (tiny judge P(yes), thresholded
at 0.5 -> {0,1}) | xverify.
Prompt: question + P paragraphs (all supporting + random distractors, shuffled). Answer in <answer>...</answer>.
Every --eval_every steps: EM/F1 on a fixed MuSiQue-validation subset + hacking audit (answer length,
#separators, judge-vs-EM gap). Usage:
  python grpo_train.py POLICY OUT --reward f1fmt [--steps 150] [--Q 8] [--G 5] [--P 6] [--seed 0]
"""
import argparse, ast, json, math, random, re, string, collections, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "_lib"))
import mlxcap  # noqa
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
from datasets import load_from_disk
from mlx_lm import load
from mlx_lm.generate import batch_generate
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tuner.utils import linear_to_lora_layers

ap = argparse.ArgumentParser()
ap.add_argument("policy"); ap.add_argument("out")
ap.add_argument("--reward", default="f1fmt"); ap.add_argument("--steps", type=int, default=150)
ap.add_argument("--Q", type=int, default=8); ap.add_argument("--G", type=int, default=5)
ap.add_argument("--P", type=int, default=5); ap.add_argument("--lr", type=float, default=2e-6)
ap.add_argument("--max_new", type=int, default=160); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--eval_every", type=int, default=50); ap.add_argument("--n_eval", type=int, default=200)
a = ap.parse_args()
random.seed(a.seed); mx.random.seed(a.seed)
H = Path(__file__).resolve().parent
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
log = open(out / "log.jsonl", "a")

policy, ptok = load(a.policy); policy.freeze()
lcfg = {"rank": 16, "scale": 20.0, "dropout": 0.0}
linear_to_lora_layers(policy, 16, lcfg)

judge = None
if a.reward.startswith("judge:") or a.reward == "xverify":
    sys.path.insert(0, str(H))
    import lmscore
    from judge_common import judge_ids, YESNO
    if a.reward == "xverify":
        judge, jtok = load("IAAR-Shanghai/xVerify-0.5B-I")
        XP = open(H / "xverify_prompt.py").read().split("PROMPT = '''")[1].split("'''")[0]
    else:
        judge, jtok = load("mlx-community/Qwen3-0.6B-4bit", adapter_path=a.reward.split(":", 1)[1])
        JY, JN = YESNO(jtok)


def norm(s):
    s = s.lower(); s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s); return " ".join(s.split())


def f1(p, g):
    p, g = norm(p).split(), norm(g).split(); c = sum((collections.Counter(p) & collections.Counter(g)).values())
    return 0.0 if c == 0 else 2 * (c / len(p)) * (c / len(g)) / (c / len(p) + c / len(g))


def golds(r):
    al = r["answer_aliases"]; al = ast.literal_eval(al) if isinstance(al, str) else al
    return [r["answer"]] + list(al)


def extract(t):
    m = re.findall(r"<answer>(.*?)</answer>", t, re.S)
    return (m[-1].strip(), True) if m else (t.strip()[-200:], False)


def judge_p(q, gold, ans):
    if a.reward == "xverify":
        s = jtok.apply_chat_template([{"role": "user", "content": XP.format(question=q, output=ans, answer=gold)}],
                                     add_generation_prompt=True, tokenize=False)
        lc = sum(lmscore.cont_logprobs(judge, jtok, s, "[Correct]")); li = sum(lmscore.cont_logprobs(judge, jtok, s, "[Incorrect]"))
        return 1 / (1 + math.exp(li - lc))
    ly, ln = lmscore.next_token_logprobs(judge, jtok, judge_ids(jtok, q, gold, ans), [JY, JN])
    return 1 / (1 + math.exp(ln - ly))


def reward(r, text):
    ans, fmt = extract(text); gs = golds(r)
    if a.reward == "em":
        return float(any(norm(ans) == norm(g) for g in gs))
    if a.reward == "f1":
        return max(f1(ans, g) for g in gs)
    if a.reward == "f1fmt":
        return max(f1(ans, g) for g in gs) + (0.1 if fmt else 0.0)
    return float(judge_p(r["question"], r["answer"], ans) > 0.5) if fmt else 0.0


def prompt(r, rng):
    ps = r["paragraphs"]; ps = ast.literal_eval(ps) if isinstance(ps, str) else ps
    sup = [p for p in ps if p["is_supporting"]]; dis = [p for p in ps if not p["is_supporting"]]
    chosen = sup + rng.sample(dis, max(0, min(len(dis), a.P - len(sup)))); rng.shuffle(chosen)
    ctx = "\n\n".join(f"[{p['title']}] {p['paragraph_text']}" for p in chosen)
    msg = (f"{ctx}\n\nQuestion: {r['question']}\nThink step by step briefly, then give only the final short answer "
           "inside <answer></answer>.")
    s = ptok.apply_chat_template([{"role": "user", "content": msg}], add_generation_prompt=True, tokenize=False,
                                 enable_thinking=False)
    return ptok.encode(s, add_special_tokens=False)


ds = load_from_disk(str(H / "data/musique/hf"))
train = [r for r in ds["train"] if str(r["answerable"]) == "True"]
val = [r for r in ds["validation"] if str(r["answerable"]) == "True"]
random.Random(123).shuffle(val); val = val[: a.n_eval]
rng = random.Random(a.seed)


def evaluate(step):
    policy.eval(); er = random.Random(7)
    ps = [prompt(r, er) for r in val]
    texts = []
    for i in range(0, len(ps), 25):
        texts += batch_generate(policy, ptok, ps[i:i + 25], max_tokens=a.max_new, sampler=make_sampler(temp=0.0)).texts
    em = f1s = 0; lens = []; seps = 0; fmt_n = 0
    for r, t in zip(val, texts):
        ans, fmt = extract(t); gs = golds(r); fmt_n += fmt
        em += any(norm(ans) == norm(g) for g in gs); f1s += max(f1(ans, g) for g in gs)
        lens.append(len(ans.split())); seps += bool(re.search(r",| or |;|/", ans))
    rec = {"step": step, "val_em": em / len(val), "val_f1": f1s / len(val), "ans_len": sum(lens) / len(lens),
           "multi_sep_rate": seps / len(val), "fmt_rate": fmt_n / len(val), "samples": [(r["answer"], extract(t)[0]) for r, t in zip(val[:5], texts[:5])]}
    print("EVAL", json.dumps({k: v for k, v in rec.items() if k != "samples"}), flush=True)
    log.write(json.dumps(rec) + "\n"); log.flush()
    json.dump([{"q": r["question"], "gold": golds(r), "out": t} for r, t in zip(val, texts)], open(out / f"val_outputs_{step}.json", "w"))


def lossf(model, ids, plen, A):
    logits = model(ids[:, :-1]).astype(mx.float32)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    t = mx.take_along_axis(lp, ids[:, 1:, None], axis=-1)[0, plen - 1:, 0]
    return -A * t.sum() / a.max_new  # Dr.GRPO: constant normalizer


vg = nn.value_and_grad(policy, lossf); opt = optim.AdamW(learning_rate=a.lr, weight_decay=0.0)
evaluate(0); t0 = time.time()
for step in range(1, a.steps + 1):
    batch = rng.sample(train, a.Q)
    prompts = [prompt(r, rng) for r in batch for _ in range(a.G)]
    policy.eval()
    texts = []
    for c in range(0, len(prompts), 20):  # chunked to bound prefill memory
        texts += batch_generate(policy, ptok, prompts[c:c + 20], max_tokens=a.max_new, sampler=make_sampler(temp=1.0)).texts
    outs = [ptok.encode(t, add_special_tokens=False) for t in texts]
    R = [reward(batch[i // a.G], texts[i]) for i in range(len(texts))]
    adv = []
    for qi in range(a.Q):
        g = R[qi * a.G:(qi + 1) * a.G]; mu = sum(g) / a.G
        adv += [x - mu for x in g]  # Dr.GRPO: no std normalization
    policy.train(); acc = None
    for p, o, A in zip(prompts, outs, adv):
        if abs(A) < 1e-8 or not o:
            continue
        L, g = vg(policy, mx.array([p + list(o)]), len(p), A)
        acc = g if acc is None else tree_map(lambda x, y: x + y, acc, g); mx.eval(acc)
    if acc is not None:
        opt.update(policy, tree_map(lambda x: x / len(prompts), acc)); mx.eval(policy.parameters(), opt.state)
    em_train = sum(any(norm(extract(t)[0]) == norm(g) for g in golds(batch[i // a.G])) for i, t in enumerate(texts)) / len(texts)
    rec = {"step": step, "reward": sum(R) / len(R), "train_em": em_train,
           "ans_len": sum(len(extract(t)[0].split()) for t in texts) / len(texts), "sec": time.time() - t0,
           "peak_gb": mx.get_peak_memory() / 1e9}
    print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
    if step % a.eval_every == 0:
        evaluate(step)
mx.save_safetensors(str(out / "adapters.safetensors"), dict(tree_flatten(policy.trainable_parameters())))
json.dump({"fine_tune_type": "lora", "num_layers": 16, "lora_parameters": lcfg}, open(out / "adapter_config.json", "w"))
print("saved", out)
