"""LoRA fine-tune a causal LM as a Yes/No answer-equivalence judge on Google AE train (no other data).

Loss: cross-entropy over the "No"/"Yes" logits at the last prompt position, as in legacy/mlx/train_judge.py.
  python judges/train_lm.py Qwen/Qwen3.5-0.8B runs/judges/qwen35-0.8b --lr 1e-4
"""
import argparse, json, math, random, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

import data
from backends import load_lm, lm_prompt, yes_no_ids


def batches(rows, tok, bs, max_len):
    for s in range(0, len(rows), bs):
        chunk = rows[s:s + bs]
        texts = [lm_prompt(tok, r["question"], r["refs"][0], r["candidate"]) for r in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_len,
                  add_special_tokens=False)
        yield enc, torch.tensor([int(r["label"]) for r in chunk])


def evaluate(model, tok, rows, yes, no, bs, max_len):
    model.eval(); correct = 0
    with torch.no_grad():
        for enc, y in batches(rows, tok, bs, max_len):
            logits = model(**enc.to("cuda")).logits[:, -1].float()
            correct += ((logits[:, yes] > logits[:, no]).long().cpu() == y).sum().item()
    model.train()
    return correct / len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("out")
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--rank", type=int, default=16); ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--grad_ckpt", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = load_lm(a.model)
    if a.grad_ckpt:
        model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    lcfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules="all-linear", exclude_modules=r".*(visual|vision).*")
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()
    yes, no = yes_no_ids(tok, a.model)
    train, dev = data.ae("train"), data.ae("dev")
    dev_sample = random.Random(1).sample(dev, min(1000, len(dev)))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = a.epochs * math.ceil(len(train) / (a.bs * a.accum))
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)
    log, t0, step = [], time.time(), 0
    model.train()
    for ep in range(a.epochs):
        random.shuffle(train)
        run = []
        for i, (enc, y) in enumerate(batches(train, tok, a.bs, a.max_len)):
            logits = model(**enc.to("cuda")).logits[:, -1].float()
            two = torch.stack([logits[:, no], logits[:, yes]], -1)
            loss = torch.nn.functional.cross_entropy(two, y.cuda()) / a.accum
            loss.backward(); run.append(loss.item() * a.accum)
            if (i + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(); step += 1
                if step % 50 == 0:
                    print(f"ep {ep} step {step}/{steps} loss {sum(run[-200:]) / len(run[-200:]):.4f} "
                          f"{time.time() - t0:.0f}s mem {torch.cuda.max_memory_allocated() / 1e9:.1f}GB", flush=True)
        acc = evaluate(model, tok, dev_sample, yes, no, a.bs * 2, a.max_len)
        log.append({"epoch": ep, "dev_acc": acc, "seconds": time.time() - t0})
        print(f"epoch {ep} AE dev accuracy {acc:.4f}", flush=True)
    model.save_pretrained(out); tok.save_pretrained(out)
    json.dump({"args": vars(a), "log": log, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9},
              open(out / "train_log.json", "w"), indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
