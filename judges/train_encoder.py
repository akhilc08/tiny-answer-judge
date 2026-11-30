"""Full fine-tune of an encoder (DeBERTa-v3-large, ModernBERT-large) as a 2-class AE judge on Google AE train.

  python judges/train_encoder.py microsoft/deberta-v3-large runs/judges/deberta-v3-large --lr 1e-5
"""
import argparse, json, math, random, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import data
from backends import enc_pair, encoder_dtype


def batches(rows, tok, bs, max_len):
    for s in range(0, len(rows), bs):
        chunk = rows[s:s + bs]
        a, b = zip(*[enc_pair(r["question"], r["refs"][0], r["candidate"]) for r in chunk])
        enc = tok(list(a), list(b), return_tensors="pt", padding=True, truncation=True, max_length=max_len)
        yield enc, torch.tensor([int(r["label"]) for r in chunk])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("out")
    ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=16); ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    # fp32 master weights (recent transformers otherwise loads the checkpoint's reduced precision)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2, dtype=torch.float32).cuda()
    amp = encoder_dtype(a.model) == torch.bfloat16  # DeBERTa-v3 trains in plain fp32 (bf16 gives NaN)
    train, dev = data.ae("train"), data.ae("dev")
    dev_sample = random.Random(1).sample(dev, min(1000, len(dev)))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * math.ceil(len(train) / a.bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    log, t0, best = [], time.time(), -1.0
    for ep in range(a.epochs):
        model.train(); random.shuffle(train); run = []
        for i, (enc, y) in enumerate(batches(train, tok, a.bs, a.max_len)):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss = model(**enc.to("cuda"), labels=y.cuda()).loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {ep} step {i}")
            loss.backward(); run.append(loss.item())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            if (i + 1) % 100 == 0:
                print(f"ep {ep} step {i + 1} loss {sum(run[-100:]) / 100:.4f} {time.time() - t0:.0f}s", flush=True)
        model.eval(); correct = 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            for enc, y in batches(dev_sample, tok, 64, a.max_len):
                correct += (model(**enc.to("cuda")).logits.argmax(-1).cpu() == y).sum().item()
        acc = correct / len(dev_sample)
        log.append({"epoch": ep, "dev_acc": acc, "seconds": time.time() - t0})
        print(f"epoch {ep} AE dev accuracy {acc:.4f}", flush=True)
        if acc > best:  # keep the best epoch by AE dev (never by a test set)
            best = acc; model.save_pretrained(out); tok.save_pretrained(out)
    json.dump({"args": vars(a), "log": log, "best_dev_acc": best}, open(out / "train_log.json", "w"), indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
