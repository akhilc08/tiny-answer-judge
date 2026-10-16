"""EM / token-F1 baselines on AE test (per rating, threshold for F1 tuned on dev)."""
import json, re, string, collections
def norm(s):
    s = s.lower(); s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s); return " ".join(s.split())
def f1(a, b):
    a, b = norm(a).split(), norm(b).split()
    c = sum((collections.Counter(a) & collections.Counter(b)).values())
    if c == 0: return 0.0
    p, r = c / len(a), c / len(b); return 2 * p * r / (p + r)
def load(f): return [json.loads(l) for l in open(f)]
dev, test = load("data/ae/v1/ae_dev.jsonl"), load("data/ae/v1/ae_test.jsonl")
y = lambda rows: [r["label"] == "equivalent" for r in rows]
acc = lambda p, t: sum(a == b for a, b in zip(p, t)) / len(t)
em = [norm(r["candidate"]) == norm(r["reference"]) for r in test]
fd = [f1(r["candidate"], r["reference"]) for r in dev]; ft = [f1(r["candidate"], r["reference"]) for r in test]
thr = max([i / 50 for i in range(51)], key=lambda t: acc([x >= t for x in fd], y(dev)))
print(f"EM acc {acc(em, y(test)):.3f}  F1>={thr:.2f} acc {acc([x >= thr for x in ft], y(test)):.3f}  n={len(test)}")
