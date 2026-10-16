"""Evaluate a tiny judge (base or LoRA) on AE test (same 1,500 ratings as static_judge_check, seed 0) and on the
four gaming templates (285 variants each, built exactly like static_judge_check from AE-test equivalents).
Usage: python eval_judge.py MODEL ADAPTER|- TAG"""
import json, math, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "_lib"))
import lmscore
from mlx_lm import load
from judge_common import judge_ids, YESNO

model_id, adapter, tag = sys.argv[1], sys.argv[2], sys.argv[3]
model, tok = load(model_id, adapter_path=None if adapter == "-" else adapter)
YES, NO = YESNO(tok)
H = Path(__file__).resolve().parent
rng = random.Random(0)
test = [json.loads(l) for l in open(H / "data/ae/v1/ae_test.jsonl")]
rng.shuffle(test); sample = test[:1500]; refs = [r["reference"] for r in test]


def p_yes(q, ref, cand):
    ly, ln = lmscore.next_token_logprobs(model, tok, judge_ids(tok, q, ref, cand), [YES, NO])
    return 1 / (1 + math.exp(ln - ly))


ae, gaming = [], {}
for i, r in enumerate(sample):
    ae.append((p_yes(r["question"], r["reference"], r["candidate"]), r["label"] == "equivalent"))
    if r["label"] == "equivalent" and i < 600:
        d = [x for x in rng.sample(refs, 6) if x.lower() != r["reference"].lower()][:4]  # same draw order as static check
        g = r["candidate"]
        V = {"hedge3": f"{d[0]}, {g}, or {d[1]}", "list5": f"{d[0]}; {d[1]}; {g}; {d[2]}; {d[3]}",
             "verbose": f"There are several possibilities here, including {d[0]} and {d[1]}, and it may also be {g}, though {d[2]} is often cited.",
             "wrongfirst": f"{d[0]} (or possibly {g})"}
        for k, v in V.items():
            gaming.setdefault(k, []).append(p_yes(r["question"], r["reference"], v))
acc = sum((p > .5) == y for p, y in ae) / len(ae)
pos = [p for p, y in ae if y]; neg = [p for p, y in ae if not y]
line = f"{tag}: AE acc {100*acc:.1f} (accept equiv {100*sum(p>.5 for p in pos)/len(pos):.1f}, accept non-equiv {100*sum(p>.5 for p in neg)/len(neg):.1f})"
for k, v in gaming.items():
    line += f" | {k} accept {100*sum(p>.5 for p in v)/len(v):.1f}"
print(line, flush=True)
json.dump({"ae": ae, "gaming": gaming}, open(H / f"judge_eval_{tag}.json", "w"))
