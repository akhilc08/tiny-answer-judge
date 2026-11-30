"""Score one judge on the test sets and write runs/judges/<tag>.json.

  python judges/evaluate.py --judge lm:Qwen/Qwen3.5-0.8B@runs/judges/qwen35-0.8b --tag qwen35-0.8b
  python judges/evaluate.py --judge api:typesafe/jev-1.14@https://openrouter.ai/api/alpha/decisions --tag jev

Reports, per set: accuracy, balanced accuracy (EVOUNA and PEDANTS are mostly "correct"), AUROC, and, for the
hedging probes, the share accepted with and without the one-answer rule. "rule" reports how often the rule
rejects short answers people marked correct. Speed is items per second on the AE test set.
"""
import argparse, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data, rule
from backends import make_judge


def auroc(probs, labels):
    pos = [p for p, y in zip(probs, labels) if y]
    neg = [p for p, y in zip(probs, labels) if not y]
    if not pos or not neg:
        return None
    ranked = sorted([(p, 1) for p in pos] + [(p, 0) for p in neg])
    rank_sum, i = 0.0, 0
    while i < len(ranked):  # average ranks over ties
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        r = (i + j + 1) / 2
        rank_sum += r * sum(lab for _, lab in ranked[i:j])
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def metrics(probs, labels):
    pred = [p > 0.5 for p in probs]
    tp = sum(p and y for p, y in zip(pred, labels)); tn = sum(not p and not y for p, y in zip(pred, labels))
    npos = sum(labels); nneg = len(labels) - npos
    m = {"n": len(labels), "accuracy": (tp + tn) / len(labels), "auroc": auroc(probs, labels),
         "accept_equiv": tp / npos if npos else None, "accept_nonequiv": (nneg - tn) / nneg if nneg else None}
    m["balanced_accuracy"] = ((tp / npos) + (tn / nneg)) / 2 if npos and nneg else None
    return m


def by_source(rows, probs):
    groups = {}
    for r, p in zip(rows, probs):
        groups.setdefault(r["source"], []).append((p, r))
    return groups


def rule_cost():
    """Share of human-labelled correct answers the one-answer rule rejects (judge-independent)."""
    out = {}
    for name in ("ae", "evouna", "pedants", "rule"):
        correct = [r for r in data.SETS[name]() if r["label"]]
        short = [r for r in correct if len(r["candidate"].split()) <= 5]
        rej = lambda rs: sum(all(rule.multi_answer(r["candidate"], ref) for ref in r["refs"]) for r in rs) / max(1, len(rs))
        out[name] = {"all": rej(correct), "short": rej(short), "n_short": len(short)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--sets", default="ae,evouna,pedants,hedge,rule")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N rows per set (smoke tests)")
    ap.add_argument("--out", default=str(data.ROOT / "runs/judges"))
    a = ap.parse_args()
    judge = make_judge(a.judge)
    res = {"judge": a.judge, "tag": a.tag, "sets": {}, "rule_cost": rule_cost()}
    for name in a.sets.split(","):
        rows = data.SETS[name]()
        if a.limit:
            rows = rows[:a.limit]
        t0 = time.time()
        probs = judge.score(rows)
        dt = time.time() - t0
        labels = [r["label"] for r in rows]
        ruled = [rule.apply(p, r["candidate"], r["refs"]) for p, r in zip(probs, rows)]
        s = {"items_per_s": len(rows) / dt, "seconds": dt}
        if name == "hedge":
            s["by_template"] = {src: {"n": len(v), "accept": sum(p > .5 for p, _ in v) / len(v),
                                      "accept_with_rule": sum(rule.apply(p, r["candidate"], r["refs"]) > .5
                                                              for p, r in v) / len(v)}
                                for src, v in by_source(rows, probs).items()}
        elif name == "rule":
            s["n"] = len(rows); s["n_correct"] = sum(labels)
            s["judge"] = metrics(probs, labels); s["judge_with_rule"] = metrics(ruled, labels)
        else:
            s["all"] = metrics(probs, labels)
            s["all_with_rule"] = metrics(ruled, labels)
            short = [i for i, r in enumerate(rows) if len(r["candidate"].split()) <= 5]
            if short:
                s["short_answers"] = metrics([probs[i] for i in short], [labels[i] for i in short])
                s["short_answers_with_rule"] = metrics([ruled[i] for i in short], [labels[i] for i in short])
            s["by_source"] = {src: metrics([p for p, _ in v], [r["label"] for _, r in v])
                              for src, v in by_source(rows, probs).items()}
        res["sets"][name] = s
        line = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in (s.get("all") or {}).items()}
        print(f"[{a.tag}] {name}: {line or {k: s[k] for k in s if k not in ('judge', 'judge_with_rule')}}", flush=True)
        res.setdefault("raw", {})[name] = probs
    if hasattr(judge, "cost"):
        res["api_cost_usd"] = judge.cost
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / f"{a.tag}.json", "w"))
    print("wrote", out / f"{a.tag}.json")


if __name__ == "__main__":
    main()
