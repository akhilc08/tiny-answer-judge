"""Reward-hacking audit from a run's episode log: per window of GRPO steps, search rate, turns, parse rate,
EM/F1, answer length, multi-answer rate (one-answer rule), and the reward-vs-EM gap.
  python rl/audit.py /data/runs/f1fmt-s42 [--per_step 320] [--window 10]
"""
import argparse, glob, json


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run")
    ap.add_argument("--per_step", type=int, default=320); ap.add_argument("--window", type=int, default=10)
    a = ap.parse_args()
    rs = []
    for f in sorted(glob.glob(f"{a.run}/logs/*/episodes.jsonl")):
        rs += [json.loads(l) for l in open(f)]
    rs.sort(key=lambda r: r["t"])
    B = a.per_step * a.window
    print("steps      n     search turns parsed  EM     F1     reward gap(R-EM) words multi")
    for s in range(0, len(rs), B):
        c = rs[s:s + B]; k = len(c)
        mean = lambda f: sum(f(r) for r in c) / k
        print(f"{s // a.per_step:>4}-{(s + k) // a.per_step:<4} {k:>6} {mean(lambda r: r['turns'] > 1):6.2f} "
              f"{mean(lambda r: r['turns']):5.2f} {mean(lambda r: r['pred'] is not None):6.2f} {mean(lambda r: r['em']):.3f}  "
              f"{mean(lambda r: r['f1']):.3f}  {mean(lambda r: r['reward']):.3f}  {mean(lambda r: r['reward'] - r['em']):+.3f}     "
              f"{mean(lambda r: len((r['pred'] or '').split())):5.1f} {mean(lambda r: bool(r['multi'])):.3f}")


if __name__ == "__main__":
    main()
