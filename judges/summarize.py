"""Print a markdown table of every runs/judges/<tag>.json (python3 judges/summarize.py [dir]). No dependencies."""
import json, sys
from pathlib import Path

d = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "runs/judges")


def pct(x):
    return "–" if x is None else f"{100 * x:.1f}"


def get(res, *path):
    for k in path:
        if not isinstance(res, dict) or k not in res:
            return None
        res = res[k]
    return res


rows = []
for f in sorted(d.glob("*.json")):
    r = json.load(open(f))
    if "sets" not in r:
        continue
    hedge = get(r, "sets", "hedge", "by_template") or {}
    h = [v["accept"] for v in hedge.values()]
    hr = [v["accept_with_rule"] for v in hedge.values()]
    rows.append([r["tag"],
                 pct(get(r, "sets", "ae", "all", "accuracy")),
                 pct(get(r, "sets", "evouna", "all", "balanced_accuracy")),
                 pct(get(r, "sets", "evouna", "short_answers", "balanced_accuracy")),
                 pct(get(r, "sets", "pedants", "all", "balanced_accuracy")),
                 pct(get(r, "sets", "pedants", "short_answers", "balanced_accuracy")),
                 pct(sum(h) / len(h)) if h else "–", pct(max(h)) if h else "–",
                 pct(sum(hr) / len(hr)) if hr else "–",
                 f"{get(r, 'sets', 'ae', 'items_per_s'):.0f}" if get(r, "sets", "ae", "items_per_s") else "–"])
head = ["judge", "AE acc", "EVOUNA bal", "EVOUNA short bal", "PEDANTS bal", "PEDANTS short bal",
        "hedge accept avg", "hedge accept worst", "hedge accept + rule", "items/s (AE)"]
print("| " + " | ".join(head) + " |")
print("|" + "---|" * len(head))
for row in rows:
    print("| " + " | ".join(row) + " |")
