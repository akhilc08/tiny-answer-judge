"""Write Google AE train as Kev and Laya training files (same state text and question for both).

  python judges/export_decisions.py runs/judges/decision_data
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
train = data.ae("train")
with open(out / "kev_train.jsonl", "w") as f:
    for r in train:
        f.write(json.dumps(data.kev_record(r)) + "\n")
with open(out / "laya_train.jsonl", "w") as f:
    for r in train:
        f.write(json.dumps(data.laya_record(r)) + "\n")
print(len(train), "rows ->", out)
