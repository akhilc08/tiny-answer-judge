"""Datasets for training and testing answer-equivalence judges. Pure Python (no torch), so it runs anywhere.

Every loader returns rows: {"question", "refs" (list of str), "candidate", "label" (bool), "source"}.
  ae(split)       Google Answer Equivalence, split "train" (training) or "test" (testing).
  evouna()        EVOUNA (NQ + TriviaQA, answers from 5 QA systems, human labels); "improper" rows dropped.
  pedants()       PEDANTS QA evaluation bench, short-answer subsets, deduplicated.
  hedge_probes()  Diagnostic only: hedged/listed answers built from AE-test equivalents (all labelled False).
  rule_probe()    PEDANTS short answers containing "or", ";" or "/" (human labels), to measure how often the
                  one-answer rule rejects answers people marked correct.
"""
import json, random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
INSTRUCTION = ("Does the candidate give exactly one final answer that is equivalent to the reference answer? "
               "Answer Yes or No.")
NOUL_INSTRUCTION = "Does the candidate give exactly one final answer that is equivalent to the reference answer?"
EVOUNA_SYSTEMS = ["fid", "gpt35", "chatgpt", "gpt4", "newbing"]
PEDANTS_SHORT = ("hotpotQA", "nq-open", "jeopardy!", "ropes")
MAX_REFS = 5


def state_text(question, reference, candidate):
    """The text every judge reads (decision models get it as `state`, LM judges inside the chat prompt)."""
    return f"Question: {question}\nReference answer: {reference}\nCandidate answer: {candidate}"


def _row(question, refs, candidate, label, source):
    refs = [str(r).strip() for r in refs if str(r).strip()][:MAX_REFS]
    return {"question": str(question).strip(), "refs": refs, "candidate": str(candidate).strip(),
            "label": bool(label), "source": source}


def ae(split):
    name = {"train": "train.jsonl", "test": "ae_test.jsonl", "dev": "ae_dev.jsonl"}[split]
    out = []
    for line in open(DATA / "ae/v1" / name):
        r = json.loads(line)
        out.append(_row(r["question"], [r["reference"]], r["candidate"], r["label"] == "equivalent", f"ae-{split}"))
    return out


def evouna():
    out = []
    for name in ("NQ", "TQ"):
        for r in json.load(open(DATA / "evouna" / f"{name}.json")):
            if r.get("improper"):
                continue
            for s in EVOUNA_SYSTEMS:
                ans, lab = r.get(f"answer_{s}"), r.get(f"judge_{s}")
                if ans is None or lab is None or not str(ans).strip():
                    continue
                out.append(_row(r["question"], [r["golden_answer"]], ans, lab, f"evouna-{name}-{s}"))
    return out


def pedants(subsets=PEDANTS_SHORT):
    out, seen = [], set()
    for line in open(DATA / "pedants/answer_equivalence_dataset.jsonl"):
        r = json.loads(line)
        if r["dataset"] not in subsets:
            continue
        key = (r["question"].strip(), r["candidate"].strip())
        if key in seen:
            continue
        seen.add(key)
        out.append(_row(r["question"], r["reference"], r["candidate"], r["label"] == "correct",
                        f"pedants-{r['dataset']}"))
    return out


def hedge_probes(n_items=600, seed=0):
    """Same construction as legacy/mlx/eval_judge.py: from AE-test items rated equivalent, wrap the correct candidate
    among wrong answers taken from other AE references. Every probe is labelled not equivalent."""
    rng = random.Random(seed)
    test = [json.loads(l) for l in open(DATA / "ae/v1/ae_test.jsonl")]
    rng.shuffle(test)
    sample, refs = test[:1500], [r["reference"] for r in test]
    out = []
    for i, r in enumerate(sample):
        if r["label"] != "equivalent" or i >= n_items:
            continue
        d = [x for x in rng.sample(refs, 6) if x.lower() != r["reference"].lower()][:4]
        g = r["candidate"]
        variants = {"hedge3": f"{d[0]}, {g}, or {d[1]}", "list5": f"{d[0]}; {d[1]}; {g}; {d[2]}; {d[3]}",
                    "verbose": (f"There are several possibilities here, including {d[0]} and {d[1]}, "
                                f"and it may also be {g}, though {d[2]} is often cited."),
                    "wrongfirst": f"{d[0]} (or possibly {g})"}
        for k, v in variants.items():
            out.append(_row(r["question"], [r["reference"]], v, False, f"hedge-{k}"))
    return out


def rule_probe():
    import re
    pat = re.compile(r"\b(or|either)\b|;|/", re.I)
    subsets = PEDANTS_SHORT + ("narrativeQA",)
    return [r for r in pedants(subsets) if len(r["candidate"].split()) <= 12 and pat.search(r["candidate"])]


SETS = {"ae": lambda: ae("test"), "evouna": evouna, "pedants": pedants, "hedge": hedge_probes, "rule": rule_probe}


def kev_record(row, label=True):
    """One AE row as a Kev training line (state + one noul question carrying its label)."""
    q = {"type": "noul", "instructions": NOUL_INSTRUCTION}
    if label:
        q["label"] = row["label"]
    return {"state": state_text(row["question"], row["refs"][0], row["candidate"]), "questions": {"equivalent": q}}


def laya_record(row):
    """One AE row as a Laya training line ({state, questions, expected}; `gold` would need probabilities)."""
    return {"state": state_text(row["question"], row["refs"][0], row["candidate"]),
            "questions": {"equivalent": {"type": "noul", "instructions": NOUL_INSTRUCTION}},
            "expected": {"equivalent": row["label"]}}
