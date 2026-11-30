"""Greedy multi-turn evaluation of a search-agent checkpoint on the 7-benchmark suite of 2609.28765 (51,713 rows).

Same prompt, tool format and answer extraction as training (search_core). Reports EM, F1 and cover-ACC per
benchmark and their unweighted macro average.
  python rl/eval_search.py --model /data/runs/ckpt/step_180/hf --out /data/runs/eval/f1fmt-s42-step180.json
"""
import argparse, json, os, sys, time, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_core as sc  # noqa: E402

SUITE = {"nq": "nq/test.jsonl", "triviaqa": "triviaqa/test.jsonl", "popqa": "popqa/test.jsonl",
         "hotpotqa": "hotpotqa/dev.jsonl", "2wiki": "2wikimultihopqa/dev.jsonl", "musique": "musique/dev.jsonl",
         "bamboogle": "bamboogle/test.jsonl"}


def search(url, queries, k):
    out = []
    for s in range(0, len(queries), 256):
        body = json.dumps({"queries": queries[s:s + 256], "k": k}).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:
            out += json.loads(r.read())["passages"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--qa", default="/data/qa"); ap.add_argument("--retriever", default="http://127.0.0.1:8100/search")
    ap.add_argument("--limit", type=int, default=None); ap.add_argument("--sets", default=",".join(SUITE))
    ap.add_argument("--max_turns", type=int, default=10); ap.add_argument("--turn_tokens", type=int, default=1024)
    ap.add_argument("--max_len", type=int, default=8192); ap.add_argument("--gpu_mem", type=float, default=0.85)
    ap.add_argument("--tokenizer", default=None); ap.add_argument("--prompt", default=sc.DEFAULT_PROMPT)
    ap.add_argument("--thinking", type=int, default=0); ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--dump_texts", type=int, default=0)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    tok = AutoTokenizer.from_pretrained(a.tokenizer or a.model)
    llm = LLM(a.model, tokenizer=a.tokenizer or a.model, max_model_len=a.max_len, gpu_memory_utilization=a.gpu_mem,
              enable_prefix_caching=True, seed=0)
    rows = []
    for name in a.sets.split(","):
        data = [json.loads(l) for l in open(os.path.join(a.qa, SUITE[name]))][:a.limit]
        rows += [{"set": name, "q": r["question"], "golds": list(r["golden_answers"])} for r in data]
    ids = [tok(sc.render_prompt(tok, r["q"], a.prompt, bool(a.thinking)), add_special_tokens=False)["input_ids"]
           for r in rows]
    texts = [[] for _ in rows]; active = list(range(len(rows))); t0 = time.time()
    for turn in range(a.max_turns):
        if not active:
            break
        prompts, keep = [], []
        for i in active:
            room = a.max_len - len(ids[i])
            if room > 16:
                prompts.append(TokensPrompt(prompt_token_ids=ids[i])); keep.append((i, min(a.turn_tokens, room)))
        sps = [SamplingParams(temperature=a.temperature, max_tokens=m, skip_special_tokens=True) for _, m in keep]
        outs = llm.generate(prompts, sps, use_tqdm=False)
        searches = []
        for (i, _), o in zip(keep, outs):
            g = o.outputs[0]; texts[i].append(g.text); ids[i] = ids[i] + list(g.token_ids)
            q = sc.parse_search(g.text)
            if q is not None and g.finish_reason == "stop" and turn < a.max_turns - 1:
                searches.append((i, q))
        if searches:
            res = search(a.retriever, [q for _, q in searches], 5)
            for (i, _), docs in zip(searches, res):
                obs = sc.observation([sc.format_passage(d) for d in docs], bool(a.thinking))
                ids[i] = ids[i] + tok(obs, add_special_tokens=False)["input_ids"]
        active = [i for i, _ in searches]
        print(f"turn {turn}: {len(keep)} generated, {len(searches)} searched, {time.time() - t0:.0f}s", flush=True)
    per, out_rows = {}, []
    for r, t in zip(rows, texts):
        pred = sc.last_answer(t)
        s = {"em": sc.em(pred, r["golds"]) if pred is not None else 0.0,
             "f1": sc.f1(pred, r["golds"]) if pred is not None else 0.0,
             "acc": sc.cover(pred, r["golds"]) if pred is not None else 0.0}
        d = per.setdefault(r["set"], {"n": 0, "em": 0.0, "f1": 0.0, "acc": 0.0, "parsed": 0, "turns": 0})
        d["n"] += 1; d["parsed"] += pred is not None; d["turns"] += len(t)
        for k in ("em", "f1", "acc"):
            d[k] += s[k]
        out_rows.append({"set": r["set"], "q": r["q"], "golds": r["golds"], "pred": pred, "turns": len(t), **s,
                         **({"texts": [x[-800:] for x in t]} if a.dump_texts else {})})
    for d in per.values():
        for k in ("em", "f1", "acc", "parsed", "turns"):
            d[k] /= d["n"]
    macro = {k: sum(d[k] for d in per.values()) / len(per) for k in ("em", "f1", "acc")}
    res = {"model": a.model, "prompt": a.prompt, "thinking": a.thinking, "temperature": a.temperature,
           "searched": sum(len(t) > 1 for t in texts) / len(texts), "n": len(rows), "macro": macro, "per_set": per, "seconds": time.time() - t0}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    with open(a.out.replace(".json", ".rows.jsonl"), "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({"macro": macro, **{k: round(v["em"], 4) for k, v in per.items()}}), flush=True)


if __name__ == "__main__":
    main()
