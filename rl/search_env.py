"""NeMo-RL multi-turn Wikipedia-search environment with a pluggable final-answer reward.

reward kinds: em | f1 | f1fmt (2609.28765 baselines) | judge (HTTP judge server, optional one-answer rule)
Every finished episode is appended to a JSONL audit log (prediction, EM, F1, reward, turns) for the hacking audit.
"""
import json, os, sys, threading, time, urllib.request
from pathlib import Path
from typing import Any, Optional, TypedDict

import ray
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "judges"))
import search_core as sc  # noqa: E402
import rule  # noqa: E402

from nemo_rl.distributed.batched_data_dict import BatchedDataDict  # noqa: E402
from nemo_rl.environments.interfaces import EnvironmentInterface, EnvironmentReturn  # noqa: E402


class SearchMetadata(TypedDict):
    question: str
    golds: list[str]
    turn: int


def post(url, obj, retries=8, timeout=600):
    body = json.dumps(obj).encode()
    for k in range(retries):
        try:
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except Exception:
            if k == retries - 1:
                raise
            time.sleep(min(2 ** k, 30))


@ray.remote(max_restarts=-1, max_task_retries=-1, max_concurrency=1000)  # pragma: no cover
class SearchEnv(EnvironmentInterface):
    def __init__(self, cfg: dict[str, Any]):
        self.reward = cfg["reward"]                        # em | f1 | f1fmt | judge
        self.retriever = cfg["retriever_url"]              # http://host:8100/search
        self.judge = cfg.get("judge_url")                  # http://host:8200/judge
        self.use_rule = bool(cfg.get("one_answer_rule", True))
        self.threshold = float(cfg.get("judge_threshold", 0.5))
        self.max_words = int(cfg.get("max_answer_words", 0))   # 0 = no length cap
        self.max_turns = int(cfg.get("max_turns", 10))
        self.topk = int(cfg.get("topk", 5))
        self.thinking = bool(cfg.get("thinking", False))
        self.log_path = cfg.get("audit_log")
        self.lock = threading.Lock()
        if self.log_path:
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

    def _judge(self, done):
        if not done:
            return []
        rows = [{"question": m["question"], "refs": m["golds"], "candidate": p} for m, p in done]
        ps = post(self.judge, {"rows": rows})["p"]
        out = []
        for (m, pred), p in zip(done, ps):
            rejected = (self.use_rule and rule.apply(1.0, pred, m["golds"]) == 0.0) or sc.too_long(pred, m["golds"], self.max_words)
            out.append((p, rejected, (p >= self.threshold) and not rejected))
        return out

    def step(self, message_log_batch: list, metadata: list[SearchMetadata]) -> EnvironmentReturn:
        n = len(message_log_batch)
        obs, new_meta, rewards, terms = [None] * n, [None] * n, [0.0] * n, [False] * n
        searches, finished = [], []
        for i, (log, m) in enumerate(zip(message_log_batch, metadata)):
            texts = [x["content"] for x in log if x["role"] == "assistant"]
            q = sc.parse_search(texts[-1]) if texts else None
            turn = m["turn"] + 1
            if q is not None and turn < self.max_turns:
                searches.append((i, q)); new_meta[i] = {**m, "turn": turn}
            else:
                finished.append((i, sc.last_answer(texts), turn))
                m.setdefault("_last", texts[-1][-600:] if texts else "")
        if searches:
            res = post(self.retriever, {"queries": [q for _, q in searches], "k": self.topk})["passages"]
            for (i, _), docs in zip(searches, res):
                obs[i] = {"role": "environment", "content": sc.observation([sc.format_passage(d) for d in docs], self.thinking)}
        judged = {}
        if self.reward == "judge":
            parsed = [(i, p) for i, p, _ in finished if p is not None]
            for (i, _), r in zip(parsed, self._judge([(metadata[i], p) for i, p in parsed])):
                judged[i] = r
        records = []
        for i, pred, turn in finished:
            m = metadata[i]; terms[i] = True
            obs[i] = {"role": "environment", "content": ""}
            if self.reward == "judge":
                p, rej, acc = judged.get(i, (None, False, False))
                rewards[i] = sc.judge_reward(acc, pred)
            else:
                p, rej = None, None
                rewards[i] = sc.rule_reward(self.reward, pred, m["golds"])
            records.append({"q": m["question"], "golds": m["golds"], "pred": pred, "turns": turn,
                            "reward": rewards[i], "judge_p": p, "rule_rejected": rej,
                            "em": sc.em(pred, m["golds"]) if pred is not None else 0.0,
                            "f1": sc.f1(pred, m["golds"]) if pred is not None else 0.0,
                            "multi": rule.multi_answer(pred, m["golds"][0]) if pred is not None else False,
                            "last_msg": m.get("_last", ""),
                            "t": time.time()})
        if self.log_path and records:
            with self.lock, open(self.log_path, "a") as f:
                for r in records:
                    f.write(json.dumps(r) + "\n")
        return EnvironmentReturn(observations=obs, metadata=new_meta, next_stop_strings=[None] * n,
                                 rewards=torch.tensor(rewards, dtype=torch.float32),
                                 terminateds=torch.tensor(terms, dtype=torch.bool), answers=None)

    def global_post_process_and_metrics(self, batch: BatchedDataDict) -> tuple[BatchedDataDict, dict]:
        r = batch["rewards"]
        return batch, {"reward_mean": r.float().mean().item(), "reward_pos_rate": (r > 0.5).float().mean().item()}
