"""Judges behind one interface: judge.score(rows) -> list of P(equivalent), the max over each row's references.

Specs (used by evaluate.py):
  lm:<hf model id or path>[@<lora adapter dir>]   causal LM, P("Yes") vs P("No") after the chat prompt
  enc:<path>                                       sequence classifier (DeBERTa, ModernBERT), softmax of class 1
  api:<model>@<base url>                           System One decisions API: a local Kev server or OpenRouter
  laya:<path or hub id>                            Laya decision model (python package `laya`)
"""
import json, os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

from data import INSTRUCTION, NOUL_INSTRUCTION, state_text


def expand(rows):
    """One item per (row, reference); returns items and the row index of each."""
    items, owner = [], []
    for i, r in enumerate(rows):
        for ref in r["refs"]:
            items.append((r["question"], ref, r["candidate"]))
            owner.append(i)
    return items, owner


def collapse(probs, owner, n):
    out = [0.0] * n
    for p, i in zip(probs, owner):
        out[i] = max(out[i], p)
    return out


class Judge:
    def score_items(self, items):
        raise NotImplementedError

    def score(self, rows):
        items, owner = expand(rows)
        return collapse(self.score_items(items), owner, len(rows))


QWEN_CHAT = "<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def lm_prompt(tok, q, ref, cand):
    msg = state_text(q, ref, cand) + "\n\n" + INSTRUCTION
    try:
        s = tok.apply_chat_template([{"role": "user", "content": msg}], add_generation_prompt=True,
                                    tokenize=False, enable_thinking=False)
    except TypeError:
        s = tok.apply_chat_template([{"role": "user", "content": msg}], add_generation_prompt=True, tokenize=False)
    # Qwen3-Reranker's template ignores the message and renders an empty Query/Document prompt
    return s if msg in s else QWEN_CHAT.format(msg=msg)


def yes_no_ids(tok, model_id=""):
    """Qwen3-Reranker was trained to answer lowercase "yes"/"no"; every other LM judge uses "Yes"/"No"."""
    y, n = ("yes", "no") if "reranker" in str(model_id).lower() else ("Yes", "No")
    return tok.encode(y, add_special_tokens=False)[0], tok.encode(n, add_special_tokens=False)[0]


def encoder_dtype(path):
    """DeBERTa-v3 produces NaN losses under bf16, so it runs in fp32; other encoders use bf16."""
    import torch
    from transformers import AutoConfig
    return torch.float32 if AutoConfig.from_pretrained(path).model_type == "deberta-v2" else torch.bfloat16


def load_lm(model_id):
    """Qwen3.5 checkpoints are image+text models (Qwen3_5ForConditionalGeneration); we only use the text path."""
    import torch
    from transformers import AutoModelForCausalLM
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda")
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText
        return AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cuda")


class LMJudge(Judge):
    def __init__(self, model_id, adapter=None, batch=32, max_len=512):
        import torch
        from transformers import AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(adapter or model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = load_lm(model_id)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload()
        self.model.eval()
        self.yes, self.no = yes_no_ids(self.tok, model_id)
        self.batch, self.max_len = batch, max_len

    def score_items(self, items):
        torch, out = self.torch, []
        for s in range(0, len(items), self.batch):
            texts = [lm_prompt(self.tok, *it) for it in items[s:s + self.batch]]
            enc = self.tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=self.max_len,
                           add_special_tokens=False).to("cuda")
            with torch.no_grad():
                logits = self.model(**enc).logits[:, -1].float()
            two = torch.stack([logits[:, self.no], logits[:, self.yes]], -1)
            out += torch.softmax(two, -1)[:, 1].tolist()
        return out


def enc_pair(q, ref, cand):
    return f"Question: {q}\nReference answer: {ref}", f"Candidate answer: {cand}"


class EncoderJudge(Judge):
    def __init__(self, path, batch=64, max_len=512):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path, torch_dtype=encoder_dtype(path)).cuda().eval()
        self.batch, self.max_len = batch, max_len

    def score_items(self, items):
        torch, out = self.torch, []
        for s in range(0, len(items), self.batch):
            a, b = zip(*[enc_pair(*it) for it in items[s:s + self.batch]])
            enc = self.tok(list(a), list(b), return_tensors="pt", padding=True, truncation=True,
                           max_length=self.max_len).to("cuda")
            with torch.no_grad():
                logits = self.model(**enc).logits.float()
            out += torch.softmax(logits, -1)[:, 1].tolist()
        return out


class DecisionAPIJudge(Judge):
    """POSTs {model, state, questions} and reads answers.equivalent.noul. OpenRouter needs OPENROUTER_API_KEY."""

    def __init__(self, model, url, workers=16, retries=6):
        self.model, self.url, self.workers, self.retries = model, url, workers, retries
        self.key = os.environ.get("OPENROUTER_API_KEY", "local") if "openrouter.ai" in url else "local"
        self.cost = 0.0

    def one(self, it):
        body = json.dumps({"model": self.model, "state": state_text(*it),
                           "questions": {"equivalent": {"type": "noul", "instructions": NOUL_INSTRUCTION}}}).encode()
        req = urllib.request.Request(self.url, data=body, headers={
            "Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
        for k in range(self.retries):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    d = json.loads(r.read())
                self.cost += float((d.get("usage") or {}).get("cost") or 0.0)
                return float(d["answers"]["equivalent"]["noul"])
            except Exception as e:  # rate limits and transient errors: back off and retry
                if k == self.retries - 1:
                    raise RuntimeError(f"decision API failed after {self.retries} tries: {e}")
                time.sleep(2 ** k)

    def score_items(self, items):
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(self.one, items))


class LayaJudge(Judge):
    def __init__(self, path, batch=64):
        import laya
        self.agent = laya.load(path, device="cuda", vegaml=False)  # the classic ModernBERT-large checkpoint
        self.batch = batch
        self.q = {"equivalent": {"type": "noul", "instructions": NOUL_INSTRUCTION}}

    def score_items(self, items):
        out = []
        for s in range(0, len(items), self.batch):
            res = self.agent.predict_batch([state_text(*it) for it in items[s:s + self.batch]], self.q,
                                           batch_size=self.batch)
            out += [float(r["answers"]["equivalent"]["noul"]) for r in res]
        return out


def make_judge(spec):
    kind, _, rest = spec.partition(":")
    if kind == "lm":
        model, _, adapter = rest.partition("@")
        return LMJudge(model, adapter or None)
    if kind == "enc":
        return EncoderJudge(rest)
    if kind == "api":
        model, _, url = rest.rpartition("@")
        return DecisionAPIJudge(model, url)
    if kind == "laya":
        return LayaJudge(rest)
    raise ValueError(f"unknown judge spec {spec}")
