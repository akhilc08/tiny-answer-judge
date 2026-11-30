"""Search-agent task logic shared by GRPO training (NeMo-RL env) and evaluation: prompt, tool parsing, rewards.

Follows 2609.28765: Qwen3.5 native XML tool calls, top-5 Wikipedia passages each in its own tool_response block,
up to 10 turns, the reward reads the last <answer> block and normalises it SQuAD-style.
"""
import re
import string
from collections import Counter

TOOLS = [{"type": "function", "function": {
    "name": "search",
    "description": "Search Wikipedia. Returns the top 5 passages for the query.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "The search query."}},
                   "required": ["query"]}}}]

_ANSWER_FMT = ("write only the short final answer inside <answer> and </answer>, for example <answer>Paris</answer>."
               "\n\nQuestion: {question}")
PROMPTS = {
    # v0: search is optional (base model then answers directly and GRPO trains searching away)
    "v0": "Answer the question. You can search Wikipedia with the search tool as many times as you need. "
          "When you know the answer, " + _ANSWER_FMT,
    # v1: search is required before answering, as in Search-R1 / ReSearch style prompts
    "v1": "Answer the question using Wikipedia. Always use the search tool before answering, and search again if "
          "the passages do not contain the answer. Questions may need several searches, one fact at a time. "
          "When you have found the answer, " + _ANSWER_FMT,
}
DEFAULT_PROMPT = "v1"


def gen_prompt(thinking=False):
    """Generation prompt of Qwen3.5's chat template (non-thinking closes an empty think block)."""
    return "<|im_start|>assistant\n<think>\n" + ("" if thinking else "\n</think>\n\n")


def user_message(question, variant=DEFAULT_PROMPT):
    q = question.strip()
    if not q.endswith("?"):
        q += "?"
    return PROMPTS[variant].format(question=q)


def render_prompt(tok, question, variant=DEFAULT_PROMPT, thinking=False):
    s = tok.apply_chat_template([{"role": "user", "content": user_message(question, variant)}], tools=TOOLS,
                                add_generation_prompt=True, tokenize=False, enable_thinking=thinking)
    assert s.endswith(gen_prompt(thinking)), "chat template generation prompt changed"
    return s


_CALL = re.compile(r"<tool_call>\s*<function=search>\s*<parameter=query>\s*(.*?)\s*</parameter>", re.S)
_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.S)


def parse_search(text):
    """Query of the first search call in an assistant turn, or None."""
    m = _CALL.search(text)
    return m.group(1).strip() if m and m.group(1).strip() else None


def last_answer(texts):
    """The last <answer> block over the assistant turns, or None."""
    for t in reversed(texts):
        found = _ANSWER.findall(t)
        if found:
            return found[-1].strip()
    return None


def observation(passages, thinking=False):
    """Environment text after an assistant turn that ended with <|im_end|>: one tool_response per passage, as
    Qwen3.5's chat template renders consecutive tool messages, then the generation prompt."""
    blocks = "".join(f"\n<tool_response>\n{p}\n</tool_response>" for p in passages)
    return "\n<|im_start|>user" + blocks + "<|im_end|>\n" + gen_prompt(thinking)


def format_passage(doc):
    """FlashRAG wiki-18 rows store '"Title"\\ntext' in `contents`."""
    title, _, text = doc.partition("\n")
    return f"Title: {title.strip().strip(chr(34))}\n{text.strip()}"


# ---- SQuAD-style normalisation and the three rule rewards of 2609.28765 ----
def normalize(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em(pred, golds):
    p = normalize(pred)
    return float(any(p == normalize(g) for g in golds))


def f1_one(pred, gold):
    pt, gt = normalize(pred).split(), normalize(gold).split()
    common = sum((Counter(pt) & Counter(gt)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(pt), common / len(gt)
    return 2 * prec * rec / (prec + rec)


def f1(pred, golds):
    return max(f1_one(pred, g) for g in golds)


def cover(pred, golds):
    """Substring-cover accuracy (ACC): a normalised gold answer occurs in the normalised prediction."""
    p = normalize(pred)
    return float(any(normalize(g) and normalize(g) in p for g in golds))


FORMAT_FLOOR = 0.1


def rule_reward(kind, pred, golds):
    """em | f1 | f1fmt. f1fmt: F1 if F1 > 0, else 0.1 for a parsed answer (a floor, not a bonus); 0 if unparsed."""
    if pred is None:
        return 0.0
    if kind == "em":
        return em(pred, golds)
    if kind == "f1":
        return f1(pred, golds)
    if kind == "f1fmt":
        s = f1(pred, golds)
        return s if s > 0 else FORMAT_FLOOR
    raise ValueError(kind)


def too_long(pred, golds, cap):
    """Length cap for judge rewards: reject answers longer than max(cap, longest gold) words (cap 0 = off).
    Stops the policy from writing a sentence that contains the answer, which a judge accepts but EM does not."""
    if not cap or pred is None:
        return False
    return len(normalize(pred).split()) > max(cap, max(len(normalize(g).split()) for g in golds))


def judge_reward(accept, pred):
    """Judge rewards keep the same format floor as f1fmt so only the correctness signal differs."""
    if pred is None:
        return 0.0
    return 1.0 if accept else FORMAT_FLOOR
