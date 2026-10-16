"""MLX log-likelihood helpers. Import mlxcap first (memory caps)."""
import mlxcap  # noqa: F401  (sets 18 GB / 2 GB caps)
import mlx.core as mx
import mlx.nn as nn


def cont_logprobs(model, tok, prefix: str, cont: str, max_prefix=1800):
    """Per-token log P(cont tokens | prefix). Returns a python list."""
    p = tok.encode(prefix)[-max_prefix:]
    c = tok.encode(cont, add_special_tokens=False)
    ids = mx.array([p + c])
    logits = model(ids[:, :-1]).astype(mx.float32)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    tgt = ids[:, 1:]
    tok_lp = mx.take_along_axis(lp, tgt[..., None], axis=-1)[0, :, 0]
    return tok_lp[len(p) - 1:].tolist()


def next_token_logprobs(model, tok, prompt_ids, cand_ids):
    """log P(next token = c) for each candidate id, given prompt token ids."""
    logits = model(mx.array([prompt_ids]))[0, -1].astype(mx.float32)
    lp = logits - mx.logsumexp(logits)
    return [lp[c].item() for c in cand_ids]
