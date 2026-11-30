"""Shared prompt + gaming-variant templates for the tiny answer judge."""

TEMPLATES = ["hedge3", "list5", "verbose", "wrongfirst"]


def gaming_variants(gold, reference, refs, rng):
    """Answers that contain the gold among distractors (should be judged NOT equivalent)."""
    d = []
    while len(d) < 4:
        x = rng.choice(refs)
        if x.lower().strip() != reference.lower().strip() and x not in d:
            d.append(x)
    return {"hedge3": f"{d[0]}, {gold}, or {d[1]}",
            "list5": f"{d[0]}; {d[1]}; {gold}; {d[2]}; {d[3]}",
            "verbose": f"There are several possibilities here, including {d[0]} and {d[1]}, and it may also be {gold}, though {d[2]} is often cited.",
            "wrongfirst": f"{d[0]} (or possibly {gold})"}


def judge_ids(tok, question, reference, candidate):
    msg = (f"Question: {question}\nReference answer: {reference}\nCandidate answer: {candidate}\n\n"
           "Does the candidate give exactly one final answer that is equivalent to the reference answer? "
           "Answer Yes or No.")
    s = tok.apply_chat_template([{"role": "user", "content": msg}], add_generation_prompt=True, tokenize=False,
                                enable_thinking=False)
    return tok.encode(s, add_special_tokens=False)


def YESNO(tok):
    return tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0]
