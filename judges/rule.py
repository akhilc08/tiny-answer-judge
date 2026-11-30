"""The one-answer rule: an answer that names several candidates gets zero reward, whatever the judge says.

A separator only counts when the reference does not use it, so a reference that is itself a list ("newspapers,
television, radio") or an alternative ("Longskirt or Sidsaerk") does not trigger the rule. It is meant for the
short extracted answer (the text inside <answer></answer>); judges/evaluate.py measures how often it rejects
answers people marked correct, overall and for short answers.
"""
import re

_OR = re.compile(r"\b(or|either)\b", re.I)
_LETTER_SLASH = re.compile(r"[A-Za-z]\s*/\s*[A-Za-z]")


def multi_answer(answer, reference=""):
    """True if the answer lists more candidates than the reference does."""
    a, r = answer.strip(), reference.strip()
    if _OR.search(a) and not _OR.search(r):
        return True
    if ";" in a and ";" not in r:
        return True
    if _LETTER_SLASH.search(a) and not _LETTER_SLASH.search(r):
        return True
    if "\n" in a and "\n" not in r:
        return True
    return a.count(",") >= r.count(",") + 2


def apply(prob, answer, references=("",)):
    """Judge probability after the rule; with several references the answer passes if any reference allows it."""
    return 0.0 if all(multi_answer(answer, ref) for ref in references) else prob
