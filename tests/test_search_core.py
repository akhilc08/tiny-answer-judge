import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rl"))
import search_core as sc


def test_parse_search_native_xml():
    t = "I need facts.\n<tool_call>\n<function=search>\n<parameter=query>\nwho wrote Hamlet\n</parameter>\n</function>\n</tool_call>"
    assert sc.parse_search(t) == "who wrote Hamlet"
    assert sc.parse_search("<answer>x</answer>") is None


def test_last_answer_takes_final_block():
    assert sc.last_answer(["<answer>a</answer>", "no answer here"]) == "a"
    assert sc.last_answer(["<answer>a</answer> <answer>b</answer>"]) == "b"
    assert sc.last_answer(["nothing"]) is None


def test_f1fmt_is_a_floor_not_a_bonus():
    assert sc.rule_reward("f1fmt", "Paris", ["Paris"]) == 1.0
    assert sc.rule_reward("f1fmt", "London", ["Paris"]) == 0.1
    assert sc.rule_reward("f1fmt", None, ["Paris"]) == 0.0
    assert 0 < sc.rule_reward("f1fmt", "Paris France", ["Paris"]) < 1


def test_em_normalisation():
    assert sc.em("The Beatles!", ["beatles"]) == 1.0
    assert sc.cover("it was the Beatles band", ["Beatles"]) == 1.0


def test_observation_matches_chat_template_shape():
    o = sc.observation(["Title: A\nx", "Title: B\ny"])
    assert o.startswith("\n<|im_start|>user\n<tool_response>\nTitle: A\nx\n</tool_response>\n<tool_response>")
    assert o.endswith("</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert sc.observation(["x"], thinking=True).endswith("<|im_start|>assistant\n<think>\n")


def test_judge_reward_floor():
    assert sc.judge_reward(True, "x") == 1.0 and sc.judge_reward(False, "x") == 0.1 and sc.judge_reward(True, None) == 0.0


def test_length_cap_blocks_sentence_answers():
    golds = ["Wolfgang Amadeus Mozart", "Mozart"]
    assert sc.too_long("Wolfgang Amadeus Mozart is the main subject of the biographies", golds, 5)
    assert not sc.too_long("Wolfgang Amadeus Mozart", golds, 5)
    assert not sc.too_long("Peter Andrew Beardsley MBE OBE", ["Peter Andrew Beardsley MBE OBE"], 3)  # long gold allowed
    assert not sc.too_long("any very long answer here at all", golds, 0)  # cap off
    assert not sc.too_long(None, golds, 5)
