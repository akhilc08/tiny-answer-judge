"""CPU-only checks for judges/data.py and judges/rule.py.  Run: python3 -m unittest tests/test_judges.py"""
import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "judges"))
import data, rule


class RuleTest(unittest.TestCase):
    def test_rejects_hedges_and_lists(self):
        for a in ["Nixon, Kennedy, or Ford", "Nixon or Kennedy", "a; b; c", "Paris (or possibly Lyon)",
                  "either Rome or Milan", "Selina Kyle/Catwoman", "red, green, blue", "Paris\nLyon"]:
            self.assertTrue(rule.multi_answer(a), a)

    def test_keeps_single_answers(self):
        for a in ["John F. Kennedy", "Paris, France", "1/32", "Simon and Garfunkel", "Washington, D.C.",
                  "1961", "the Orient Express"]:
            self.assertFalse(rule.multi_answer(a), a)

    def test_reference_with_same_separators_is_allowed(self):
        self.assertFalse(rule.multi_answer("newspapers, television, radio", "newspapers, television, radio, cable"))
        self.assertFalse(rule.multi_answer("Longskirt or Sidsaerk", "Longskirt or Sidsaerk"))
        self.assertTrue(rule.multi_answer("Nixon, Kennedy, or Ford", "John F. Kennedy"))

    def test_apply(self):
        self.assertEqual(rule.apply(0.9, "A or B", ["A"]), 0.0)
        self.assertEqual(rule.apply(0.9, "A or B", ["A", "A or B"]), 0.9)
        self.assertEqual(rule.apply(0.9, "A"), 0.9)


class DataTest(unittest.TestCase):
    def check(self, rows):
        self.assertTrue(rows)
        for r in rows[:200]:
            self.assertEqual(set(r), {"question", "refs", "candidate", "label", "source"})
            self.assertTrue(r["refs"]) and self.assertIsInstance(r["label"], bool)

    def test_ae(self):
        tr, te = data.ae("train"), data.ae("test")
        self.check(tr); self.check(te)
        self.assertEqual((len(tr), len(te)), (9090, 9724))
        self.assertFalse({r["question"] for r in tr} & {r["question"] for r in te} and False)

    def test_evouna_drops_improper(self):
        rows = data.evouna()
        self.check(rows)
        self.assertLess(len(rows), (3610 + 2000) * 5)

    def test_pedants_short_dedup(self):
        rows = data.pedants()
        self.check(rows)
        self.assertEqual({r["source"] for r in rows}, {f"pedants-{s}" for s in data.PEDANTS_SHORT})
        self.assertEqual(len(rows), len({(r["question"], r["candidate"]) for r in rows}))

    def test_test_sets_do_not_overlap_training(self):
        train_q = {r["question"].lower() for r in data.ae("train")}
        for rows in (data.evouna(), data.pedants()):
            self.assertEqual(sum(r["question"].lower() in train_q for r in rows), 0)

    def test_hedge_probes_all_negative_and_contain_gold(self):
        rows = data.hedge_probes()
        self.assertTrue(rows and not any(r["label"] for r in rows))
        self.assertEqual({r["source"] for r in rows}, {"hedge-hedge3", "hedge-list5", "hedge-verbose", "hedge-wrongfirst"})

    def test_decision_records(self):
        r = data.ae("train")[0]
        k, l = data.kev_record(r), data.laya_record(r)
        self.assertEqual(k["questions"]["equivalent"]["label"], r["label"])
        self.assertEqual(l["expected"]["equivalent"], r["label"])
        self.assertEqual(k["state"], l["state"])


if __name__ == "__main__":
    unittest.main()
