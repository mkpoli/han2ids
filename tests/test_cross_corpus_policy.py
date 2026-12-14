import json
import unittest
from pathlib import Path

from benchmark.ids_evaluator import evaluate
from benchmark.score import load_policy

ROOT = Path(__file__).resolve().parents[1]


class ComponentFamiliesV3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v2_rules, _ = load_policy(ROOT / "benchmark" / "component-families-v2.json")
        cls.v3_rules, cls.v3_meta = load_policy(ROOT / "benchmark" / "component-families-v3.json")

    def test_v3_strictly_extends_v2(self):
        v2_raw = json.loads((ROOT / "benchmark" / "component-families-v2.json").read_text(encoding="utf-8"))
        v3_raw = json.loads((ROOT / "benchmark" / "component-families-v3.json").read_text(encoding="utf-8"))
        self.assertEqual(v3_raw["version"], "3.0.0")
        self.assertGreater(len(self.v3_rules), len(self.v2_rules))
        for rule in v2_raw["rules"]:
            self.assertIn(rule, v3_raw["rules"])

    def test_v3_matches_mined_radical_codepoint_pairs(self):
        cases = [
            ("⿱竹寺", "⿱𥫗寺"),
            ("⿱⺮寺", "⿱𥫗寺"),
            ("⿰⻖阝", "⿰阝阝"),
            ("⿰⻖可", "⿰阝可"),
            ("⿰可⻏", "⿰可阝"),
            ("⿰⺼月", "⿰月月"),
            ("⿰⺼巴", "⿰月巴"),
            ("⿱⺲非", "⿱罒非"),
            ("⿱⺫非", "⿱罒非"),
            ("⿰⻠反", "⿰饣反"),
            ("⿵⺇木", "⿵几木"),
            ("⿰⺰工", "⿰纟工"),
        ]
        for pred, ref in cases:
            with self.subTest(pred=pred, ref=ref):
                res = evaluate(pred, [ref], family_rules=self.v3_rules)
                self.assertTrue(res.family_match)

    def test_v3_respects_positional_constraints(self):
        # ⻖ is left-only (H, 0); ⻏ is right-only (H, 1); 竹↔𥫗 is top-only (V, 0)
        negatives = [
            ("⿰可⻖", "⿰可阝"),
            ("⿰⻏可", "⿰阝可"),
            ("⿱寺竹", "⿱寺𥫗"),
            ("⿰竹寺", "⿰𥫗寺"),
        ]
        for pred, ref in negatives:
            with self.subTest(pred=pred, ref=ref):
                res = evaluate(pred, [ref], family_rules=self.v3_rules)
                self.assertFalse(res.family_match)


if __name__ == "__main__":
    unittest.main()
