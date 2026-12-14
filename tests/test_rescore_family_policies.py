import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark.score import load_policy  # noqa: E402
from rescore_family_policies import rescore  # noqa: E402


class RescoreFamilyPoliciesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v2, _ = load_policy(ROOT / "benchmark" / "component-families-v2.json")
        v3, _ = load_policy(ROOT / "benchmark" / "component-families-v3.json")
        cls.rows = rescore(ROOT / "benchmark" / "results", v2, v3)

    def test_v3_never_lowers_a_published_score(self):
        for row in self.rows:
            self.assertGreaterEqual(row["new"], row["base"], row["run"])

    def test_v3_changes_only_the_flesh_radical_labels(self):
        changed = {char for row in self.rows for char in row["changed_chars"]}
        self.assertEqual(changed, {"𦚳", "𦝿"})

    def test_reviewed_and_styles_tracks_are_unchanged(self):
        for row in self.rows:
            if row["track"] in ("reviewed", "styles"):
                self.assertEqual(row["changed_samples"], 0, row["run"])


if __name__ == "__main__":
    unittest.main()
