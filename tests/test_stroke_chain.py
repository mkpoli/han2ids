import json
import tempfile
import unittest
from pathlib import Path

from benchmark.leaderboard import RESULTS, prepare, score, standings, table
from benchmark.stroke_chain import (
    chain_similarity,
    has_valid_chain,
    normalize_ids_with_chains,
    normalize_stroke_chain,
    score_stroke_chain,
)


class StrokeChainTests(unittest.TestCase):
    def test_stroke_lookalike_normalization(self):
        # Motivating GPT6-Astra example: #(一-┐ㄣ) normalizes to canonical lv1 #(一-𠃍㇉)
        self.assertEqual(normalize_stroke_chain("#(一-┐ㄣ)"), "#(一-𠃍㇉)")
        self.assertEqual(normalize_stroke_chain("#(-|一-|㇉)"), "#(-丨一-丨㇉)")
        self.assertEqual(normalize_stroke_chain("#(㇐-㇕㇟)"), "#(一-𠃍乚)")
        self.assertEqual(normalize_ids_with_chains("⿰⿰亻#(一-┐ㄣ)刂"), normalize_ids_with_chains("⿲亻#(一-𠃍㇉)刂"))

    def test_chain_validity_and_similarity(self):
        self.assertTrue(has_valid_chain("#(一-𠃍㇉)"))
        self.assertTrue(has_valid_chain("⿰木#(一-𠃍㇉)"))
        self.assertFalse(has_valid_chain("⿰木巳"))
        self.assertFalse(has_valid_chain("#(一-𠃍"))
        self.assertEqual(chain_similarity("#(一-┐ㄣ)", "#(一-𠃍㇉)"), 1.0)
        self.assertEqual(chain_similarity("巳", "#(一-𠃍㇉)"), 0.0)
        self.assertGreater(chain_similarity("#(一-𠃍乚)", "#(一-𠃍㇉)"), 0.7)

    def test_scorer_strict_vs_normalized_and_splits(self):
        refs = [
            dict(sample_id="p1", glyph_id="g1", ids="#(一-𠃍㇉)", split="pure", origin="synthetic", style="sans"),
            dict(sample_id="p2", glyph_id="g1", ids="#(一-𠃍㇉)", split="pure", origin="synthetic", style="serif"),
            dict(sample_id="e1", glyph_id="g2", ids="⿰木#(一-𠃍㇉)", split="embedded", origin="attested", style="sans"),
        ]
        preds = [
            dict(sample_id="p1", status="ok", candidates=[dict(rank=1, text="#(一-┐ㄣ)")]),
            dict(sample_id="p2", status="ok", candidates=[dict(rank=1, text="#(一-𠃍㇉)")]),
            dict(sample_id="e1", status="ok", candidates=[dict(rank=1, text="⿰木#(一-𠃍㇉)")]),
        ]
        res = score_stroke_chain(refs, preds)
        # g1 gets 0.5 strict exact (1/2) and 1.0 normalized exact; g2 gets 1.0 both -> macro 75% strict, 100% normalized
        self.assertEqual(res["overall"]["exact"], 75.0)
        self.assertEqual(res["overall"]["normalized_exact"], 100.0)
        self.assertEqual(res["splits"]["pure"]["exact"], 50.0)
        self.assertEqual(res["splits"]["embedded"]["exact"], 100.0)
        self.assertEqual(res["origins"]["synthetic"]["exact"], 50.0)
        self.assertEqual(res["origins"]["attested"]["exact"], 100.0)

    def test_stroke_chain_leaderboard_replays_and_prepares(self):
        published = RESULTS.parents[1] / "demo/static/leaderboard-sources-v1.json"
        boards = json.loads(published.read_text(encoding="utf-8"))
        guide = (RESULTS.parent / "LEADERBOARD.md").read_text(encoding="utf-8")
        board = standings("stroke-chain")
        self.assertEqual(board, boards["stroke-chain"])
        self.assertEqual(board["benchmark"], "ids-ocr-stroke-chain-v1")
        self.assertEqual((board["images"], board["glyphs"]), (210, 105))
        self.assertIn(table(board), guide)

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "challenge"
            prepare(dest, track="stroke-chain")
            self.assertTrue((dest / "inputs.jsonl").is_file())
            self.assertEqual(len(list((dest / "images").glob("*.png"))), 210)
            res = score(RESULTS.parent / "entries/stroke-chain/han2ids-v013-zitools.jsonl", track="stroke-chain")
            self.assertEqual(res["images"], 210)
            self.assertEqual(res["glyphs"], 105)
