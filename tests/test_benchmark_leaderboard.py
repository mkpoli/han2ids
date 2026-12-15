import json
import tempfile
import unittest
from pathlib import Path

from benchmark.leaderboard import RESULTS, prepare, score, standings, table


class LeaderboardTests(unittest.TestCase):
    def test_public_board_replays_from_predictions(self):
        published = RESULTS.parents[1] / "demo/static/leaderboard.json"
        boards = json.loads(published.read_text(encoding="utf-8"))
        guide = (RESULTS.parent / "LEADERBOARD.md").read_text(encoding="utf-8")
        self.assertEqual(set(boards), {"clean", "styles"})
        for track, counts in (("clean", (477, 256)), ("styles", (1346, 673))):
            with self.subTest(track=track):
                board = standings(track)
                self.assertEqual(board, boards[track])
                self.assertIn(table(board), guide)
                self.assertEqual((board["images"], board["characters"]), counts)
                scores = [entry["scores"]["exact"] for entry in board["entries"]]
                self.assertEqual(scores, sorted(scores, reverse=True))

    def test_same_axis_is_scored_without_changing_exact_match(self):
        result = score(RESULTS.parent / "entries/idscribe-v1.jsonl")
        self.assertEqual(result["scores"]["exact"], 70.70)
        self.assertEqual(result["scores"]["sameAxis"], 71.48)

    def test_tracks_do_not_accept_each_others_predictions(self):
        with self.assertRaises(ValueError):
            score(RESULTS.parent / "entries/idscribe-v1.jsonl", "styles")

    def test_prepare_only_exports_the_frozen_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            for track, count in (("clean", 477), ("styles", 1346)):
                dataset = Path(directory) / track
                prepare(dataset, track)
                self.assertEqual({p.name for p in dataset.iterdir()}, {"images", "inputs.jsonl"})
                self.assertEqual(len(list((dataset / "images").glob("*.png"))), count)
                with self.assertRaises(FileExistsError):
                    prepare(dataset, track)

    def test_invalid_competition_entries(self):
        path = RESULTS.parent / "entries/idscribe-v1.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines()
        row = json.loads(lines[0])
        with tempfile.TemporaryDirectory() as directory:
            entry = Path(directory) / "entry.jsonl"
            for invalid in (lines[:-1], lines + [lines[0]]):
                entry.write_text("\n".join(invalid), encoding="utf-8")
                with self.assertRaises(ValueError):
                    score(entry)
            for candidate in ({"text": " ", "rank": 1}, {"text": "木", "rank": 2}):
                invalid = dict(row, candidates=[candidate])
                entry.write_text("\n".join([json.dumps(invalid), *lines[1:]]), encoding="utf-8")
                with self.assertRaises(ValueError):
                    score(entry)
            row["candidates"].append({"text": "木", "rank": 6})
            entry.write_text("\n".join([json.dumps(row), *lines[1:]]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "at most five"):
                score(entry)
