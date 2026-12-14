import json
import tempfile
import unittest
from pathlib import Path

from benchmark.leaderboard import RESULTS, prepare, score, standings


class LeaderboardTests(unittest.TestCase):
    def test_public_board_replays_from_predictions(self):
        board = standings()
        published = RESULTS.parents[1] / "demo/static/leaderboard.json"
        self.assertEqual(board, json.loads(published.read_text(encoding="utf-8")))
        self.assertEqual((board["images"], board["characters"]), (477, 256))
        scores = [entry["scores"]["exact"] for entry in board["entries"]]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_prepare_only_exports_the_frozen_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "input"
            prepare(dataset)
            self.assertEqual({p.name for p in dataset.iterdir()}, {"images", "inputs.jsonl"})
            self.assertEqual(len(list((dataset / "images").glob("*.png"))), 477)
            with self.assertRaises(FileExistsError):
                prepare(dataset)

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
            row["candidates"].append({"text": "木", "rank": 6})
            entry.write_text("\n".join([json.dumps(row), *lines[1:]]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "at most five"):
                score(entry)
