import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from benchmark.compare_sources import compare_sources
from benchmark.leaderboard import RESULTS, TRACKS, manifest, prepare, score, standings, table
from benchmark.score import load_policy, parse_jsonl, score_runs


class LeaderboardTests(unittest.TestCase):
    def test_public_board_replays_from_predictions(self):
        published = RESULTS.parents[1] / "demo/static/leaderboard-sources-v1.json"
        boards = json.loads(published.read_text(encoding="utf-8"))
        guide = (RESULTS.parent / "LEADERBOARD.md").read_text(encoding="utf-8")
        self.assertEqual(set(boards), {"clean", "styles", "stroke-chain"})
        for track, counts in (("clean", (477, 256)), ("styles", (1346, 673))):
            with self.subTest(track=track):
                board = standings(track)
                self.assertEqual(board, boards[track])
                self.assertEqual(board["comparison_id"], "ids-ocr-sources-v1")
                self.assertIn(table(board), guide)
                self.assertEqual((board["images"], board["characters"]), counts)
                self.assertIn(table(board, v1=True), guide)
                ranked_entries = [e for e in board["entries"] if not e.get("overlap")]
                exposed_entries = [e for e in board["entries"] if e.get("overlap")]
                self.assertEqual(board["entries"], [*ranked_entries, *exposed_entries])
                scores = [entry["comparison"]["exact"]["either"] for entry in ranked_entries]
                for entry, value in zip(ranked_entries, scores):
                    self.assertEqual(entry["rank"], scores.index(value) + 1)
                self.assertEqual(scores, sorted(scores, reverse=True))
                exposed_scores = [entry["comparison"]["exact"]["either"] for entry in exposed_entries]
                for entry in exposed_entries:
                    self.assertIsNone(entry["rank"])
                self.assertEqual(exposed_scores, sorted(exposed_scores, reverse=True))
                for entry in board["entries"]:
                    for key in ("exact", "top5"):
                        comparison = entry["comparison"][key]
                        self.assertEqual(comparison["babelstone"], entry["scores"][key])
                        self.assertGreaterEqual(comparison["either"], max(comparison["zitools"], comparison["babelstone"]))

    def test_table_marks_best_scores_per_column_including_ties(self):
        entries = [
            dict(rank=1, model="A", path="a", comparison={"exact": dict(either=90, zitools=80, babelstone=70)}),
            dict(rank=1, model="B", path="b", comparison={"exact": dict(either=90, zitools=75, babelstone=85)}),
            dict(rank=None, model="C", path="c", overlap=True, comparison={"exact": dict(either=99, zitools=99, babelstone=99)}),
        ]
        rows = table({"entries": entries}).splitlines()
        self.assertEqual(rows[2], "| 1 | [A](a) | **90.00%** | **80.00%** | 70.00% |")
        self.assertEqual(rows[3], "| 1 | [B](b) | **90.00%** | 75.00% | **85.00%** |")
        self.assertEqual(rows[4], "| — | [C](c) *(trained on test characters)* | 99.00% | 99.00% | 99.00% |")

    def test_source_union_is_per_image_before_character_averaging(self):
        refs = [dict(sample_id=i, char="璋", ids="⿰𤣩章") for i in ("a", "b")]
        refs.append(dict(sample_id="c", char="儈", ids="⿰亻會"))
        labels = {"璋": "⿰王章", "儈": "⿰亻會"}
        rows = [
            dict(sample_id="c", status="error", candidates=[]),
            dict(sample_id="b", status="ok", candidates=[dict(rank=1, text="⿰𤣩章")]),
            dict(sample_id="a", status="ok", candidates=[
                dict(rank=1, text="⿰王章"), dict(rank=2, text="⿰𤣩章")]),
        ]
        scores = compare_sources(refs, rows, labels)
        self.assertEqual(scores["exact"], dict(either=50, zitools=25, babelstone=25))
        self.assertEqual(scores["top5"], dict(either=50, zitools=25, babelstone=50))
        with self.assertRaisesRegex(ValueError, "Missing zi.tools"):
            compare_sources(refs, rows, {})

    def test_v06_submissions_preserve_archived_candidates(self):
        root = RESULTS.parent
        run = json.loads((root / "entries/han2ids-v06.run.json").read_bytes())
        for track in ("clean", "styles"):
            spec = TRACKS[track]
            with self.subTest(track=track):
                meta = run["tracks"][track]
                source = meta.get("subset_of", meta)
                raw = gzip.decompress((RESULTS / f"v06/{track}.jsonl.gz").read_bytes())
                self.assertEqual(hashlib.sha256(raw).hexdigest(), source["archive_sha256"])
                inputs = manifest(track, "inputs")
                if track == "clean":
                    full = gzip.decompress((RESULTS / "clean/dataset/inputs.jsonl.gz").read_bytes())
                else:
                    full = inputs
                self.assertEqual(hashlib.sha256(full).hexdigest(), source["manifest_sha256"])
                images = {r["sample_id"]: r for r in parse_jsonl(full, "full")}
                lines = {json.loads(line)["sample_id"]: line for line in raw.splitlines()}
                self.assertEqual(len(lines), len(raw.splitlines()))
                self.assertEqual(len(lines), source["images"])
                self.assertEqual(lines.keys(), images.keys())
                selected = parse_jsonl(inputs, "inputs")
                for row in selected:
                    self.assertEqual(row, images[row["sample_id"]])
                subset = b"".join(lines[row["sample_id"]] + b"\n" for row in selected)
                self.assertEqual(hashlib.sha256(subset).hexdigest(), meta["archive_sha256"])
                registry = json.loads((root / spec["registry"]).read_bytes())
                submission = parse_jsonl((root / registry["han2ids v0.6"]).read_bytes(), "submission")
                self.assertEqual(len(submission), len(selected))
                for row, submitted in zip(parse_jsonl(subset, "subset"), submission):
                    candidates = [dict(rank=c["rank"], text=c["text"]) for c in row["candidates"]]
                    self.assertEqual(submitted, dict(sample_id=row["sample_id"], status=row["status"],
                                                     candidates=candidates))

    def test_v06_archived_beams_reproduce_release_and_literal_recall(self):
        root = RESULTS.parent
        run = json.loads((root / "entries/han2ids-v06.run.json").read_bytes())
        release = json.loads((root.parent / "docs/v0.6-results.json").read_bytes())
        self.assertEqual(run["checkpoint_sha256"], release["checkpoint_sha256"])
        rules, _ = load_policy(root / "component-families-v2.json")
        for track, literal in (("clean", 87.50), ("styles", 96.29)):
            with self.subTest(track=track):
                spec = TRACKS[track]
                archived = run["tracks"][track]
                registry = json.loads((root / spec["registry"]).read_bytes())
                data = (root / registry["han2ids v0.6"]).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), archived["submission_sha256"])
                self.assertEqual(archived["manifest_sha256"], spec["inputs"])
                inputs = parse_jsonl(manifest(track, "inputs"), "inputs")
                refs = parse_jsonl(manifest(track, "references"), "references")
                self.assertEqual(len(inputs), archived["images"])
                result = score_runs(inputs, refs, {"v06": parse_jsonl(data, "v06")}, family_rules=rules)
                scores = result["runs"]["v06"]["aggregate"]["scores"]
                expected = release["benchmark_beam5_family_v2"][spec["dataset"]]
                for key, value in (("raw_exact", expected["exact"]), ("recall_at_5", literal),
                                   ("family_recall_at_5", expected["top5"])):
                    self.assertEqual(round(100 * scores[key]["character_macro"], 2), value)

    def test_v013_uses_the_same_clean_predictions_for_both_sources(self):
        result = score(RESULTS.parent / "entries/han2ids-v013-zitools.jsonl")
        self.assertEqual(result["comparison"]["exact"], dict(either=87.11, zitools=87.11, babelstone=74.09))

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
