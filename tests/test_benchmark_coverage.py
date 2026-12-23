import json
import unittest

from demo.make_benchmark import EXTERNAL, RESULTS, TARGET, build_matrix, generate, unique


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.archive = json.loads((RESULTS / "han2ids.json").read_bytes())
        self.others = json.loads((RESULTS / "competitors.json").read_bytes())

    def test_complete_archive_is_published(self):
        self.assertEqual(TARGET.read_text(encoding="utf-8"), generate())
        data = build_matrix(self.archive, self.others)
        tracks = {t["id"]: t for t in data["tracks"]}
        self.assertEqual(len(tracks), 23)
        self.assertEqual(sum(len(t["rows"]) for t in tracks.values()), 346)
        self.assertEqual([r["label"] for r in data["readers"][:10]],
                         ["v0.15", "v0.14", "v0.13", "v0.12", "v0.11", "v0.10", "v0.9", "v0.8", "v0.7", "v0.6"])
        for reader, results in {**self.archive["models"], **self.others}.items():
            for key, row in results.items():
                result = {k: row[k] for k in ("exact", "top5")}
                if "raw_exact" in row:
                    result["rawExact"] = row["raw_exact"]
                self.assertEqual(tracks[key]["rows"][reader], result)
        self.assertNotIn("v0.11-zitools", tracks["big-fonts"]["rows"])
        self.assertEqual(tracks["extj"]["rows"]["v0.12-zitools"], {"exact": 74.8, "top5": 81.1, "rawExact": 72.7})

    def test_every_external_reader_has_a_column(self):
        data = build_matrix(self.archive, self.others)
        external = [r["id"] for r in data["readers"] if r["group"] == "external"]
        self.assertEqual(external, list(EXTERNAL))
        for reader in ("chise-ovisocr3", "claude-opus-5-5", "deepseek-v4.1-flash-1214"):
            self.assertTrue(all(reader not in t["rows"] for t in data["tracks"]))
        omni = [t["rows"]["openglyph-omni"] for t in data["tracks"] if "openglyph-omni" in t["rows"]]
        self.assertTrue(omni and all(r["exact"] == r["top5"] for r in omni))

    def test_v06_reports_only_screened_archive_tracks(self):
        rows = self.archive["models"]["v0.6"]
        self.assertEqual(set(rows), {"big-fonts", "styles-expanded", "extj", "ws2024", "unencoded", "unencoded-crops"})
        for track, scores in rows.items():
            with self.subTest(track=track):
                self.assertLessEqual(scores["exact_hits"], scores["top5_hits"])
                for key in ("exact", "top5"):
                    self.assertEqual(scores[key], round(100 * scores[key + "_hits"] / scores["n"], 2))

    def test_folds_superseded_and_empty_readers(self):
        readers = build_matrix(self.archive, self.others)["readers"]
        shown = [r["id"] for r in readers if not r["folded"]]
        self.assertEqual(shown, ["v0.15-zitools", "v0.10", "idscribe", "fang_ppocrv6", "vitnest2", "ids-ocr-v1.1-1223", "openglyph-omni"])
        overlap = [r["id"] for r in readers if r.get("overlap")]
        self.assertEqual(overlap, ["ids-ocr-v1.1-1221", "ids-ocr-v1.1-1222", "ids-ocr-v1.1-1223", "ids-ocr-v1.1-1223-hand"])

    def test_new_version_gets_its_own_column(self):
        self.archive["models"]["v0.16"] = {"extj": {"n": 1000, "exact": 0, "top5": 0}}
        matrix = build_matrix(self.archive, self.others)
        self.assertEqual(matrix["readers"][0]["label"], "v0.16")
        self.assertEqual([r["id"] for r in matrix["readers"] if r["group"] == "han2ids" and not r["folded"]],
                         ["v0.16", "v0.15-zitools", "v0.10"])
        extj = next(t for t in matrix["tracks"] if t["id"] == "extj")
        self.assertEqual(extj["rows"]["v0.16"]["exact"], 0)

    def test_rejects_invalid_aggregates(self):
        row = self.archive["models"]["v0.7"]["extj"]
        for change in (dict(n=999), dict(exact=-1), dict(exact=True), dict(exact=11.11), dict(raw_exact=104),
                       dict(top5=1), dict(top5=101), dict(top5=float("nan"))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.archive["models"]["v0.7"]["extj"] = {**row, **change}
                build_matrix(self.archive, self.others)

    def test_rejects_unknown_ids(self):
        with self.assertRaisesRegex(ValueError, "competitor"):
            build_matrix(self.archive, {"mistyped": self.others["idscribe"]})
        self.others["idscribe"]["mistyped"] = {"exact": 0, "top5": 0}
        with self.assertRaisesRegex(ValueError, "Unknown track"):
            build_matrix(self.archive, self.others)

    def test_rejects_ambiguous_sources(self):
        with self.assertRaisesRegex(ValueError, "Duplicate key"):
            json.loads('{"extj": {}, "extj": {}}', object_pairs_hook=unique)
        self.archive["tracks"].append(self.archive["tracks"][0])
        with self.assertRaisesRegex(ValueError, "duplicate track"):
            build_matrix(self.archive, self.others)
