import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from benchmark import holdout as h


class HoldoutTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        public = patch.object(h, "_public", return_value=(set(), set()))
        public.start()
        self.addCleanup(public.stop)
        self.source = self.root / "source"
        self.packet = self.root / "packet"
        self.dataset = self.root / "sealed"
        self.predictions = self.root / "predictions.jsonl"
        for i, track in enumerate(h.TRACK_NAMES):
            folder = self.source / track
            (folder / "images").mkdir(parents=True)
            inputs, refs = [], []
            for j in range(2):
                key = str(2 * i + j)
                image = Image.new("L", (8, 8), 255)
                image.putpixel((int(key), 1), 0)
                path = folder / "images" / f"{key}.png"
                image.save(path)
                inputs.append(dict(sample_id=key, image=f"images/{key}.png",
                                   image_sha256=h.review.digest(path.read_bytes())))
                refs.append(dict(sample_id=key, char=chr(0x323B0 + int(key)),
                                 font="fixture", ids="⿲木日月"))
            (folder / "inputs.jsonl").write_bytes(h._rows(inputs))
            (folder / "references.jsonl").write_bytes(h._rows(refs))
        h.prepare(self.source, self.packet, 2)
        self.forms = [self.root / f"{n}.json" for n in range(2)]
        for i, path in enumerate(self.forms):
            form = json.loads((self.packet / "form.json").read_bytes())
            form.update(reviewer_id=f"reviewer-{i:08d}", kind="human",
                        decisions=dict.fromkeys(form["decisions"], "accept"))
            path.write_text(json.dumps(form))
        self.refs = list(map(json.loads, (self.packet / "references.jsonl").read_bytes().splitlines()))

    def change(self, **kwargs):
        path = self.forms[0]
        form = json.loads(path.read_bytes())
        form.update(kwargs)
        path.write_text(json.dumps(form))

    def seal(self, **kwargs):
        self.pin = h.seal(self.packet, self.forms, self.dataset, **kwargs)["commitment_sha256"]
        refs = list(map(json.loads, (self.dataset / "references.jsonl").read_bytes().splitlines()))
        self.rows = [dict(sample_id=r["sample_id"], status="ok",
                          candidates=[dict(rank=1, text="⿰木⿰日月")]) for r in refs]

    def score(self):
        self.predictions.write_bytes(h._rows(self.rows))
        return h.score(self.dataset, self.pin, self.predictions)

    def test_blind_inputs_and_track_weight(self):
        rare = next(r["sample_id"] for r in self.refs if r["track"] == "rare")
        decisions = dict.fromkeys((r["sample_id"] for r in self.refs), "accept")
        decisions[rare] = "uncertain"
        self.change(kind="screening", decisions=decisions)
        self.seal()
        blind = self.dataset / "blind"
        self.assertEqual({p.name for p in blind.iterdir()}, {"images", "inputs.jsonl"})
        self.assertEqual(len(list((blind / "images").iterdir())), 7)
        for row in map(json.loads, (blind / "inputs.jsonl").read_bytes().splitlines()):
            self.assertEqual(set(row), {"sample_id", "image", "image_sha256"})
            self.assertRegex(row["image"], r"^images/[0-9a-f]{64}\.png$")
            self.assertNotEqual(row["sample_id"], rare)
        for row in self.rows:
            if next(r for r in self.refs if r["sample_id"] == row["sample_id"])["track"] == "rare":
                row.update(status="error", candidates=[])
        result = self.score()
        self.assertEqual(result["review_status"], "screened")
        self.assertEqual(result["track_macro"]["raw_exact"], 0)
        self.assertEqual(result["track_macro"]["structural_match"], 75)
        self.assertNotIn("sample_id", json.dumps(result))
        self.assertNotIn("⿲", json.dumps(result, ensure_ascii=False))

    def test_human_attestations(self):
        with self.assertRaisesRegex(ValueError, "roster"):
            self.seal(human_reviewers=["reviewer-00000000", "reviewer-ffffffff"])
        self.seal(human_reviewers=["reviewer-00000000", "reviewer-00000001"])
        self.assertEqual(self.score()["review_status"], "human-reviewed")

    def test_self_report_is_not_human_verification(self):
        self.seal()
        self.assertEqual(self.score()["review_status"], "screened")

    def test_unexpected_blind_files_rejected(self):
        self.seal()
        (self.dataset / "blind/extra").touch()
        with self.assertRaisesRegex(ValueError, "unexpected files"):
            self.score()

    def test_development_overlap_requires_opt_in(self):
        with patch.object(h, "_development", return_value={self.refs[0]["char"]}):
            with self.assertRaisesRegex(ValueError, "public"):
                self.seal()
            self.seal(allow_development_characters=True)
            self.assertEqual(self.score()["development_characters"], 1)

    def test_packet_projection_and_tree_eligibility(self):
        labels = list(map(json.loads, (self.packet / "review.jsonl").read_bytes().splitlines()))
        self.assertEqual(len(labels), 8)
        self.assertTrue(all(set(r) == {"sample_id", "ids"} for r in labels))
        self.assertTrue(h._eligible("⿲木日月"))
        self.assertFalse(h._eligible("木"))
        ids = "木"
        for _ in range(6):
            ids = "⿰" + ids + ids
        self.assertFalse(h._eligible(ids))

    def test_forms_must_be_complete_independent_and_pinned(self):
        for changes in (dict(reviewer_id="reviewer-00000001"), dict(kind="unknown"),
                        dict(packet_sha256="wrong"), dict(decisions={})):
            data = self.forms[0].read_bytes()
            self.change(**changes)
            with self.assertRaises(ValueError):
                self.seal()
            self.forms[0].write_bytes(data)
        self.assertFalse(self.dataset.exists())

    def test_empty_track_fails_closed(self):
        self.change(decisions={r["sample_id"]: "reject" if r["track"] == "scan" else "accept"
                               for r in self.refs})
        with self.assertRaisesRegex(ValueError, "every track"):
            self.seal()
        self.assertFalse(self.dataset.exists())

    def test_public_overlap_excluded(self):
        ref = self.refs[0]
        data = (self.packet / "images" / (ref["sample_id"] + ".png")).read_bytes()
        for public in (({ref["char"]}, set()), (set(), {h._pixel_hash(h._rgb(data))})):
            with patch.object(h, "_public", return_value=public):
                with self.assertRaisesRegex(ValueError, "public"):
                    self.seal()
                with self.assertRaisesRegex(ValueError, "eligible"):
                    h.prepare(self.source, self.root / "new", 2)

    def test_tampering(self):
        self.seal()
        with self.assertRaisesRegex(ValueError, "commitment"):
            h.score(self.dataset, "untrusted", self.predictions)
        for path in (self.dataset / "references.jsonl", self.dataset / "blind/inputs.jsonl",
                     next((self.dataset / "blind/images").iterdir())):
            raw = path.read_bytes()
            path.write_bytes(raw + b" ")
            with self.assertRaises(ValueError):
                self.score()
            path.write_bytes(raw)

    def test_submission_contract(self):
        self.seal()
        rows = self.rows
        for invalid in (rows[:-1], rows + rows[:1], [dict(rows[0], sample_id="extra")] + rows[1:]):
            self.rows = invalid
            with self.assertRaises(ValueError):
                self.score()
        self.rows = rows
        for bad in ([dict(rank=i, text="木") for i in range(1, 7)], [dict(rank=2, text="木")],
                    [dict(rank=1, text=" ")], [dict(rank=1, text="木" * 513)]):
            rows[0]["candidates"] = bad
            with self.assertRaises(ValueError):
                self.score()
