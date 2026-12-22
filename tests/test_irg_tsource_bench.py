"""Tests for the IRG N1330 T-source verification dataset and builder."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_irg_tsource_bench import build_dataset, sample_id_for
DATASET = ROOT / "benchmark/results/irg-tsource/dataset"
IDC_RE = re.compile(r"[\u2FF0-\u2FFF\u31EF]")


def test_committed_irg_tsource_dataset_integrity():
    meta = json.loads((DATASET / "meta.json").read_text(encoding="utf-8"))
    assert meta["benchmark"] == "ids-ocr-irg-tsource-v1"
    assert meta["images"] == 54
    assert meta["planes"] == {"TC": 27, "TD": 25, "TE": 2}

    inputs_bytes = (DATASET / "inputs.jsonl").read_bytes()
    refs_bytes = (DATASET / "references.jsonl").read_bytes()
    tar_bytes = (DATASET / "images.tar.gz").read_bytes()

    assert hashlib.sha256(inputs_bytes).hexdigest() == meta["inputs_sha256"]
    assert hashlib.sha256(refs_bytes).hexdigest() == meta["references_sha256"]
    assert hashlib.sha256(tar_bytes).hexdigest() == meta["images_tar_gz_sha256"]

    inputs = [json.loads(line) for line in inputs_bytes.decode("utf-8").splitlines() if line.strip()]
    refs = [json.loads(line) for line in refs_bytes.decode("utf-8").splitlines() if line.strip()]
    assert len(inputs) == 54
    assert len(refs) == 54
    assert [r["sample_id"] for r in inputs] == [r["sample_id"] for r in refs]
    assert len({r["sample_id"] for r in inputs}) == 54

    with tarfile.open(DATASET / "images.tar.gz", "r:gz") as tf:
        members = {m.name: tf.extractfile(m).read() for m in tf.getmembers() if m.isfile()}
    assert len(members) == 54

    for inp, ref in zip(inputs, refs):
        assert inp["image"] in members
        png = members[inp["image"]]
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        assert hashlib.sha256(png).hexdigest() == inp["image_sha256"]
        assert IDC_RE.search(ref["ids"])
        assert ref["ids_source"] == "zi.tools"
        assert ref["dialect"] == "zitools"
        assert ref["plane"] in {"TC", "TD", "TE"}


def test_build_dataset_filters_to_tsource_and_is_deterministic(tmp_path: Path):
    charsets = tmp_path / "charsets"
    glyphs = charsets / "glyphs"
    glyphs.mkdir(parents=True)
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    (glyphs / "2A7F5.png").write_bytes(png)
    (glyphs / "2A84A.png").write_bytes(png)

    records_path = charsets / "ext_c_pdam5_records.json"
    records_path.write_text(json.dumps({
        "records": [
            {"serial": "2A7F5", "source": "TC-2D27", "document": "n1330", "page": 2, "glyph": "glyphs/2A7F5.png", "ids": "⿱十且", "idsSource": "zi.tools"},
            {"serial": "2A84A", "source": "G_ZFY00754", "document": "n1330", "page": 2, "glyph": "glyphs/2A84A.png", "guess": {"ids": "⿰口芉", "confidence": 0.93}},
        ]
    }), encoding="utf-8")

    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    m1 = build_dataset(records_path, charsets, out1)
    m2 = build_dataset(records_path, charsets, out2)

    assert m1["images"] == 1
    assert m1["planes"] == {"TC": 1}
    assert m1 == m2
    assert sample_id_for("2A7F5", "TC-2D27") == json.loads((out1 / "inputs.jsonl").read_text())["sample_id"]
