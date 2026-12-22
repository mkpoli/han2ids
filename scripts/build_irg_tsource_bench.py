"""Build the IRG N1330 T-source verification dataset from han-input proposal records + Zitong IDS.

Outputs under benchmark/results/irg-tsource/dataset/:
  - inputs.jsonl      (sample_id, relative image path, image_sha256)
  - references.jsonl  (sample_id, serial, source, plane, document, page, ids, ids_source, ids_entry, dialect)
  - images.tar.gz     (deterministic archive of the IRG N1330 glyph PNG crops)
  - meta.json         (counts, hashes, provenance — no local home paths)

Usage:
  .venv/bin/python scripts/build_irg_tsource_bench.py \
    --han-input ../han-input \
    --out benchmark/results/irg-tsource/dataset
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile

T_SOURCE_RE = re.compile(r"\b(T[0-9A-F]+)-[0-9A-F]{4}\b", re.IGNORECASE)
IDC_RE = re.compile(r"[\u2FF0-\u2FFF\u31EF]")


def sample_id_for(serial: str, source: str) -> str:
    return hashlib.sha256(f"irg-tsource:{serial}:{source}".encode("utf-8")).hexdigest()


def build_dataset(records_path: Path, charsets_dir: Path, out_dir: Path) -> dict:
    payload = json.loads(records_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    inputs: list[dict] = []
    references: list[dict] = []
    images: list[tuple[str, bytes]] = []
    planes: Counter[str] = Counter()

    for record in payload.get("records", []):
        source = str(record.get("source") or "")
        match = T_SOURCE_RE.search(source)
        ids = record.get("ids")
        glyph = record.get("glyph")
        if not match or not ids or not glyph:
            continue
        if not IDC_RE.search(ids):
            raise ValueError(f"Non-IDS reference for {record.get('serial')}: {ids!r}")
        serial = str(record.get("serial") or "")
        plane = match.group(1).upper()
        png_path = charsets_dir / glyph
        png_bytes = png_path.read_bytes()
        if png_bytes[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Invalid PNG header: {png_path.name}")

        sid = sample_id_for(serial, source)
        rel_image = f"images/{sid}.png"
        img_sha = hashlib.sha256(png_bytes).hexdigest()

        inputs.append({
            "sample_id": sid,
            "image": rel_image,
            "image_sha256": img_sha,
        })
        ref = {
            "sample_id": sid,
            "serial": serial,
            "source": source,
            "plane": plane,
            "document": record.get("document") or "n1330",
            "page": record.get("page"),
            "ids": ids,
            "ids_source": record.get("idsSource") or "zi.tools",
            "dialect": "zitools",
        }
        if record.get("idsEntry"):
            ref["ids_entry"] = record["idsEntry"]
        references.append(ref)
        images.append((rel_image, png_bytes))
        planes[plane] += 1

    inputs_bytes = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in inputs).encode("utf-8")
    refs_bytes = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in references).encode("utf-8")

    # Deterministic gzip + tar (mtime=0, sorted paths, uid/gid=0) for reproducible SHA-256.
    tar_buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=tar_buf, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tf:
            for rel_image, png_bytes in sorted(images, key=lambda item: item[0]):
                info = tarfile.TarInfo(name=rel_image)
                info.size = len(png_bytes)
                info.mtime = 0
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                info.mode = 0o644
                tf.addfile(info, io.BytesIO(png_bytes))
    tar_bytes = tar_buf.getvalue()

    (out_dir / "inputs.jsonl").write_bytes(inputs_bytes)
    (out_dir / "references.jsonl").write_bytes(refs_bytes)
    (out_dir / "images.tar.gz").write_bytes(tar_bytes)

    meta = {
        "benchmark": "ids-ocr-irg-tsource-v1",
        "description": "IRG N1330 (CJK Ext.C PDAM5 removals) Taiwan T-source proposal glyph crops paired with Zitong (zi.tools) IDS references.",
        "source_document": {
            "id": "IRGN1330",
            "url": "https://www.unicode.org/irg/docs/n1330-PDAM5ExtensionCRemovals.pdf",
        },
        "ids_source": "zi.tools",
        "dialect": "zitools",
        "images": len(inputs),
        "planes": dict(sorted(planes.items())),
        "inputs_sha256": hashlib.sha256(inputs_bytes).hexdigest(),
        "references_sha256": hashlib.sha256(refs_bytes).hexdigest(),
        "images_tar_gz_sha256": hashlib.sha256(tar_bytes).hexdigest(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--han-input", type=Path, required=True, help="Path to han-input checkout")
    parser.add_argument("--out", type=Path, default=Path("benchmark/results/irg-tsource/dataset"))
    args = parser.parse_args()

    charsets_dir = args.han_input / "app/public/charsets"
    records_path = charsets_dir / "ext_c_pdam5_records.json"
    meta = build_dataset(records_path, charsets_dir, args.out)
    print(f"wrote {meta['images']} samples ({meta['planes']}) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
