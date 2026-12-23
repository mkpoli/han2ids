"""Build the historical score matrix from the archived per-reader summaries."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmark/results/comparison"
TARGET = ROOT / "demo/static/coverage-v1.json"
EXTERNAL = {
    "idscribe": ("IDScribe", "v1.0", "IDScribe v1.0 (Kushim-Jiang)"),
    "fang_ppocrv6": ("PP-OCRv6", "fang718", "PP-OCRv6 Hanzi IDS (fang718)"),
    "vitnest2": ("vitnest2", "vs_ids", "ids-ocr vitnest2 (Kushim-Jiang, vs_ids)"),
    "ids-ocr-v1.1-1221": ("ids-ocr", "v1.1-1221", "ids-ocr v1.1-1221 (Kushim-Jiang, clean)"),
    "ids-ocr-v1.1-1222": ("ids-ocr", "v1.1-1222", "ids-ocr v1.1-1222 (Kushim-Jiang, clean v6)"),
    "ids-ocr-v1.1-1223": ("ids-ocr", "v1.1-1223", "ids-ocr v1.1-1223 (Kushim-Jiang, handwriting and general)"),
    "ids-ocr-v1.1-1223-hand": ("ids-ocr", "v1.1-1223-hand", "ids-ocr v1.1-1223-hand (Kushim-Jiang, handwriting)"),
    "openglyph-omni": ("OpenGlyph-Omni", "Long20k", "OpenGlyph-Omni (Long20k)"),
    "chise-ovisocr3": ("CHISE", "OvisOCR3", "CHISE ids-recognizer hybrid with OvisOCR3"),
    "claude-opus-5-5": ("Opus 5.5", "Claude", "Claude Opus 5.5"),
    "deepseek-v4.1-flash-1214": ("DeepSeek-V4.1", "Flash-1214", "DeepSeek-V4.1-Flash-1214"),
}
EXPOSED_EXTERNAL = frozenset({"ids-ocr-v1.1-1221", "ids-ocr-v1.1-1222", "ids-ocr-v1.1-1223", "ids-ocr-v1.1-1223-hand"})
FOLDED_EXTERNAL = EXPOSED_EXTERNAL - {"ids-ocr-v1.1-1223"}


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate key: {key}")
        result[key] = value
    return result


def version(model):
    match = re.fullmatch(r"v(\d+)\.(\d+)(?:-[a-z0-9-]+)?", model)
    if not match:
        raise ValueError(f"Unknown han2ids version: {model}")
    return tuple(map(int, match.groups()))


def reader(model):
    method = {
        "v0.6": "unified", "v0.7": "unified", "v0.8-clean": "unified", "v0.9-clean": "unified", "v0.10": "unified",
        "v0.12-zitools": "zitools", "v0.13-zitools": "zitools", "v0.14-zitools": "zitools", "v0.15-zitools": "zitools", "vitnest2": "vs_ids",
    }.get(model, "unknown")
    if model in EXTERNAL:
        label, detail, name = EXTERNAL[model]
        entry = dict(id=model, label=label, detail=detail, name=name, group="external", method=method)
        if model in EXPOSED_EXTERNAL:
            entry["overlap"] = True
        return entry
    label, _, suffix = model.partition("-")
    detail = "zi.tools" if suffix == "zitools" else suffix
    return dict(id=model, label=label, detail=detail, name=f"han2ids {model}", group="han2ids", method=method)


def build_matrix(archive, competitors):
    tracks = {}
    for track in archive["tracks"]:
        key, count = track["name"], track["n"]
        if not key or key in tracks or type(count) is not int or count < 1:
            raise ValueError(f"Invalid or duplicate track: {key}")
        if track["dialect"] not in ("babelstone", "zitools"):
            raise ValueError(f"Unknown reference for {key}")
        tracks[key] = dict(id=key, images=count, dialect=track["dialect"], rows={})

    models = archive["models"]
    if not tracks or not models or competitors.keys() - EXTERNAL.keys():
        raise ValueError("Expected tracks, han2ids runs and known competitor IDs")
    readers = []
    for model in [*sorted(models, key=version, reverse=True), *EXTERNAL]:
        runs = models[model] if model in models else competitors.get(model, {})
        if not runs and (model in models or model in competitors):
            raise ValueError(f"No scores for {model}")
        readers.append(reader(model))
        for key, scores in runs.items():
            if key not in tracks:
                raise ValueError(f"Unknown track: {key}")
            track = tracks[key]
            n = scores.get("n", track["images"] if model in competitors else None)
            if type(n) is not int or n != track["images"]:
                raise ValueError(f"Sample count mismatch: {model} / {key}")
            exact, top5 = scores["exact"], scores["top5"]
            result = dict(exact=exact, top5=top5)
            if "raw_exact" in scores:
                result["rawExact"] = scores["raw_exact"]
            for value in result.values():
                if (type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 100
                        or round(100 * round(value * n / 100) / n, 2) != value):
                    raise ValueError(f"Invalid score: {model} / {key} / {value}")
            if top5 < exact:
                raise ValueError(f"Top 5 below exact: {model} / {key}")
            track["rows"][model] = result
    if any(not track["rows"] for track in tracks.values()):
        raise ValueError("Track without results")
    # Show the newest han2ids model on each track and external readers with results; fold the rest.
    han2ids = [r["id"] for r in readers if r["group"] == "han2ids"]
    shown = {next(m for m in han2ids + [None] if m is None or m in t["rows"]) for t in tracks.values()}
    for r in readers:
        r["folded"] = (
            r["id"] not in shown if r["group"] == "han2ids"
            else r["id"] in FOLDED_EXTERNAL or not any(r["id"] in t["rows"] for t in tracks.values())
        )
    return dict(readers=readers, tracks=sorted(tracks.values(), key=lambda t: t["dialect"] != "zitools"))


def generate():
    def load(name):
        return json.loads((RESULTS / name).read_bytes(), object_pairs_hook=unique)

    data = build_matrix(load("han2ids.json"), load("competitors.json"))
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


if __name__ == "__main__":
    TARGET.write_text(generate(), encoding="utf-8")
