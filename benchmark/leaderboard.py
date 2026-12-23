"""Prepare the public IDS OCR challenge and score one ranked prediction file."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

from .compare_sources import COMPARISON_ID, compare_sources, ranked
from .score import parse_jsonl, score_runs
from .stroke_chain import STROKE_CHAIN_BENCHMARK_ID, score_stroke_chain

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
ZITOOLS_SHA256 = "18de1223c36e8b764d528054dda79f88be6a7a40ed4907fa135898e33e6f54da"
SCORER_HASHES = {
    "compare_sources.py": "64ddc665f7e86c9887b5743067ba3fb5bb444861810ca33a9f258de348041911",
    "score.py": "6d40a0ce7b1808359149ca2ea0dce077a4ce2e8b6710b1c87409987aa8062dbe",
    "ids_evaluator.py": "2f203a97ae1ce4435e2fd57cbedfd8194390e0b949adcb689046c7b4fff6618f",
}
TRACKS = {
    "clean": {
        "dataset": "candidates",
        "archive": "clean",
        "inputs": "e93587b92dd0af5870e06f7dbec4921ba11e37ce2ab0226ff462c43974455d87",
        "references": "87b2ae221fe6a1c0e607ea2a757cc383e94d7d6962e0b7ac4df23f7c63135aa6",
        "registry": "entries/models.json",
        "title": "Clean renders",
    },
    "styles": {
        "dataset": "styles",
        "archive": "styles",
        "inputs": "92320e61b3df88bbaa8d7641db8f59753b17870b451410af04758035ce269dd7",
        "references": "7c6f6d7e1d9d243de167bc62e88f17c86b92f890aa24b458b6a3dee406a7659d",
        "registry": "entries/styles/models.json",
        "title": "Other styles",
    },
    "stroke-chain": {
        "dataset": "stroke-chain",
        "archive": "stroke-chain",
        "inputs": "f7d6309334afe1e7e324750d8ec1112a828eb1fa21bc2a56b0ac0294abe26eb7",
        "references": "9efa608ded813436c987e2712e0f58ec950f5f633ff43c9b1c28052e49d42f67",
        "registry": "entries/stroke-chain/models.json",
        "title": "Stroke chains",
        "kind": "stroke-chain",
    },
}
METRICS = {
    "exact": "raw_exact",
    "sameAxis": "structural_match",
    "top5": "recall_at_5",
    "f1": "component_f1",
    "tree": "tree_edit_similarity",
}
EXPOSED_MODELS = frozenset({
    "ids-ocr v1.1-1221 (Kushim-Jiang)",
    "ids-ocr v1.1-1222 (Kushim-Jiang)",
    "ids-ocr v1.1-1223 (Kushim-Jiang)",
    "ids-ocr v1.1-1223-hand (Kushim-Jiang)",
})


def manifest(track, name):
    path = RESULTS / TRACKS[track]["dataset"] / "dataset" / f"{name}.jsonl"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != TRACKS[track][name]:
        raise ValueError(f"{path.name} differs from the v1 manifest")
    return data


def prepare(destination: Path, track="clean"):
    """Copy only verified competition pixels and the input manifest."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Choose a new directory: {destination}")
    inputs = manifest(track, "inputs")
    expected = {row["image"]: row["image_sha256"] for row in parse_jsonl(inputs, "inputs")}
    archive = RESULTS / TRACKS[track]["archive"] / "dataset" / "images.tar.gz"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging:
        dataset = Path(staging) / "dataset"
        (dataset / "images").mkdir(parents=True)
        (dataset / "inputs.jsonl").write_bytes(inputs)
        with tarfile.open(archive, "r|gz") as images:
            for member in images:
                if member.name not in expected or not member.isfile():
                    continue
                pixels = images.extractfile(member).read()
                if hashlib.sha256(pixels).hexdigest() != expected.pop(member.name):
                    raise ValueError(f"Corrupt image: {member.name}")
                (dataset / member.name).write_bytes(pixels)
        if expected:
            raise ValueError(f"Missing {len(expected)} images")
        dataset.rename(destination)


def zitools_labels():
    data = (ROOT / "zitools-lv1.tsv").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != ZITOOLS_SHA256:
        raise ValueError("zi.tools labels differ from the frozen lv1 subset")
    return dict(line.split("\t") for line in data.decode("utf-8").splitlines())


def score(path: Path, track="clean"):
    for name, digest in SCORER_HASHES.items():
        source = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(source).hexdigest() != digest:
            raise ValueError(f"{name} differs from the frozen leaderboard scorer")
    data = path.read_bytes()
    predictions = parse_jsonl(gzip.decompress(data) if path.suffix == ".gz" else data, path)
    for row in predictions:
        candidates = row.get("candidates")
        if not isinstance(candidates, list) or len(candidates) > 5:
            raise ValueError("Expected a list of at most five candidates per image")
        for candidate in candidates:
            text = candidate.get("text") if isinstance(candidate, dict) else None
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Each candidate needs a nonempty text string")
    inputs = parse_jsonl(manifest(track, "inputs"), "inputs")
    refs = parse_jsonl(manifest(track, "references"), "references")
    if TRACKS[track].get("kind") == "stroke-chain":
        result = score_stroke_chain(refs, predictions)
        return {
            "benchmark": STROKE_CHAIN_BENCHMARK_ID,
            "track": track,
            "images": result["images"],
            "glyphs": result["glyphs"],
            "characters": result["glyphs"],
            "predictions_sha256": hashlib.sha256(data).hexdigest(),
            "scores": {
                "exact": result["overall"]["exact"],
                "pure": result["splits"]["pure"]["exact"],
                "embedded": result["splits"]["embedded"]["exact"],
                "attested": result["origins"]["attested"]["exact"],
                "synthetic": result["origins"]["synthetic"]["exact"],
                "normalized": result["overall"]["normalized_exact"],
                "top5": result["overall"]["top5"],
                "chainSim": result["overall"]["chain_similarity"],
                "editSim": result["overall"]["edit_similarity"],
                "chainValid": result["overall"]["chain_valid"],
            },
            "breakdown": {
                "overall": result["overall"],
                "splits": result["splits"],
                "origins": result["origins"],
                "cells": result["cells"],
            },
        }
    result = score_runs(inputs, refs, {"entry": predictions})["runs"]["entry"]["aggregate"]
    return {
        "benchmark": "ids-ocr-v1",
        "comparison_id": COMPARISON_ID,
        "track": track,
        "images": result["sample_count"],
        "characters": result["character_count"],
        "predictions_sha256": hashlib.sha256(data).hexdigest(),
        "comparison": compare_sources(refs, predictions, zitools_labels()),
        "scores": {key: round(100 * result["scores"][metric]["character_macro"], 2)
                   for key, metric in METRICS.items()},
    }


def _order_entries(entries, key):
    clean = [e for e in entries if not e.get("overlap")]
    exposed = sorted(
        (e for e in entries if e.get("overlap")),
        key=lambda e: (-key(e), e["model"]),
    )
    return [
        *ranked(clean, key),
        *({**e, "rank": None} for e in exposed),
    ]


def standings(track="clean"):
    models = json.loads((ROOT / TRACKS[track]["registry"]).read_text(encoding="utf-8"))
    if not isinstance(models, dict) or not models:
        raise ValueError("Expected a nonempty model registry")
    entries = []
    for model, filename in models.items():
        if not model.strip() or not isinstance(filename, str):
            raise ValueError("Each registry entry needs a model name and a prediction path")
        path = (ROOT / filename).resolve()
        if not path.is_relative_to(ROOT) or not filename.endswith((".jsonl", ".jsonl.gz")) or path.relative_to(ROOT).as_posix() != filename:
            raise ValueError(f"Expected a relative JSONL path inside benchmark: {filename}")
        result = score(path, track)
        overlap = {"overlap": True} if model in EXPOSED_MODELS else {}
        if TRACKS[track].get("kind") == "stroke-chain":
            entries.append({"model": model, "path": filename, "sha256": result["predictions_sha256"],
                            **overlap, "scores": result["scores"], "breakdown": result["breakdown"]})
        else:
            entries.append({"model": model, "path": filename, "sha256": result["predictions_sha256"],
                            **overlap, "scores": result["scores"], "comparison": result["comparison"]})
    if TRACKS[track].get("kind") == "stroke-chain":
        return {"benchmark": STROKE_CHAIN_BENCHMARK_ID, "images": result["images"],
                "glyphs": result["glyphs"], "characters": result["glyphs"],
                "entries": _order_entries(entries, lambda e: e["scores"]["exact"])}
    return {"benchmark": result["benchmark"], "comparison_id": COMPARISON_ID, "images": result["images"],
            "characters": result["characters"],
            "entries": _order_entries(entries, lambda e: e["comparison"]["exact"]["either"])}


def table(board, *, v1=False):
    if board.get("benchmark") == STROKE_CHAIN_BENCHMARK_ID:
        columns = "Exact (lv1) | Pure | Embedded | Attested | Synthetic | Normalized | Chain sim | Valid #()"
        entries = board["entries"]
        keys = ("exact", "pure", "embedded", "attested", "synthetic", "normalized", "chainSim", "chainValid")
        rows = [entry["scores"] for entry in entries]
    elif v1:
        columns = "Exact | Same-axis structure | Top 5 | Component F1 | Tree similarity"
        entries = _order_entries(board["entries"], lambda e: e["scores"]["exact"])
        keys = METRICS
        rows = [entry["scores"] for entry in entries]
    else:
        columns = "Either source | zi.tools | BabelStone"
        entries = board["entries"]
        keys = ("either", "zitools", "babelstone")
        rows = [entry["comparison"]["exact"] for entry in entries]
    lines = [f"| Rank | Model · predictions | {columns} |",
             "| ---: | :--- |" + " ---: |" * len(keys)]
    ranked_rows = [row for entry, row in zip(entries, rows) if not entry.get("overlap")]
    best = {key: max((row[key] for row in ranked_rows), default=None) for key in keys}
    for entry, scores in zip(entries, rows):
        exposed = bool(entry.get("overlap"))
        cells = " | ".join(
            f"**{scores[key]:.2f}%**" if (not exposed and scores[key] == best[key]) else f"{scores[key]:.2f}%"
            for key in keys
        )
        rank_text = "—" if entry["rank"] is None else str(entry["rank"])
        suffix = " *(trained on test characters)*" if exposed else ""
        lines.append(f"| {rank_text} | [{entry['model']}]({entry['path']}){suffix} | {cells} |")
    return "\n".join(lines)


def build():
    boards = {track: standings(track) for track in TRACKS}
    tables = []
    for track, board in boards.items():
        title = TRACKS[track]["title"]
        if TRACKS[track].get("kind") == "stroke-chain":
            tables.append(f"### {title} · {board['images']:,} images · {board['glyphs']} glyphs (pure + embedded)")
            tables.append(table(board))
        else:
            tables.append(f"### {title} · {board['images']:,} images · {board['characters']} characters")
            tables.append(table(board))
            tables.append("<details>\n<summary>BabelStone v1</summary>\n\n" + table(board, v1=True) + "\n\n</details>")
    target = ROOT.parent / "demo/static/leaderboard-sources-v1.json"
    guide = ROOT / "LEADERBOARD.md"
    start, end = "<!-- standings -->", "<!-- /standings -->"
    text = guide.read_text(encoding="utf-8")
    if text.count(start) != 1 or text.count(end) != 1 or text.index(end) < text.index(start):
        raise ValueError("Expected one pair of standings markers in LEADERBOARD.md")
    before, rest = text.split(start)
    _, after = rest.split(end)
    target.write_text(json.dumps(boards, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    guide.write_text(before + start + "\n\n" + "\n\n".join(tables) + "\n\n" + end + after, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, argument in (("prepare", "destination"), ("score", "predictions")):
        sub = commands.add_parser(command)
        sub.add_argument(argument, type=Path)
        sub.add_argument("--track", choices=TRACKS, default="clean")
    commands.add_parser("build")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare(args.destination, args.track)
        elif args.command == "build":
            build()
        else:
            print(json.dumps(score(args.predictions, args.track), indent=2))
    except (OSError, ValueError, tarfile.TarError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
