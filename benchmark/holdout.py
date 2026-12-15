"""Build and score the private IDS OCR v2 evaluation set."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import gzip
import io
import json
from pathlib import Path
import secrets
import tarfile
import tempfile

from PIL import Image

from . import review
from .ids_evaluator import ARITY, evaluate, parse_ids
from .leaderboard import ROOT, RESULTS, SCORER_HASHES, TRACKS, manifest
from .legacy import canonical, prepare_output, publish
from .score import candidates_for, parse_jsonl, score_runs

TRACK_NAMES = ("rare", "historical", "scan", "handwriting")
VERSION = "ids-ocr-v2"
PUBLIC_FILES = {
    "clean/dataset/images.tar.gz": "3d617946c3d52e7a21608282a38fa236151d5b1c1e10dde462fb5b11866130ab",
    "clean/dataset/references.jsonl.gz": "78ea9ab0694b3c8c6fcb455e8e7b21d27921461e9b59725973f8ab41ad65edfa",
    "styles/dataset/images.tar.gz": "f7acd5c0b5f63444382a26cabacbb1485c466eed747f2b40b1dea63b19835551",
    "reviewed/dataset/inputs.jsonl": "aa35c261c64c01be0451c337e60c8eebab6c99b25af6a8e34b359d28eb344e8a",
    "reviewed/dataset/references.jsonl": "3627f9a892005f34a4a214c5c645791de68559465224b60b3e4651a925f34cc4",
}

METRICS = ("raw_exact", "structural_match", "recall_at_5", "structural_recall_at_5",
           "component_f1", "tree_edit_similarity")


def _rows(rows):
    return b"".join(canonical(row) + b"\n" for row in rows)


@lru_cache(maxsize=1)
def _public():
    for name, expected in PUBLIC_FILES.items():
        if review.digest((RESULTS / name).read_bytes()) != expected:
            raise ValueError(f"unexpected public dataset file: {name}")
    chars, hashes = set(), set()
    for track in (*TRACKS, "reviewed"):
        for name in ("inputs", "references"):
            raw = (manifest(track, name) if track in TRACKS else
                   (RESULTS / "reviewed/dataset" / f"{name}.jsonl").read_bytes())
            for row in parse_jsonl(raw, name):
                if name == "inputs":
                    hashes.add(row["image_sha256"])
                else:
                    chars.add(row["char"])
    # Check normalized pixels too, including the full public development archive.
    for track in TRACKS.values():
        archive = RESULTS / track["archive"] / "dataset/images.tar.gz"
        with tarfile.open(archive, "r|gz") as images:
            for member in images:
                if member.isfile() and member.name.endswith(".png"):
                    hashes.add(_pixel_hash(_rgb(images.extractfile(member).read())))
    return frozenset(chars), frozenset(hashes)


@lru_cache(maxsize=1)
def _development():
    with gzip.open(RESULTS / "clean/dataset/references.jsonl.gz") as refs:
        return frozenset(json.loads(line)["char"] for line in refs)


def _exclusions(allow_development_characters):
    chars, hashes = _public()
    blocked = set(chars)
    if not allow_development_characters:
        blocked.update(_development())
    return blocked, set(hashes)


def _eligible(ids):
    return (ids[0] in ARITY and parse_ids(ids).status == "valid"
            and evaluate(ids, [ids], tree_edit=True).tree_edit_status == "valid")


def _rgb(data):
    """Strip metadata and palette differences, preserving the glyph on white."""
    with Image.open(io.BytesIO(data)) as src:
        rgb = src.convert("RGBA")
        paper = Image.new("RGB", rgb.size, "white")
        paper.paste(rgb, mask=rgb.getchannel("A"))
    return paper


def _blank(paper):
    return all(lo == hi for lo, hi in paper.getextrema())


def _pixel_hash(paper):
    return review.digest(canonical(paper.size) + paper.tobytes())


def _pixels(paper):
    stream = io.BytesIO()
    paper.save(stream, "PNG")
    return stream.getvalue()


def _write_input(directory, key, pixels):
    image = f"images/{key}.png"
    (directory / image).write_bytes(pixels)
    return dict(sample_id=key, image=image, image_sha256=review.digest(pixels))


def _private_destination(path, source):
    if any((parent / ".git").exists() for parent in path.resolve().parents):
        raise ValueError("private datasets must stay outside the checkout")
    if path.resolve().is_relative_to(source.resolve()):
        raise ValueError("output must be outside the source directory")
    return prepare_output(path)


def prepare(source: Path, out: Path, per_track: int, *, allow_development_characters=False):
    """Randomize sample identifiers and separate source provenance from the review packet."""
    if per_track < 1:
        raise ValueError("per-track must be positive")
    dest = _private_destination(out, source)
    seen_chars, seen_hashes = _exclusions(allow_development_characters)
    rng = secrets.SystemRandom()
    selected = []
    sources = {}
    with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
        root = Path(staging)
        (root / "images").mkdir()
        for track in TRACK_NAMES:
            folder, inputs, labels, by_id, refs, _ = review._source(source / track)
            sources[track] = dict(inputs_sha256=review.digest(inputs), references_sha256=review.digest(labels))
            rng.shuffle(refs)
            count = 0
            for ref in refs:
                char, ids = ref["char"], ref["ids"]
                if char in seen_chars or not _eligible(ids):
                    continue
                original = by_id[ref["sample_id"]]
                data = review._image(folder, original)
                paper = _rgb(data)
                if _blank(paper):
                    continue
                hashes = {review.digest(data), _pixel_hash(paper)}
                if not hashes.isdisjoint(seen_hashes):
                    continue
                seen_chars.add(char)
                seen_hashes.update(hashes)
                key = secrets.token_hex(32)
                entry = _write_input(root, key, _pixels(paper))
                label = dict(sample_id=key, char=char, ids=ids, font=str(ref["font"]),
                             track=track, source_id=ref["sample_id"], source_sha256=review.digest(data))
                selected.append((entry, label))
                count += 1
                if count == per_track:
                    break
            if count != per_track:
                raise ValueError(f"{track}: only {count} eligible unique glyphs")
        rng.shuffle(selected)
        inputs = _rows(i for i, _ in selected)
        labels = _rows(r for _, r in selected)
        (root / "inputs.jsonl").write_bytes(inputs)
        (root / "references.jsonl").write_bytes(labels)
        (root / "selection.json").write_bytes(canonical(dict(per_track=per_track, sources=sources)))
        (root / "review.jsonl").write_bytes(_review_labels(r for _, r in selected))
        packet = review.digest(inputs + labels)
        form = dict(packet_sha256=packet, reviewer_id="", kind="",
                    decisions={i["sample_id"]: None for i, _ in selected})
        (root / "form.json").write_text(json.dumps(form, indent=2) + "\n")
        publish(root, dest)
    return dict(packet_sha256=packet, candidates=len(selected))


def _review_labels(refs):
    return _rows(dict(sample_id=r["sample_id"], ids=r["ids"]) for r in refs)


def _read_form(path, packet_hash, keys):
    data = path.read_bytes()
    form = review._json(data)
    if not isinstance(form, dict) or set(form) != {"packet_sha256", "reviewer_id", "kind", "decisions"}:
        raise ValueError("unexpected review form")
    if form["packet_sha256"] != packet_hash:
        raise ValueError("review packet hash mismatch")
    if (not isinstance(form["reviewer_id"], str) or not review.REVIEWER.fullmatch(form["reviewer_id"])
            or form["kind"] not in ("screening", "human")):
        raise ValueError("expected reviewer ID and review kind")
    answers = form["decisions"]
    if (not isinstance(answers, dict) or answers.keys() != keys
            or any(v not in ("accept", "reject", "uncertain") for v in answers.values())):
        raise ValueError("complete every decision for this packet")
    return form, review.digest(data)


def _scorer():
    files = (*SCORER_HASHES, "holdout.py", "review.py", "legacy.py", "subset.py")
    hashes = {name: review.digest((ROOT / name).read_bytes().replace(b"\r\n", b"\n")) for name in files}
    for name, expected in SCORER_HASHES.items():
        if hashes[name] != expected:
            raise ValueError("unexpected scoring code")
    return hashes


def seal(packet: Path, reviews, out: Path, *, human_reviewers=(), allow_development_characters=False):
    """Retain unanimous approvals and pin the exact inputs, labels and review records."""
    scorer = _scorer()
    dest = _private_destination(out, packet)
    folder, inputs, labels, by_id, refs, _ = review._source(packet)
    packet_hash = review.digest(inputs + labels)
    if (folder / "review.jsonl").read_bytes() != _review_labels(refs):
        raise ValueError("review labels differ from packet")
    selection = (folder / "selection.json").read_bytes()
    if len(reviews) != 2:
        raise ValueError("two independent reviews required")
    forms, hashes = zip(*(_read_form(path, packet_hash, by_id.keys()) for path in reviews))
    if forms[0]["reviewer_id"] == forms[1]["reviewer_id"]:
        raise ValueError("distinct reviewer IDs required")
    if human_reviewers and (set(human_reviewers) != {f["reviewer_id"] for f in forms}
                            or any(f["kind"] != "human" for f in forms)):
        raise ValueError("human reviewer roster does not match attestations")
    status = "human-reviewed" if human_reviewers else "screened"
    chars, fingerprints = _exclusions(allow_development_characters)
    counts = Counter()
    selected, references = [], []
    with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
        root = Path(staging)
        blind = root / "blind"
        (blind / "images").mkdir(parents=True)
        for ref in refs:
            key, track, ids = ref["sample_id"], ref["track"], ref["ids"]
            row = by_id[key]
            if (track not in TRACK_NAMES or len(key) != 64 or any(c not in "0123456789abcdef" for c in key)
                    or row["image"] != f"images/{key}.png"):
                raise ValueError("invalid track or opaque image identifier")
            data = review._image(folder, row)
            paper = _rgb(data)
            if _blank(paper):
                raise ValueError("blank image")
            checks = {_pixel_hash(paper), ref["source_sha256"]}
            if ref["char"] in chars or not checks.isdisjoint(fingerprints):
                raise ValueError("duplicate or public character or image")
            chars.add(ref["char"])
            fingerprints.update(checks)
            if not all(form["decisions"][key] == "accept" for form in forms):
                continue
            if not _eligible(ids):
                raise ValueError("unscorable reference")
            counts[track] += 1
            selected.append(_write_input(blind, key, _pixels(paper)))
            references.append(dict(sample_id=key, char=ref["char"], ids=ids, track=track,
                                   review_status=status))
        if set(counts) != set(TRACK_NAMES):
            raise ValueError("every track needs unanimous approvals")
        inputs, labels = _rows(selected), _rows(references)
        (blind / "inputs.jsonl").write_bytes(inputs)
        (root / "references.jsonl").write_bytes(labels)
        overlap = sum(r["char"] in _development() for r in references)
        commitment = canonical(dict(benchmark=VERSION, tracks=counts, review_status=status,
                                    development_characters=overlap, selection_sha256=review.digest(selection),
                                    packet_sha256=packet_hash, reviews_sha256=sorted(hashes),
                                    inputs_sha256=review.digest(inputs), references_sha256=review.digest(labels),
                                    scorer=scorer)) + b"\n"
        (root / "commitment.json").write_bytes(commitment)
        publish(root, dest)
    return dict(commitment_sha256=review.digest(commitment), tracks=counts,
                development_characters=overlap, review_status=status)


def score(dataset: Path, commitment: str, predictions: Path):
    """Compute private aggregate percentages for the moderator."""
    raw = (dataset / "commitment.json").read_bytes()
    if review.digest(raw) != commitment:
        raise ValueError("incorrect commitment")
    pinned = review._json(raw)
    if pinned["benchmark"] != VERSION or pinned["scorer"] != _scorer():
        raise ValueError("unexpected benchmark version or scorer")
    blind = dataset / "blind"
    inputs = (blind / "inputs.jsonl").read_bytes()
    labels = (dataset / "references.jsonl").read_bytes()
    if review.digest(inputs) != pinned["inputs_sha256"] or review.digest(labels) != pinned["references_sha256"]:
        raise ValueError("dataset hash mismatch")
    entries, _ = review._rows(inputs, "inputs")
    refs, _ = review._rows(labels, "references")
    expected = {"images", "inputs.jsonl", *(r["image"] for r in entries)}
    if (blind.is_symlink() or {str(p.relative_to(blind)) for p in blind.rglob("*")} != expected
            or any(p.is_symlink() for p in blind.rglob("*"))):
        raise ValueError("unexpected files in blind dataset")
    for row in entries:
        review._image(blind.resolve(), row)
    limit = 32768 * len(entries)
    with predictions.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("submission exceeds 32 KiB per image on average")
    rows, _ = review._rows(data, "predictions")
    for row in rows:
        if set(row) != {"sample_id", "status", "candidates"}:
            raise ValueError("unexpected prediction fields")
        candidates = candidates_for(row)
        if any(set(c) != {"rank", "text"} for c in row["candidates"]):
            raise ValueError("unexpected candidate fields")
        if (len(candidates) > 5 or any(not text.strip() or len(text) > 512
                                       or any(0xD800 <= ord(c) <= 0xDFFF for c in text) for text in candidates)):
            raise ValueError("expected at most five nonempty candidates of up to 512 characters")
    # Group by track using the frozen scorer's existing stratification.
    run = score_runs(entries, [dict(r, font=r["track"]) for r in refs], {"entry": rows})
    groups = run["runs"]["entry"]["aggregate"]["per_font"]
    if {k: g["sample_count"] for k, g in groups.items()} != pinned["tracks"] or set(groups) != set(TRACK_NAMES):
        raise ValueError("track counts differ from the commitment")
    values = {t: {m: 100 * groups[t]["scores"][m]["character_macro"] for m in METRICS} for t in TRACK_NAMES}
    means = {m: round(sum(v[m] for v in values.values()) / len(values), 2) for m in METRICS}
    return dict(benchmark=VERSION, commitment_sha256=commitment, review_status=pinned["review_status"],
                development_characters=pinned["development_characters"],
                predictions_sha256=review.digest(data), counts=pinned["tracks"], track_macro=means,
                tracks={t: {m: round(v, 2) for m, v in scores.items()} for t, scores in values.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for handler in (prepare, seal, score):
        command = commands.add_parser(handler.__name__, help=handler.__doc__)
        command.set_defaults(handler=handler)
        if handler != score:
            command.add_argument("--out", type=Path, required=True)
            command.add_argument("--allow-development-characters", action="store_true",
                                 help="permit other images of development characters outside v1 competition tracks")
        if handler == prepare:
            command.add_argument("--source", type=Path, required=True)
            command.add_argument("--per-track", type=int, required=True)
        elif handler == seal:
            command.add_argument("--packet", type=Path, required=True)
            command.add_argument("--reviews", type=Path, nargs=2, required=True)
            command.add_argument("--human-reviewers", nargs=2, metavar="ID",
                                 help="attest both human reviewer identities after independent verification")
        else:
            command.add_argument("--dataset", type=Path, required=True)
            command.add_argument("--commitment", required=True)
            command.add_argument("--predictions", type=Path, required=True)
    args = vars(parser.parse_args())
    handler = args.pop("handler")
    print(json.dumps(handler(**args), indent=2))


if __name__ == "__main__":
    main()
