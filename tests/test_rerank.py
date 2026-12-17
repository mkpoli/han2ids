import gzip
import json
from collections import Counter
from hashlib import sha256

import pytest
from PIL import Image

from benchmark.leaderboard import ROOT, manifest, parse_jsonl, score
from benchmark.rerank import rerank
from han2ids.rerank import RULE_TABLE, _rules, _tree, rerank_babelstone
from scripts.build_babelstone_reranker import learn, partition


def test_uses_parent_and_position_and_only_promotes_existing_candidates():
    zi, babel = "⿰王里", "⿰𤣩里"
    candidates = [zi, "⿰王甲", babel, babel]
    assert rerank_babelstone(candidates, text=str) == [babel, zi, "⿰王甲", babel]
    assert candidates == [zi, "⿰王甲", babel, babel]
    for unchanged in ([], [zi], [zi, "⿰王甲"], ["⿰里王", "⿰里𤣩"], ["⿰王", babel],
                      ["⿰王里日", babel], [zi, "⿱𤣩里"], ["⿰王里", "⿰王里"]):
        assert rerank_babelstone(unchanged, text=str) == unchanged


def test_support_counts_distinct_character_pairs_and_includes_identity_votes():
    a, b = _tree("⿱⿰王里⿰王里"), _tree("⿱⿰𤣩里⿰𤣩里")
    key = ("⿰", 0, "王")
    assert key not in learn([(a, b)] * 2)
    assert learn([(a, b)] * 3 + [(a, a)])[key] == ("𤣩", 3, 4)
    assert key not in learn([(a, b)] * 3 + [(a, a)] * 2)
    assert not learn([(_tree("⿰王里"), _tree("⿱𤣩里"))] * 3)
    assert _rules()[key] == "𤣩"


def test_neighboring_changes_and_unencoded_targets_do_not_supply_rules():
    source = _tree("⿰王里")
    for target in ("⿰𤣩甲", "⿰{39}里"):
        assert not learn([(source, _tree(target))] * 4)
    assert not any("{" in value for value in _rules().values())


def test_exclude_held_out_strings_on_either_side_after_unification():
    sources = {"a": "⿰日月", "b": "⿰王里", "c": "⿰木木", "d": "⿰日月", "e": "⿰木口"}
    targets = {**sources, "b": "⿰𤣩里", "e": "⿰𤣩里"}
    groups = dict(a="train", b="train", c="train", d="test", e="val")
    train, val = partition(sources, targets, groups.get)
    assert train == [(_tree("⿰木木"), _tree("⿰木木"))]
    assert val == [(_tree("⿰木口"), _tree("⿰𤣩里"))]
    assert not partition(sources, targets, groups.get, overrides={"d": "⿰木木"})[0]


def test_unsafe_depth_and_orphan_selectors_are_not_promoted():
    deep = ["⿾" * 509 + "⿰金木", "⿰釒木"]
    assert rerank_babelstone(deep, text=str) == deep
    assert _tree("⿻[1:]\ufe00木木") is None
    malformed = ["⿰金木", "\ufe00⿰釒木", "⿰釒木"]
    assert rerank_babelstone(malformed, text=str) == [malformed[2], *malformed[:2]]


def test_jsonl_keeps_error_rows_and_metadata():
    failed = dict(sample_id="error", status="error", candidates=[])
    first = dict(rank=1, text="⿰王里", score=0.8)
    other = dict(rank=2, text="⿰𤣩里", score=0.2)
    entry = dict(sample_id="ok", status="ok", candidates=[first, other], execution={"model": "fixture"})
    data = (json.dumps(failed) + "\n" + json.dumps(entry)).encode()
    result = parse_jsonl(rerank(data), "out")
    assert result == [failed, dict(entry, candidates=[dict(other, rank=1), dict(first, rank=2)])]
    for malformed in (data + b"\n" + data, data.replace(b'"rank": 2', b'"rank": 3'),
                      data.replace(b'"rank": 1', b'"rank": 1, "rank": 1')):
        with pytest.raises(ValueError):
            rerank(malformed)


@pytest.mark.parametrize("track", ["clean", "styles"])
def test_v013_fresh_run(track):
    from scripts.train_v9 import char_split

    refs = parse_jsonl(manifest(track, "references"), "refs")
    assert {char_split(row["char"]) for row in refs} == {"test"}

    run = json.loads((ROOT / "entries/han2ids-v013-babelstone.run.json").read_bytes())
    record = run["tracks"][track]
    assert record["manifest_sha256"] == sha256(manifest(track, "inputs")).hexdigest()
    assert run["files_sha256"]["src/han2ids/babelstone-rerank.tsv"] == sha256(RULE_TABLE.read_bytes()).hexdigest()
    raw = gzip.decompress((ROOT / "results/v013-babelstone" / f"{track}.jsonl.gz").read_bytes())
    assert record["inference_sha256"] == sha256(raw).hexdigest()
    ordered = rerank(raw)
    assert record["reranked_sha256"] == sha256(ordered).hexdigest()

    rows = parse_jsonl(ordered, "ordered")
    assert record["samples"] == len(rows) == len(refs)
    compact = []
    for row in rows:
        assert row["execution"] == {"device": "cuda", "warnings": []}
        assert row["status"] == "ok" and row["error"] is None
        candidates = [dict(rank=c["rank"], text=c["text"]) for c in row["candidates"]]
        assert len(candidates) == 5
        entry = dict(sample_id=row["sample_id"], status=row["status"], candidates=candidates)
        compact.append(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
    base = ROOT / "entries" if track == "clean" else ROOT / "entries/styles"
    published = (base / "han2ids-v013-babelstone.jsonl").read_bytes()
    assert "".join(compact).encode("utf-8") == published
    assert record["predictions_sha256"] == sha256(published).hexdigest()


@pytest.mark.parametrize("version,track,exact,fixed", [
    ("v013", "clean", 78.39, 30), ("v013", "styles", 87.37, 112),
    ("v014", "clean", 80.86, 30), ("v014", "styles", 87.89, 114),
])
def test_published_replay(version, track, exact, fixed, tmp_path):
    base = ROOT / "entries"
    if track == "styles":
        base /= track
    source = base / f"han2ids-{version}-zitools.jsonl"
    output = tmp_path / "reranked.jsonl"
    output.write_bytes(rerank(source.read_bytes()))
    published = (base / f"han2ids-{version}-babelstone.jsonl").read_bytes()
    assert published == output.read_bytes()
    before = parse_jsonl(source.read_bytes(), source)
    after = parse_jsonl(output.read_bytes(), output)
    refs = {r["sample_id"]: r["ids"] for r in parse_jsonl(manifest(track, "references"), "refs")}
    recovered = 0
    for old, new in zip(before, after, strict=True):
        assert old["sample_id"] == new["sample_id"]
        target = refs[old["sample_id"]]
        a, b = ([c["text"] for c in row["candidates"]] for row in (old, new))
        assert Counter(a) == Counter(b)
        if a[0] == target:
            assert b[0] == target
        elif b[0] == target:
            recovered += 1
    assert recovered == fixed
    assert score(output, track)["scores"]["exact"] == exact


def test_reader_keeps_raw_alternatives_and_confidence(monkeypatch):
    from han2ids import infer

    reader = infer.Han2IDS.__new__(infer.Han2IDS)
    reader.device = "cpu"
    reader.model = infer.torch.nn.Identity()
    reader.itos = []
    reader.loaded_adapters = {}
    reader.route_tensors = lambda batch: [None] * len(batch)
    reader.prefix_tokens = {"<babel>": 4, "<zitools>": 5}
    prefixes = []

    def beam(model, views, itos, **kw):
        prefixes.append(kw["prefix_token"])
        return [[("⿰王里", 0.8), ("⿰𤣩里", 0.2)] for _ in views[0]]

    monkeypatch.setattr(infer, "generate_beam_batch", beam)
    image = Image.new("L", (32, 32), 255)
    assert reader.read_topk(image)[0].ids == "⿰王里"
    readings = reader.read_topk(image, babelstone_rerank=True)
    assert [(r.ids, r.confidence) for r in readings] == [("⿰𤣩里", 0.2), ("⿰王里", 0.8)]
    assert prefixes == [4, 5]
    for kwargs in ({"k": 1}, {"merge": True}, {"dialect": "zitools"}):
        with pytest.raises(ValueError):
            reader.read_topk(image, babelstone_rerank=True, **kwargs)
    del reader.prefix_tokens["<zitools>"]
    with pytest.raises(ValueError, match="prefix"):
        reader.read_topk(image, babelstone_rerank=True)


def test_cli_requests_raw_beams_and_keeps_metadata(monkeypatch, tmp_path, capsys):
    from han2ids import cli
    from han2ids.infer import Reading

    path = tmp_path / "glyph.png"
    Image.new("L", (8, 8)).save(path)

    class Reader:
        prefix_tokens = {"<zitools>": 5}

        def read_topk(self, image, **kwargs):
            assert image.size == (8, 8)
            assert kwargs == dict(k=5, tta=False, dialect="raw", babelstone_rerank=True)
            return [Reading("⿰𤣩里", 0.2, "em", True), Reading("⿰王里", 0.8, "em", True)]

    monkeypatch.setattr(cli, "Han2IDS", lambda *a, **kw: Reader())
    args = [str(path), "--json", "--no-tta", "--rerank-babelstone"]
    with pytest.raises(SystemExit):
        cli.main(args)
    assert cli.main([*args, "--top-k", "5"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert (result["rerank"], result["prefix"]) == ("babelstone", "<zitools>")
    assert [r["confidence"] for r in result["readings"]] == [0.2, 0.8]
    assert result["readings"][0]["ids"] == "⿰𤣩里"
