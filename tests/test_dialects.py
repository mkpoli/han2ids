"""Tests for superset IDS tokenization/grammar and selective dialect export."""
import pytest

from han2ids.dialects import DIALECTS, convert_dialect, validate_atlas_ids
from han2ids.grammar import operator_arity, valid_ids
from han2ids.infer import Reading
from han2ids.tokenizer import split


def test_superset_tokenizer_and_grammar():
    seq = "⿻[1:]亅⿱⿻𠃊一八"
    assert split(seq) == ["⿻[1:]", "亅", "⿱", "⿻", "𠃊", "一", "八"]
    assert operator_arity("⿻[1:]") == 2
    assert operator_arity("⿲[0]") == 3
    assert operator_arity("⿰\U000E0100") is None
    assert valid_ids(seq)
    assert valid_ids("⿱丿⿹#(-𠃌㇉)一")
    assert valid_ids("⿰亻{53}")
    assert valid_ids("⿰亻&CDP-8964;")
    assert not valid_ids("⿰\U000E0100木木")


def test_zitools_dialect_normalization_and_sanitization():
    assert convert_dialect("⿰𤣩里", "zitools") == "⿰王里"
    assert convert_dialect("⿱⺮夭", "zitools") == "⿱𥫗夭"
    assert convert_dialect("⿺⻌臱", "zitools") == "⿺辶臱"
    assert convert_dialect("⿰牜勿", "zitools") == "⿰牛勿"
    assert convert_dialect("⿰𩙿反", "zitools") == "⿰飠反"
    assert convert_dialect("⿱共⺗", "zitools") == "⿱共㣺"
    assert convert_dialect("⿱丿⿹#(-𠃌㇉)一", "zitools") == "⿱丿⿹#(-𠃌㇉)一"
    assert convert_dialect("⿻[1:]亇⺕", "zitools") == "⿻[1:]亇⺕"
    # Non-zi.tools unencoded references never leak out
    assert convert_dialect("⿰亻&CDP-8964;", "zitools") == "⿰亻？"
    assert convert_dialect("⿰亻{123}", "zitools") == "⿰亻？"
    with pytest.raises(ValueError):
        convert_dialect("⿰亻&CDP-8964;", "zitools", strict=True)
    with pytest.raises(ValueError):
        convert_dialect("⿰亻{123}", "zitools", strict=True)


def test_unicode_and_chise_dialects():
    assert convert_dialect("⿻[1:]亇⺕", "unicode") == "⿻亇⺕"
    assert convert_dialect("⿱丿⿹#(-𠃌㇉)一", "unicode") == "⿱丿⿹？一"
    assert convert_dialect("⿰亻&CDP-8964;", "chise") == "⿰亻&CDP-8964;"
    assert convert_dialect("⿰亻{53}", "chise") == "⿰亻？"
    assert convert_dialect("⿵門鄕\U000E0102", "raw") == "⿵門鄕\U000E0102"
    assert convert_dialect("⿵門鄕\U000E0102", "unified") == "⿵門鄉"
    assert convert_dialect("⿵門鄕\U000E0102", "zitools") == "⿵門鄉"
    with pytest.raises(ValueError):
        convert_dialect("⿰亻{53}", "babelstone")


def test_reading_as_dialect():
    r = Reading(ids="⿰𤣩里", confidence=0.95, variant="em", valid=True)
    assert r.as_dialect("raw") == "⿰𤣩里"
    assert r.as_dialect("zitools") == "⿰王里"
    assert r.as_dialect("atlas") == "⿰王里"
    for d in DIALECTS:
        assert isinstance(r.as_dialect(d), str)
    with pytest.raises(ValueError):
        r.as_dialect("unknown")


def test_atlas_dialect_and_validator():
    assert convert_dialect("⿰𤣩&X-00053;", "atlas") == "⿰王&X-00053;"
    assert convert_dialect("⿱丿⿹#(-𠃌㇉)一", "atlas") == "⿱丿⿹#(-𠃌㇉)一"
    assert convert_dialect("⿻[1:]亇⺕", "atlas") == "⿻[1:]亇⺕"
    assert convert_dialect("⿵門鄕\U000E0102", "atlas") == "⿵門鄕\U000E0102"
    # Ultra-fine database-backed component qualifiers preserved in atlas, stripped on coarser dialects
    assert convert_dialect("⿱艹[ucv:152.2,pos:T]早", "atlas") == "⿱艹[ucv:152.2,pos:T]早"
    assert convert_dialect("⿰𤣩[form:hookless]里", "atlas") == "⿰王[form:hookless]里"
    assert convert_dialect("⿱&X-00067;[var:2]灬", "atlas") == "⿱&X-00067;[var:2]灬"
    assert convert_dialect("⿱艹[ucv:152.2,pos:T]早", "zitools") == "⿱艹早"
    assert convert_dialect("⿱艹[ucv:152.2,pos:T]早", "unicode") == "⿱艹早"
    assert convert_dialect("⿰亻{53}", "atlas") == "⿰亻？"
    assert convert_dialect("⿰亻&CDP-8964;", "atlas") == "⿰亻？"
    assert convert_dialect("⿰亻&X-53;", "atlas") == "⿰亻？"
    with pytest.raises(ValueError):
        convert_dialect("⿰亻{53}", "atlas", strict=True)
    with pytest.raises(ValueError):
        convert_dialect("⿰亻&CDP-8964;", "atlas", strict=True)

    for good in (
        "⿱&X-00067;灬",
        "⿱&X-00067;[var:2]灬",
        "⿱艹[ucv:152.2,pos:T]早",
        "⿻[1:]亅⿱⿻𠃊一八",
        "⿱丿⿹#(-𠃌㇉)一",
        "#(-)[f:02]",
        "⿵門鄕\U000E0102",
    ):
        ok, errs = validate_atlas_ids(good)
        assert ok and not errs, (good, errs)

    for bad in (
        "", "⿰亻{53}", "⿰亻&CDP-8964;", "⿰亻&X-53;", "⿰亻？", "⿰木",
        "⿰\U000E0100木木", "⿰[1:]木木", "⿱艹[bad]早",
        "⿰木#(abc)", "⿰木d", "⿰木.",
    ):
        ok, errs = validate_atlas_ids(bad)
        assert not ok and errs, (bad, errs)

    # Unsupported references with trailing variation selectors must still be rejected/replaced
    assert convert_dialect("⿰亻&CDP-8964;\uFE00", "atlas") == "⿰亻？"
    assert convert_dialect("⿰亻{53}\uFE00", "atlas") == "⿰亻？"
    with pytest.raises(ValueError):
        convert_dialect("⿰亻&CDP-8964;\uFE00", "atlas", strict=True)
    with pytest.raises(ValueError):
        convert_dialect("⿰亻{53}\uFE00", "atlas", strict=True)

    # Qualified components preserve variant unification in unified and coarser dialects
    assert convert_dialect("⿵門鄕[f:02]", "unified") == "⿵門鄉[f:02]"
    assert convert_dialect("⿵門鄕\U000E0102[f:02]", "unified") == "⿵門鄉[f:02]"
    assert convert_dialect("⿵門鄕[f:02]", "zitools") == "⿵門鄉"
