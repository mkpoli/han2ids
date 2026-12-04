"""Tests for superset IDS tokenization/grammar and selective dialect export."""
import pytest

from han2ids.dialects import DIALECTS, convert_dialect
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


def test_unicode_chise_babelstone_dialects():
    assert convert_dialect("⿻[1:]亇⺕", "unicode") == "⿻亇⺕"
    assert convert_dialect("⿱丿⿹#(-𠃌㇉)一", "unicode") == "⿱丿⿹？一"
    assert convert_dialect("⿰亻&CDP-8964;", "chise") == "⿰亻&CDP-8964;"
    assert convert_dialect("⿰亻{53}", "chise") == "⿰亻？"
    assert convert_dialect("⿰亻{53}", "babelstone") == "⿰亻{53}"
    assert convert_dialect("⿰亻&CDP-8964;", "babelstone") == "⿰亻？"
    assert convert_dialect("⿵門鄕\U000E0102", "raw") == "⿵門鄕\U000E0102"
    assert convert_dialect("⿵門鄕\U000E0102", "unified") == "⿵門鄉"
    assert convert_dialect("⿵門鄕\U000E0102", "zitools") == "⿵門鄉"


def test_reading_as_dialect():
    r = Reading(ids="⿰𤣩里", confidence=0.95, variant="em", valid=True)
    assert r.as_dialect("raw") == "⿰𤣩里"
    assert r.as_dialect("zitools") == "⿰王里"
    for d in DIALECTS:
        assert isinstance(r.as_dialect(d), str)
    with pytest.raises(ValueError):
        r.as_dialect("unknown")
