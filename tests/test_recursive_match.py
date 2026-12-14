from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from bench_basic_hanzi import atomic_leaves, leaf_f1, match_recursive, recursive_forms


MINI_IDS = {
    "照": ["⿱昭灬"],
    "昭": ["⿰日召"],
    "召": ["⿱刀口"],
    "明": ["⿰日月"],
}


def test_recursive_forms_expands_all_depths():
    forms = recursive_forms("照", MINI_IDS, max_depth=3)
    assert forms["⿱昭灬"] == 1
    assert forms["⿱⿰日召灬"] == 2
    assert forms["⿱⿰日⿱刀口灬"] == 3


def test_match_recursive_accepts_every_valid_depth_and_rejects_dropped_component():
    ok1, d1, f1_1 = match_recursive("⿱昭灬", "照", MINI_IDS)
    assert ok1 and d1 == 1 and f1_1 == 1.0

    ok2, d2, f1_2 = match_recursive("⿱⿰日召灬", "照", MINI_IDS)
    assert ok2 and d2 == 2 and f1_2 == 1.0

    ok3, d3, f1_3 = match_recursive("⿱⿰日⿱刀口灬", "照", MINI_IDS)
    assert ok3 and d3 == 3 and f1_3 == 1.0

    # v0.7 regression on yhg009r: 日 -> 𠃊
    ok_bad, d_bad, f1_bad = match_recursive("⿱⿰𠃊召灬", "照", MINI_IDS)
    assert not ok_bad and d_bad is None
    assert 0.5 < f1_bad < 1.0


def test_atomic_leaves():
    assert atomic_leaves("照", MINI_IDS) == ["日", "刀", "口", "灬"]
    assert leaf_f1("⿱⿰日召灬", "照", MINI_IDS) == 1.0
