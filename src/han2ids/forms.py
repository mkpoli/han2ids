"""Printed forms of a component and the unified reading that folds them together."""
from __future__ import annotations

from pathlib import Path

from .tokenizer import COMP_QUAL, selector, split

_IDC_STARTS = frozenset("⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻⿼⿽⿾⿿〾㇯")

UNIFIED: dict[str, str] = {}
for line in (Path(__file__).with_name("unified-forms.tsv")).read_text(encoding="utf-8").splitlines():
    if line and not line.startswith("#"):
        form, unified = line.split("\t")[:2]
        UNIFIED[form] = unified


def unify(text: str) -> str:
    """The reading with each printed form replaced by the component that stands for it."""
    out: list[str] = []
    for token in split(text):
        m = COMP_QUAL.search(token)
        if m and m.end() == len(token) and token[0] not in _IDC_STARTS:
            head, qual = token[:m.start()], m.group()
        else:
            head, qual = token, ""
        norm = UNIFIED.get(head) or "".join(char for char in head if not selector(char))
        out.append(norm + qual)
    return "".join(out)
