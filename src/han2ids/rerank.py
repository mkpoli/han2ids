"""Choose a BabelStone spelling from a zi.tools beam, preserving every candidate."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Callable, Sequence, TypeVar

from .forms import unify
from .tokenizer import selector, split
from .tree import ARITY, parse, render

T = TypeVar("T")
RULE_TABLE = Path(__file__).with_name("babelstone-rerank.tsv")


def _tree(text: str):
    # Reject orphan selectors before unification can silently erase them.
    if any(selector(c) and (i == 0 or selector(text[i - 1]) or text[i - 1] in ARITY
                            or text[i - 1] in "]});") for i, c in enumerate(text)):
        return None
    tokens = split(unify(text))
    if len(tokens) > 128:
        return None
    try:
        node, end = parse(tokens)
    except (IndexError, RecursionError):
        return None
    return node if end == len(tokens) and isinstance(node, tuple) else None


@lru_cache(maxsize=1)
def _rules():
    table = {}
    for line in RULE_TABLE.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        operator, slot, source, target, _support, _total = line.split("\t")
        key = operator, int(slot), source
        if key in table:
            raise ValueError("duplicate component rule")
        table[key] = target
    return table


def _preferred(node, rules) -> str:
    if isinstance(node, str):
        return node
    operator, children = node
    parts = [operator]
    for slot, child in enumerate(children):
        # A whole-subtree match takes precedence over its descendants.
        target = rules.get((operator, slot, render(child)))
        parts.append(target if target is not None else _preferred(child, rules))
    return "".join(parts)


def rerank_babelstone(candidates: Sequence[T], *, text: Callable[[T], str]) -> list[T]:
    """Promote the first matching alternative without changing text, scores or ties.

    Pass zi.tools candidates in descending beam order. The model's original
    confidence stays attached to each object and may no longer be monotonic.
    """
    result = list(candidates)
    if len(result) < 2:
        return result
    top = text(result[0])
    if len(top) > 512:
        return result
    tree = _tree(top)
    if tree is None:
        return result
    preferred = _preferred(tree, _rules())
    if preferred == unify(top):
        return result
    for index, candidate in enumerate(result[1:], 1):
        alternative = text(candidate)
        if len(alternative) <= 512 and unify(alternative) == preferred and _tree(alternative) is not None:
            result.insert(0, result.pop(index))
            break
    return result
