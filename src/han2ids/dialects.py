"""Selective IDS dialect conversion from the maximally expressive internal form.

han2ids parses a superset IDS representation (standard Unicode IDC operators,
parameterized operators such as ``⿻[1:]``, variation selectors, stroke chains
``#(...)``, and external unencoded references ``{n}`` / ``&CDP-...;``) and exports
cleanly into the target dialect requested by a downstream consumer.
"""
from __future__ import annotations

import re

from .forms import unify
from .grammar import operator_arity
from .tokenizer import split

DIALECTS = ("raw", "unified", "unicode", "zitools", "chise", "babelstone")

_BRACKET_SUFFIX = re.compile(r"\[[^\[\]]+\]$")
_IS_STROKE_CHAIN = re.compile(r"^#\([^()]+\)$")
_IS_CHISE_ENTITY = re.compile(r"^&[A-Za-z0-9+_-]+;$")
_IS_BRACE_REF = re.compile(r"^\{[^{}]+\}$")

# Attested BabelStone / CJK Radical Supplement tokens that have zero occurrences in
# yi-bai/ids lv1 mapped to their attested yi-bai/ids lv1 canonical component tokens.
ZITOOLS_CANONICAL_COMPONENTS: dict[str, str] = {
    "㇒": "丿",
    "㐅": "乂",
    "⺄": "㇈",
    "𤣩": "王",
    "牜": "牛",
    "𩙿": "飠",
    "𠆢": "人",
    "𠘨": "几",
    "⺮": "𥫗",
    "⺗": "㣺",
    "⻌": "辶",
    "⻍": "辶",
    "⻎": "辶",
    "⻖": "阝",
    "⻏": "阝",
    "⻕": "阝",
    "⺡": "氵",
    "⺨": "犭",
    "⺾": "艹",
    "⺍": "⺌",
    "⺐": "尢",
    "⺳": "罒",
    "⻂": "衤",
    "⻃": "覀",
    "⻊": "足",
    "⻗": "雨",
    "⻟": "飠",
    "⻠": "飠",
    "⻡": "食",
    "⻣": "骨",
    "⻤": "鬼",
}


def _strip_op_params(token: str) -> str:
    if operator_arity(token) is not None and "[" in token:
        return _BRACKET_SUFFIX.sub("", token)
    return token


def _handle_disallowed(token: str, dialect: str, *, strict: bool, placeholder: str) -> str:
    if strict:
        raise ValueError(f"Token {token!r} is not representable in dialect {dialect!r}")
    return placeholder


def convert_dialect(
    ids: str,
    dialect: str = "raw",
    *,
    strict: bool = False,
    placeholder: str = "？",
) -> str:
    """Convert an IDS string from the internal superset form into *dialect*.

    Dialects:
    - ``raw``: unchanged lossless output (preserves IVS, ``#(...)``, ``[...]``, ``{...}``, ``&...;``).
    - ``unified``: folds printed-form IVS/variants via :func:`han2ids.forms.unify`.
    - ``unicode``: pure Unicode IDS only (strips IVS and ``[...]`` params; no ``#(...)``, ``&...;``, ``{...}``).
    - ``zitools``: ``yi-bai/ids`` / zi.tools dialect (preserves ``#(...)`` and ``[...]``,
      normalizes BabelStone/CJK-radical tokens to canonical ``yi-bai/ids`` components,
      and disallows ``&CDP-...;`` / ``&X-...;`` / ``{n}`` entities).
    - ``chise``: strips ``[...]`` params and ``#(...)``/``{n}``, preserves ``&...;`` entities.
    - ``babelstone``: strips ``[...]`` params and ``#(...)``/``&...;``, preserves ``{n}`` refs.
    """
    if dialect not in DIALECTS:
        raise ValueError(f"Unknown dialect {dialect!r}; expected one of {', '.join(DIALECTS)}")
    if dialect == "raw":
        return ids
    if dialect == "unified":
        return unify(ids)

    base = unify(ids)
    out: list[str] = []
    for tok in split(base):
        is_op = operator_arity(tok) is not None
        if dialect == "zitools":
            if is_op or _IS_STROKE_CHAIN.match(tok):
                out.append(tok)
            elif _IS_CHISE_ENTITY.match(tok) or _IS_BRACE_REF.match(tok):
                out.append(_handle_disallowed(tok, dialect, strict=strict, placeholder=placeholder))
            else:
                out.append(ZITOOLS_CANONICAL_COMPONENTS.get(tok, tok))
        elif dialect == "unicode":
            if is_op:
                out.append(_strip_op_params(tok))
            elif _IS_STROKE_CHAIN.match(tok) or _IS_CHISE_ENTITY.match(tok) or _IS_BRACE_REF.match(tok):
                out.append(_handle_disallowed(tok, dialect, strict=strict, placeholder=placeholder))
            else:
                out.append(tok)
        elif dialect == "chise":
            if is_op:
                out.append(_strip_op_params(tok))
            elif _IS_STROKE_CHAIN.match(tok) or _IS_BRACE_REF.match(tok):
                out.append(_handle_disallowed(tok, dialect, strict=strict, placeholder=placeholder))
            else:
                out.append(tok)
        elif dialect == "babelstone":
            if is_op:
                out.append(_strip_op_params(tok))
            elif _IS_STROKE_CHAIN.match(tok) or _IS_CHISE_ENTITY.match(tok):
                out.append(_handle_disallowed(tok, dialect, strict=strict, placeholder=placeholder))
            else:
                out.append(tok)
    return "".join(out)
