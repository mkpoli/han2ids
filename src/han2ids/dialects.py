"""Selective IDS dialect conversion from the maximally expressive internal form.

han2ids parses a superset IDS representation (standard Unicode IDC operators,
parameterized operators such as ``⿻[1:]``, variation selectors, stroke chains
``#(...)``, and external unencoded references ``{n}`` / ``&CDP-...;``) and exports
cleanly into the target dialect requested by a downstream consumer.
"""
from __future__ import annotations

import re

from .forms import unify
from .grammar import operator_arity, valid_ids
from .tokenizer import COMP_QUAL, selector, split

DIALECTS = ("raw", "unified", "unicode", "zitools", "chise", "atlas")

_BRACKET_SUFFIX = re.compile(r"\[[^\[\]]+\]$")
_IS_STROKE_CHAIN = re.compile(r"^#\([^()]+\)$")
_IS_CHISE_ENTITY = re.compile(r"^&[A-Za-z0-9+_-]+;$")
_IS_ATLAS_ENTITY = re.compile(r"^&X-\d{5};$")
_IS_BRACE_REF = re.compile(r"^\{[^{}]+\}$")
_VALID_MODIFIER = re.compile(r"^[⿴⿵⿶⿷⿼⿻㇯]\[[0-9:,._xabcdlr|-]+\]$")


_ASCII_STROKE_ATOMS = frozenset("-/\\|,.")


def _strip_trailing_selectors(token: str) -> tuple[str, str]:
    """Separate any trailing variation selectors from *token*."""
    end = len(token)
    while end > 0 and selector(token[end - 1]):
        end -= 1
    return token[:end], token[end:]


def _is_cjk_base_char(ch: str) -> bool:
    """Whether single character *ch* is a valid encoded CJK base component (excluding IDC ops and placeholders)."""
    if len(ch) != 1 or operator_arity(ch) is not None or ch in ("？", "?"):
        return False
    cp = ord(ch)
    return (
        0x2E80 <= cp <= 0x2EFF    # CJK Radicals Supplement
        or 0x2F00 <= cp <= 0x2FDF # Kangxi Radicals
        or cp in (0x3005, 0x3007) # 々, 〇
        or 0x31C0 <= cp <= 0x31EF # CJK Strokes
        or 0x3400 <= cp <= 0x4DBF # CJK Extension A
        or 0x4E00 <= cp <= 0x9FFF # CJK Unified Ideographs
        or 0xF900 <= cp <= 0xFAFF # CJK Compatibility Ideographs
        or 0x20000 <= cp <= 0x3FFFF # CJK Extensions B–J & Compatibility Supplement
    )


def _valid_stroke_chain(head: str) -> bool:
    """Whether *head* is a valid ``#(...)`` Atlas stroke chain with allowed stroke atoms."""
    if not _IS_STROKE_CHAIN.match(head):
        return False
    body = head[2:-1]
    return all(ch in _ASCII_STROKE_ATOMS or _is_cjk_base_char(ch) for ch in body)


def _split_comp_qual(token: str) -> tuple[str, str]:
    """Split an optional trailing database variant qualifier ``[ns:val,...]`` from a component token."""
    m = _BRACKET_SUFFIX.search(token)
    if m and operator_arity(token) is None and COMP_QUAL.fullmatch(m.group()):
        return token[:m.start()], m.group()
    return token, ""

# CJK Radical Supplement and variant tokens that have zero occurrences in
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
      normalizes CJK-radical / variant tokens to canonical ``yi-bai/ids`` components,
      and disallows ``&CDP-...;`` / ``&X-...;`` / ``{n}`` entities).
    - ``chise``: strips ``[...]`` params and ``#(...)``/``{n}``, preserves ``&...;`` entities.
    - ``atlas``: Glyph Atlas canonical IDS (preserves ``[...]`` params, ``#(...)`` stroke chains,
      ``&X-NNNNN;`` ledger entities, and IVS/SVS selectors; folds CJK-radical tokens; disallows
      ``{n}`` and non-``&X-NNNNN;`` entities). See ``docs/ids-format.md``.
    """
    if dialect not in DIALECTS:
        raise ValueError(f"Unknown dialect {dialect!r}; expected one of {', '.join(DIALECTS)}")
    if dialect == "raw":
        return ids
    if dialect == "unified":
        return unify(ids)

    if dialect == "atlas":
        out: list[str] = []
        for tok in split(ids):
            is_op = operator_arity(tok) is not None
            if is_op:
                out.append(tok)
                continue
            head, qual = _split_comp_qual(tok)
            bare, sel = _strip_trailing_selectors(head)
            if _IS_CHISE_ENTITY.match(bare) or _IS_BRACE_REF.match(bare):
                if _IS_ATLAS_ENTITY.match(bare) and not sel:
                    out.append(bare + qual)
                elif _IS_ATLAS_ENTITY.match(bare):
                    out.append(bare + qual)
                else:
                    out.append(_handle_disallowed(tok, dialect, strict=strict, placeholder=placeholder))
            elif _IS_STROKE_CHAIN.match(bare):
                out.append(bare + qual)
            elif sel and len(bare) == 1:
                out.append(ZITOOLS_CANONICAL_COMPONENTS.get(bare, bare) + sel + qual)
            else:
                out.append(ZITOOLS_CANONICAL_COMPONENTS.get(head, head) + qual)
        return "".join(out)

    base = unify(ids)
    out = []
    for tok in split(base):
        is_op = operator_arity(tok) is not None
        if not is_op:
            tok, _ = _split_comp_qual(tok)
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
    return "".join(out)


def validate_atlas_ids(text: str) -> tuple[bool, list[str]]:
    """Validate an IDS string against the Atlas IDS v0.1 specification.

    Returns ``(ok, errors)`` where ``errors`` is empty when ``ok`` is True.
    """
    errors: list[str] = []
    if not text:
        return False, ["empty sequence"]
    for i, ch in enumerate(text):
        if selector(ch) and (i == 0 or selector(text[i - 1]) or operator_arity(text[i - 1]) is not None
                             or text[i - 1] in "]});"):
            errors.append(f"orphan variation selector at index {i}")
    tokens = split(text)
    standalone_chain = len(tokens) == 1 and _IS_STROKE_CHAIN.match(_split_comp_qual(tokens[0])[0]) is not None
    if not standalone_chain and not valid_ids(text):
        errors.append("invalid IDC operand grammar")
    for tok in tokens:
        if operator_arity(tok) is not None:
            if "[" in tok and not _VALID_MODIFIER.match(tok):
                errors.append(f"invalid operator modifier {tok!r}")
            continue
        head, _qual = _split_comp_qual(tok)
        bare, sel = _strip_trailing_selectors(head)
        if _IS_STROKE_CHAIN.match(bare):
            if not _valid_stroke_chain(bare):
                errors.append(f"invalid stroke chain {tok!r}")
            continue
        if _IS_ATLAS_ENTITY.match(bare):
            continue
        if _IS_BRACE_REF.match(bare):
            errors.append(f"disallowed brace reference {tok!r}")
        elif _IS_CHISE_ENTITY.match(bare):
            errors.append(f"disallowed non-Atlas entity {tok!r}")
        elif bare in ("？", "?"):
            errors.append(f"disallowed placeholder {tok!r}")
        elif "[" in head or "]" in head:
            errors.append(f"invalid component qualifier {tok!r}")
        elif not (_is_cjk_base_char(bare) and len(sel) <= 1):
            errors.append(f"invalid encoded component {tok!r}")
    return not errors, errors
