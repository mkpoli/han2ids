"""The character vocabulary written by the model."""
from __future__ import annotations

import re

PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]
# A component no code point names, written between marks: numeric {53}, CHISE's entity
# &CDP-8964; and zi.tools' stroke chain #(-𠃌㇉). Each is one part of a sequence, as a character is.
UNENCODED = re.compile(r"\{\d+\}|&[A-Za-z0-9+_-]+;|#\([^()]+\)")
# Parameterized IDC operator bracket (e.g. ⿻[1:], ⿴[1], ⿻[,,_b]) used in yi-bai/ids / Atlas IDS.
IDC_PARAM = re.compile(r"[\u2FF0-\u2FFF\u31EF\u303E]\[[^\[\]]+\]")
# Database-backed component qualifier bracket (e.g. [ucv:152.2], [form:hookless,pos:L]).
COMP_QUAL = re.compile(r"\[[a-z][a-z0-9_-]*:[A-Za-z0-9._+-]+(?:,[a-z][a-z0-9_-]*:[A-Za-z0-9._+-]+)*\]")


def selector(char: str) -> bool:
    """A variation selector, which pins the printed form of the character before it."""
    return 0xE0100 <= ord(char) <= 0xE01EF or 0xFE00 <= ord(char) <= 0xFE0F


def split(text: str) -> list[str]:
    """Tokens of an IDS: operators (with optional [...] params), characters (+ IVS), or unencoded components."""
    tokens: list[str] = []
    at = 0
    while at < len(text):
        param_op = IDC_PARAM.match(text, at)
        if param_op:
            tokens.append(param_op.group())
            at = param_op.end()
            continue
        component = UNENCODED.match(text, at)
        if component:
            tok = component.group()
            at = component.end()
            qual = COMP_QUAL.match(text, at)
            if qual:
                tok += qual.group()
                at = qual.end()
            tokens.append(tok)
            continue
        char = text[at]
        at += 1
        if tokens and selector(char):
            tokens[-1] += char
        else:
            tokens.append(char)
        if tokens and tokens[-1][0] not in "⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻⿼⿽⿾⿿〾㇯":
            qual = COMP_QUAL.match(text, at)
            if qual:
                tokens[-1] += qual.group()
                at = qual.end()
    return tokens


class Vocabulary:
    def __init__(self, itos: list[str]):
        self.itos = itos
        self.stoi = {char: index for index, char in enumerate(itos)}

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def from_chars(cls, chars: list[str]) -> "Vocabulary":
        return cls(SPECIALS + sorted(chars))

    def encode(self, text: str, max_len: int = 48) -> list[int]:
        ids = [BOS] + [self.stoi.get(char, UNK) for char in split(text)] + [EOS]
        return ids[:max_len]

    def decode(self, ids: list[int]) -> str:
        out = []
        for token in ids:
            if token == EOS:
                break
            if token in (PAD, BOS):
                continue
            out.append(self.itos[token])
        return "".join(out)
