"""IDS grammar constraints for greedy and beam decoding."""
from __future__ import annotations

import math

import torch

from .tokenizer import BOS, EOS, PAD, split
from .tree import flatten, parse

ARITY = {
    "⿰": 2, "⿱": 2, "⿲": 3, "⿳": 3, "⿴": 2, "⿵": 2, "⿶": 2, "⿷": 2,
    "⿸": 2, "⿹": 2, "⿺": 2, "⿻": 2, "⿼": 2, "⿽": 2, "㇯": 2,
    "⿾": 1, "⿿": 1, "〾": 1,
}


def operator_arity(token: str) -> int | None:
    """Return operand count for a bare or parameterized IDC operator (e.g. '⿻' or '⿻[1:]')."""
    if token in ARITY:
        return ARITY[token]
    if len(token) > 3 and token[0] in ARITY and token[1] == "[" and token.endswith("]"):
        return ARITY[token[0]]
    return None


def advance(stack: list[int], char: str) -> bool:
    """Fill one operand slot and push an operator's operands."""
    while stack and stack[-1] == 0:
        stack.pop()
    if not stack:
        return False
    stack[-1] -= 1
    arity = operator_arity(char)
    if arity is not None:
        stack.append(arity)
    while stack and stack[-1] == 0:
        stack.pop()
    return True


def valid_ids(text: str) -> bool:
    if not text or text[0] not in ARITY:
        return False
    stack = [1]
    for char in split(text):
        if len(char) > 1 and char[0] in ARITY and operator_arity(char) is None:
            return False
        if not advance(stack, char):
            return False
    return not stack


def _is_leaf_token(index: int, char: str) -> bool:
    if index < 4 or operator_arity(char) is not None:
        return False
    # Exclude dialect control prefixes such as <babel>, <zitools>.
    return not (len(char) > 2 and char[0] == "<" and char[-1] == ">")


def _token_arities(itos: list[str]) -> list[int]:
    # Negative entries exclude special tokens, including dialect prefixes.
    return [0 if _is_leaf_token(i, token) else operator_arity(token) or -1
            for i, token in enumerate(itos)]


def _step_limit(model, max_len: int, prefix_length: int) -> int:
    # EOS is a prediction. Only the preceding tokens consume positional embeddings.
    context = getattr(model, "max_len", None)
    if isinstance(context, int):
        return min(max_len, max(0, context - prefix_length + 1))
    return max_len


def grammar_mask(logits: torch.Tensor, slots: torch.Tensor, arities: torch.Tensor,
                 step: int, remaining: int) -> torch.Tensor:
    """Leave space for every outstanding operand and the final EOS."""
    fits = (slots[:, None] + arities[None, :] - 1) <= remaining
    candidates = arities > 0 if step == 0 else arities >= 0
    legal = (slots[:, None] > 0) & candidates & fits
    legal[:, EOS] = ~legal.any(dim=-1) if step == 0 else slots.eq(0)
    return logits.masked_fill(~legal, float("-inf"))


def _tree_key(text: str):
    try:
        tokens = split(text)
        parsed, end = parse(tokens)
        if end == len(tokens):
            return flatten(parsed)
    except (IndexError, RecursionError):
        pass
    return text


def _merge_equivalent(candidates: list[tuple[str, float, int]]) -> list[tuple[str, float]]:
    """Merge beam candidates that share the same flattened IDS tree by summing probability mass."""
    groups: dict[object, tuple[str, float, int]] = {}
    for text, score, length in candidates:
        key = _tree_key(text)
        if key not in groups:
            groups[key] = (text, score, length)
        else:
            rep_text, old_score, rep_len = groups[key]
            hi = max(old_score, score)
            merged = hi + math.log(math.exp(old_score - hi) + math.exp(score - hi))
            groups[key] = (rep_text, merged, rep_len)
    ordered = sorted(groups.values(), key=lambda item: item[1], reverse=True)
    return [(text, math.exp(score / max(1, length))) for text, score, length in ordered]


@torch.no_grad()
def generate(model, images: torch.Tensor, itos: list[str], max_len: int = 48, prefix_token: int | None = None):
    """Greedy decode with cached encoder features and budget-aware grammar masking."""
    model.eval()
    batch, device = images.size(0), images.device
    initial = [BOS] if prefix_token is None else [BOS, prefix_token]
    limit = _step_limit(model, max_len, len(initial))
    cached = hasattr(model, "encode") and hasattr(model, "decode")
    memory = model.encode(images) if cached else None
    arities = torch.tensor(_token_arities(itos), dtype=torch.long, device=device)
    tokens = torch.tensor([initial] * batch, dtype=torch.long, device=device)
    slots = torch.ones(batch, dtype=torch.long, device=device)
    finished = torch.zeros(batch, dtype=torch.bool, device=device)
    scores = torch.zeros(batch, device=device)
    lengths = torch.zeros(batch, device=device)
    for step in range(limit):
        logits = (model.decode(memory, tokens) if cached else model(images, tokens))[:, -1]
        logprobs = grammar_mask(torch.log_softmax(logits.float(), dim=-1),
                                slots, arities, step, remaining=limit - step - 2)
        choice = logprobs.argmax(-1)
        step_scores = logprobs[torch.arange(batch, device=device), choice]
        scores += torch.where(finished, torch.zeros_like(step_scores), step_scores)
        lengths += (~finished)
        tokens = torch.cat([tokens, choice[:, None]], 1)
        newly_done = choice.eq(EOS)
        delta = torch.where((~finished) & (~newly_done) & (choice >= 4), arities[choice] - 1, 0)
        slots = slots + delta
        finished |= newly_done
        if finished.all():
            break
    confidence = (scores / lengths.clamp(min=1)).exp()
    return tokens[:, len(initial):], confidence


@torch.no_grad()
def generate_beam(model, image: torch.Tensor, itos: list[str], k: int = 3, max_len: int = 48,
                  prefix_token: int | None = None, *, merge: bool = False):
    """Beam search for one image, optionally merging equivalent same-axis trees."""
    return generate_beam_batch(model, image, itos, k=k, max_len=max_len, prefix_token=prefix_token, merge=merge)[0]


@torch.no_grad()
def generate_beam_batch(model, images: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
                        itos: list[str], k: int = 5, max_len: int = 48, prefix_token: int | None = None,
                        *, merge: bool = False) -> list[list[tuple[str, float]]]:
    """Decode a batch, optionally averaging predictions over aligned views."""
    views = list(images) if isinstance(images, (list, tuple)) else [images]
    return generate_beam_ensemble([(model, view) for view in views], itos, k=k, max_len=max_len,
                                  prefix_token=prefix_token, merge=merge)


@torch.no_grad()
def generate_beam_ensemble(
    model_image_pairs: list[tuple],
    itos: list[str],
    k: int = 5,
    max_len: int = 48,
    prefix_token: int | None = None,
    *,
    merge: bool = False,
):
    """Probability-averaged beam search across views and/or checkpoints."""
    if not model_image_pairs:
        raise ValueError("model_image_pairs must be nonempty")
    if k < 1:
        raise ValueError("k must be positive")
    first, images = model_image_pairs[0]
    batch, device = images.size(0), images.device
    if any(view.size(0) != batch for _, view in model_image_pairs):
        raise ValueError("all views must have the same batch size")
    if not batch:
        return []
    initial = [BOS] if prefix_token is None else [BOS, prefix_token]
    limit = min(_step_limit(model, max_len, len(initial)) for model, _ in model_image_pairs)

    # Pack views from one encoder into a single pass. Different checkpoints
    # must produce their own memory before averaging decoder probabilities.
    streams = []
    if (len(model_image_pairs) > 1 and all(model is first and view.shape == images.shape
                                            for model, view in model_image_pairs)
            and hasattr(first, "encode") and hasattr(first, "decode")):
        first.eval()
        views = torch.cat([view for _, view in model_image_pairs], dim=0)
        streams.extend((first.decode, memory) for memory in first.encode(views).split(batch))
    else:
        for model, view in model_image_pairs:
            model.eval()
            if hasattr(model, "encode") and hasattr(model, "decode"):
                streams.append((model.decode, model.encode(view)))
            else:
                streams.append((model, view))
    arity_list = _token_arities(itos)
    arities = torch.tensor(arity_list, dtype=torch.long, device=device)
    active: list[list[tuple[list[int], float, int]]] = [[(initial, 0.0, 1)] for _ in range(batch)]
    finished: list[list[tuple[list[int], float]]] = [[] for _ in range(batch)]
    for step in range(limit):
        pairs = [(i, hyp) for i, hyps in enumerate(active) for hyp in hyps]
        if not pairs:
            break
        owners = torch.tensor([i for i, _ in pairs], dtype=torch.long, device=device)
        seq = torch.tensor([hyp[0] for _, hyp in pairs], dtype=torch.long, device=device)
        slots = torch.tensor([hyp[2] for _, hyp in pairs], dtype=torch.long, device=device)
        remaining = limit - step - 2
        dists = [torch.log_softmax(decode(memory[owners], seq)[:, -1].float(), dim=-1)
                 for decode, memory in streams]
        logprobs = dists[0] if len(dists) == 1 else torch.logsumexp(torch.stack(dists), 0) - math.log(len(dists))
        logprobs = grammar_mask(logprobs, slots, arities, step, remaining)
        values, indices = logprobs.topk(min(k, logprobs.size(-1)), dim=-1)
        candidates: list[list[tuple[list[int], float, int]]] = [[] for _ in range(batch)]
        for (i, (prefix, score, missing)), vs, ixs in zip(pairs, values.tolist(), indices.tolist()):
            for value, index in zip(vs, ixs):
                if not math.isfinite(value):
                    continue
                total = score + value
                if index == EOS:
                    finished[i].append((prefix + [EOS], total))
                else:
                    candidates[i].append((prefix + [index], total, missing + arity_list[index] - 1))
        for i in range(batch):
            active[i] = sorted(candidates[i], key=lambda item: item[1], reverse=True)[:k]
            if not merge:
                finished[i] = sorted(finished[i], key=lambda item: item[1], reverse=True)[:k]
                if len(finished[i]) >= k and (not active[i] or finished[i][-1][1] >= active[i][0][1]):
                    active[i] = []

    results: list[list[tuple[str, float]]] = []
    for i in range(batch):
        pool = finished[i]
        raw: list[tuple[str, float, int]] = []
        seen: set[str] = set()
        for seq_ids, score in sorted(pool, key=lambda item: item[1], reverse=True):
            text = "".join(itos[token] for token in seq_ids[len(initial):] if token not in (EOS, PAD))
            if text and text not in seen:
                seen.add(text)
                raw.append((text, score, max(1, len(seq_ids) - len(initial))))
        if merge:
            results.append(_merge_equivalent(raw)[:k])
        else:
            results.append([(text, math.exp(score / length)) for text, score, length in raw[:k]])
    return results
