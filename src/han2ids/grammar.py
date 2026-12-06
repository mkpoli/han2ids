"""IDS grammar constraints and greedy decoding."""
from __future__ import annotations

import math

import torch

from .tokenizer import BOS, EOS, PAD, split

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


@torch.no_grad()
def generate(model, images: torch.Tensor, itos: list[str], max_len: int = 48, prefix_token: int | None = None):
    """Greedy decode with the operand-stack mask; returns tokens and geometric mean confidence."""
    model.eval()
    batch, device = images.size(0), images.device
    memory = model.encode(images) if hasattr(model, "encode") else None
    if prefix_token is None:
        tokens = torch.full((batch, 1), BOS, dtype=torch.long, device=device)
        start_col = 1
    else:
        tokens = torch.tensor([[BOS, prefix_token]] * batch, dtype=torch.long, device=device)
        start_col = 2
    stacks = [[1] for _ in range(batch)]
    finished = torch.zeros(batch, dtype=torch.bool, device=device)
    scores = torch.zeros(batch, device=device)
    lengths = torch.zeros(batch, device=device)
    op_ids = torch.tensor([i for i, char in enumerate(itos) if operator_arity(char) is not None], device=device)
    char_ids = torch.tensor([i for i, char in enumerate(itos) if _is_leaf_token(i, char)], device=device)
    model_max = getattr(model, "max_len", None)
    steps = min(max_len, max(1, model_max - start_col)) if isinstance(model_max, int) else max_len
    for step in range(steps):
        logits = (model.decode(memory, tokens) if memory is not None else model(images, tokens))[:, -1]
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        mask = torch.full_like(logprobs, float("-inf"))
        for i in range(batch):
            if finished[i] or not stacks[i]:
                mask[i, EOS] = 0
            elif step == 0:
                mask[i, op_ids] = 0
            else:
                mask[i, op_ids] = 0
                mask[i, char_ids] = 0
        masked = logprobs + mask
        choice = masked.argmax(-1)
        active_mask = ~finished
        scores += torch.where(active_mask, masked[torch.arange(batch, device=device), choice], torch.zeros_like(scores))
        lengths += active_mask
        tokens = torch.cat([tokens, choice[:, None]], 1)
        for i in range(batch):
            if finished[i]:
                continue
            if choice[i] == EOS:
                finished[i] = True
            else:
                advance(stacks[i], itos[choice[i].item()])
        if finished.all():
            break
    confidence = (scores / lengths.clamp(min=1)).exp()
    return tokens[:, start_col:], confidence


@torch.no_grad()
def generate_beam(model, image: torch.Tensor, itos: list[str], k: int = 3, max_len: int = 48, prefix_token: int | None = None):
    """Beam search for one image; returns up to k unique (text, confidence) readings."""
    return generate_beam_batch(model, image, itos, k=k, max_len=max_len, prefix_token=prefix_token)[0]


@torch.no_grad()
def generate_beam_batch(model, images: torch.Tensor, itos: list[str], k: int = 5, max_len: int = 48, prefix_token: int | None = None):
    """Batched grammar-constrained beam search with cached encoder memory."""
    model.eval()
    batch, device = images.size(0), images.device
    memory = model.encode(images) if hasattr(model, "encode") else None
    op_ids = torch.tensor([i for i, char in enumerate(itos) if operator_arity(char) is not None], device=device)
    char_ids = torch.tensor([i for i, char in enumerate(itos) if _is_leaf_token(i, char)], device=device)
    init_toks = [BOS] if prefix_token is None else [BOS, prefix_token]
    start_col = len(init_toks)
    beams = [[{"tokens": list(init_toks), "stack": [1], "score": 0.0, "finished": False}] for _ in range(batch)]
    completed: list[list[dict]] = [[] for _ in range(batch)]
    model_max = getattr(model, "max_len", None)
    steps = min(max_len, max(1, model_max - start_col)) if isinstance(model_max, int) else max_len

    for step in range(steps):
        # Gather all active (unfinished) beams across the batch into one forward pass.
        active_refs = []
        active_tokens = []
        active_img_idx = []
        for b_idx, b_list in enumerate(beams):
            for beam in b_list:
                if not beam["finished"]:
                    active_refs.append((b_idx, beam))
                    active_tokens.append(beam["tokens"])
                    active_img_idx.append(b_idx)
        if not active_refs:
            break

        tok_tensor = torch.tensor(active_tokens, dtype=torch.long, device=device)
        idx_tensor = torch.tensor(active_img_idx, dtype=torch.long, device=device)
        if memory is not None:
            logits = model.decode(memory[idx_tensor], tok_tensor)[:, -1]
        else:
            logits = model(images[idx_tensor], tok_tensor)[:, -1]
        logprobs = torch.log_softmax(logits.float(), dim=-1)

        next_candidates = [[] for _ in range(batch)]
        for row_idx, (b_idx, beam) in enumerate(active_refs):
            lp = logprobs[row_idx]
            allowed = torch.full_like(lp, float("-inf"))
            if not beam["stack"]:
                allowed[EOS] = 0
            elif step == 0:
                allowed[op_ids] = 0
            else:
                allowed[op_ids] = 0
                allowed[char_ids] = 0
            values, indices = (lp + allowed).topk(min(k, lp.numel()))
            for value, index in zip(values.tolist(), indices.tolist()):
                if value == float("-inf"):
                    continue
                stack = list(beam["stack"])
                finished = False
                if index == EOS:
                    finished = True
                    stack = []
                else:
                    advance(stack, itos[index])
                cand = {
                    "tokens": beam["tokens"] + [index],
                    "stack": stack,
                    "score": beam["score"] + value,
                    "finished": finished,
                }
                if finished:
                    completed[b_idx].append(cand)
                else:
                    next_candidates[b_idx].append(cand)
        beams = [sorted(cands, key=lambda item: item["score"], reverse=True)[:k]
                 for cands in next_candidates]

    all_out = []
    for b_idx, b_list in enumerate(beams):
        out, seen = [], set()
        # Rank completed (valid tree) hypotheses ahead of unfinished ones.
        ordered = sorted(completed[b_idx], key=lambda item: item["score"], reverse=True) + sorted(
            b_list, key=lambda item: item["score"], reverse=True
        )
        for beam in ordered:
            text = "".join(itos[token] for token in beam["tokens"][start_col:] if token not in (EOS, PAD))
            if text and text not in seen:
                seen.add(text)
                out.append((text, math.exp(beam["score"] / max(1, len(beam["tokens"]) - start_col))))
                if len(out) >= k:
                    break
        all_out.append(out)
    return all_out


@torch.no_grad()
def generate_beam_ensemble(
    model_image_pairs: list[tuple],
    itos: list[str],
    k: int = 5,
    max_len: int = 48,
    prefix_token: int | None = None,
):
    """Probability-averaged grammar-constrained beam search across views and/or checkpoints."""
    if not model_image_pairs:
        raise ValueError("model_image_pairs must be nonempty")
    encoded = []
    for model, images in model_image_pairs:
        model.eval()
        encoded.append((model, model.encode(images)))
    batch = model_image_pairs[0][1].size(0)
    device = model_image_pairs[0][1].device
    op_ids = torch.tensor([i for i, char in enumerate(itos) if operator_arity(char) is not None], device=device)
    char_ids = torch.tensor([i for i, char in enumerate(itos) if _is_leaf_token(i, char)], device=device)
    init_toks = [BOS] if prefix_token is None else [BOS, prefix_token]
    start_col = len(init_toks)
    beams = [[{"tokens": list(init_toks), "stack": [1], "score": 0.0, "finished": False}] for _ in range(batch)]
    completed: list[list[dict]] = [[] for _ in range(batch)]
    model_maxes = [getattr(m, "max_len", None) for m, _ in model_image_pairs]
    int_maxes = [m for m in model_maxes if isinstance(m, int)]
    steps = min(max_len, max(1, min(int_maxes) - start_col)) if int_maxes else max_len

    for step in range(steps):
        active_refs, active_tokens, active_img_idx = [], [], []
        for b_idx, b_list in enumerate(beams):
            for beam in b_list:
                if not beam["finished"]:
                    active_refs.append((b_idx, beam))
                    active_tokens.append(beam["tokens"])
                    active_img_idx.append(b_idx)
        if not active_refs:
            break

        tok_tensor = torch.tensor(active_tokens, dtype=torch.long, device=device)
        idx_tensor = torch.tensor(active_img_idx, dtype=torch.long, device=device)
        lp_list = [
            torch.log_softmax(model.decode(mem[idx_tensor], tok_tensor)[:, -1].float(), dim=-1)
            for model, mem in encoded
        ]
        logprobs = torch.logsumexp(torch.stack(lp_list, dim=0), dim=0) - math.log(len(encoded))

        next_candidates = [[] for _ in range(batch)]
        for row_idx, (b_idx, beam) in enumerate(active_refs):
            lp = logprobs[row_idx]
            allowed = torch.full_like(lp, float("-inf"))
            if not beam["stack"]:
                allowed[EOS] = 0
            elif step == 0:
                allowed[op_ids] = 0
            else:
                allowed[op_ids] = 0
                allowed[char_ids] = 0
            values, indices = (lp + allowed).topk(min(k, lp.numel()))
            for value, index in zip(values.tolist(), indices.tolist()):
                if value == float("-inf"):
                    continue
                stack = list(beam["stack"])
                finished = False
                if index == EOS:
                    finished = True
                    stack = []
                else:
                    advance(stack, itos[index])
                cand = {
                    "tokens": beam["tokens"] + [index],
                    "stack": stack,
                    "score": beam["score"] + value,
                    "finished": finished,
                }
                if finished:
                    completed[b_idx].append(cand)
                else:
                    next_candidates[b_idx].append(cand)
        beams = [sorted(cands, key=lambda item: item["score"], reverse=True)[:k]
                 for cands in next_candidates]

    all_out = []
    for b_idx, b_list in enumerate(beams):
        out, seen = [], set()
        # Rank completed (valid tree) hypotheses ahead of unfinished ones.
        ordered = sorted(completed[b_idx], key=lambda item: item["score"], reverse=True) + sorted(
            b_list, key=lambda item: item["score"], reverse=True
        )
        for beam in ordered:
            text = "".join(itos[token] for token in beam["tokens"][start_col:] if token not in (EOS, PAD))
            if text and text not in seen:
                seen.add(text)
                out.append((text, math.exp(beam["score"] / max(1, len(beam["tokens"]) - start_col))))
                if len(out) >= k:
                    break
        all_out.append(out)
    return all_out
