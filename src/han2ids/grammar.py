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


@torch.no_grad()
def generate(model, images: torch.Tensor, itos: list[str], max_len: int = 48):
    """Greedy decode with the operand-stack mask; returns tokens and geometric mean confidence."""
    model.eval()
    batch, device = images.size(0), images.device
    memory = model.encode(images) if hasattr(model, "encode") else None
    tokens = torch.full((batch, 1), BOS, dtype=torch.long, device=device)
    stacks = [[1] for _ in range(batch)]
    finished = torch.zeros(batch, dtype=torch.bool, device=device)
    scores = torch.zeros(batch, device=device)
    lengths = torch.zeros(batch, device=device)
    op_ids = torch.tensor([i for i, char in enumerate(itos) if operator_arity(char) is not None], device=device)
    char_ids = torch.tensor([i for i, char in enumerate(itos) if i >= 4 and operator_arity(char) is None], device=device)
    for step in range(max_len):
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
    return tokens[:, 1:], confidence


@torch.no_grad()
def generate_beam(model, image: torch.Tensor, itos: list[str], k: int = 3, max_len: int = 48):
    """Beam search for one image; returns up to k unique (text, confidence) readings."""
    return generate_beam_batch(model, image, itos, k=k, max_len=max_len)[0]


@torch.no_grad()
def generate_beam_batch(model, images: torch.Tensor, itos: list[str], k: int = 5, max_len: int = 48):
    """Batched grammar-constrained beam search with cached encoder memory."""
    model.eval()
    batch, device = images.size(0), images.device
    memory = model.encode(images) if hasattr(model, "encode") else None
    op_ids = torch.tensor([i for i, char in enumerate(itos) if operator_arity(char) is not None], device=device)
    char_ids = torch.tensor([i for i, char in enumerate(itos) if i >= 4 and operator_arity(char) is None], device=device)
    beams = [[{"tokens": [BOS], "stack": [1], "score": 0.0, "finished": False}] for _ in range(batch)]

    for step in range(max_len):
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

        next_candidates = [[beam for beam in b_list if beam["finished"]] for b_list in beams]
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
                next_candidates[b_idx].append({
                    "tokens": beam["tokens"] + [index],
                    "stack": stack,
                    "score": beam["score"] + value,
                    "finished": finished,
                })
        beams = [sorted(cands, key=lambda item: item["score"], reverse=True)[:k]
                 for cands in next_candidates]

    all_out = []
    for b_list in beams:
        out, seen = [], set()
        for beam in sorted(b_list, key=lambda item: item["score"], reverse=True):
            text = "".join(itos[token] for token in beam["tokens"][1:] if token not in (EOS, PAD))
            if text and text not in seen:
                seen.add(text)
                out.append((text, math.exp(beam["score"] / max(1, len(beam["tokens"]) - 1))))
        all_out.append(out)
    return all_out


@torch.no_grad()
def generate_beam_ensemble(model_image_pairs: list[tuple], itos: list[str], k: int = 5, max_len: int = 48):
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
    char_ids = torch.tensor([i for i, char in enumerate(itos) if i >= 4 and operator_arity(char) is None], device=device)
    beams = [[{"tokens": [BOS], "stack": [1], "score": 0.0, "finished": False}] for _ in range(batch)]

    for step in range(max_len):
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
        probs = None
        for model, mem in encoded:
            logits = model.decode(mem[idx_tensor], tok_tensor)[:, -1].float()
            p = torch.softmax(logits, dim=-1)
            probs = p if probs is None else probs + p
        logprobs = torch.log((probs / len(encoded)).clamp(min=1e-12))

        next_candidates = [[beam for beam in b_list if beam["finished"]] for b_list in beams]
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
                next_candidates[b_idx].append({
                    "tokens": beam["tokens"] + [index],
                    "stack": stack,
                    "score": beam["score"] + value,
                    "finished": finished,
                })
        beams = [sorted(cands, key=lambda item: item["score"], reverse=True)[:k]
                 for cands in next_candidates]

    all_out = []
    for b_list in beams:
        out, seen = [], set()
        for beam in sorted(b_list, key=lambda item: item["score"], reverse=True):
            text = "".join(itos[token] for token in beam["tokens"][1:] if token not in (EOS, PAD))
            if text and text not in seen:
                seen.add(text)
                out.append((text, math.exp(beam["score"] / max(1, len(beam["tokens"]) - 1))))
        all_out.append(out)
    return all_out
