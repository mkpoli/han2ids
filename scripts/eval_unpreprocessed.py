"""Evaluate an ONNX han2ids export under minimal zi.tools-style (unpreprocessed) input handling.

Measures accuracy on:
- Paired synthetic degradations (clean, dark specks, edge intrusions, cut-offs,
  24-44 px low-res + JPEG, uneven shade + noisy Otsu binarization, and combined).
- A small-dot safety slice (characters with 丶, 灬, 氵, 冫, 心) to catch over-despeckling.
- Arbitrary real unpreprocessed crop tracks (inputs.jsonl + references.jsonl).
"""
from __future__ import annotations

import argparse
import io
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from han2ids.dialects import convert_dialect
from han2ids.forms import unify
from han2ids.grammar import _token_arities, grammar_mask
from han2ids.tokenizer import BOS, EOS, PAD, Vocabulary

SIZE = 224
DEGRADATION_KINDS = (
    "clean",
    "specks",
    "edge_intrusion",
    "cutoff",
    "lowres",
    "shade_noisy_bin",
    "combined",
)
DOT_SAFETY_CHARS = ("丶", "灬", "氵", "冫", "心")


def otsu_threshold(arr: np.ndarray) -> int:
    hist = np.bincount(arr.ravel(), minlength=256).astype(np.float64)
    total = float(arr.size)
    sum_all = float(np.dot(np.arange(256, dtype=np.float64), hist))
    w_bg = 0.0
    sum_bg = 0.0
    best_var = -1.0
    thresh = 128
    for t in range(256):
        w_bg += hist[t]
        if w_bg == 0.0:
            continue
        w_fg = total - w_bg
        if w_fg == 0.0:
            break
        sum_bg += t * hist[t]
        m_bg = sum_bg / w_bg
        m_fg = (sum_all - sum_bg) / w_fg
        var = w_bg * w_fg * (m_bg - m_fg) ** 2
        if var > best_var:
            best_var = var
            thresh = t
    return thresh


def _to_gray_canvas(image: Image.Image) -> Image.Image:
    if image.mode in ("LA", "RGBA", "PA") or image.info.get("transparency") is not None:
        bg = Image.new("RGBA", image.size, (255, 255, 255, 255))
        bg.alpha_composite(image.convert("RGBA"))
        gray = bg.convert("L")
    else:
        gray = image.convert("L")
    arr = np.asarray(gray)
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    if float(np.median(border)) < 127.0:
        gray = ImageOps.invert(gray)
    if gray.size != (SIZE, SIZE):
        gray = ImageOps.pad(gray, (SIZE, SIZE), method=Image.Resampling.LANCZOS, color=255)
    return gray


def prepare_zitools_raw(image: Image.Image) -> np.ndarray:
    """Minimal zi.tools-style input prep: polarity invert, pad on white, normalize to [-1, 1]."""
    gray = _to_gray_canvas(image)
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    norm = (arr - 0.5) / 0.5
    return np.repeat(norm[None, None, :, :], 3, axis=1).astype(np.float32)


def _add_dark_specks(img: Image.Image, rng: random.Random, np_rng: np.random.Generator) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    n_blobs = rng.randint(22, 65)
    for _ in range(n_blobs):
        cx = rng.randint(2, SIZE - 3)
        cy = rng.randint(2, SIZE - 3)
        rx = rng.randint(1, 4)
        ry = rng.randint(1, 4)
        shade = rng.randint(0, 90)
        draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=shade)
    arr = np.asarray(out, dtype=np.float32)
    # Fine pepper dust
    mask = np_rng.random((SIZE, SIZE)) < rng.uniform(0.004, 0.015)
    arr[mask] = np.minimum(arr[mask], np_rng.uniform(0, 110, size=int(mask.sum())))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")


def _add_edge_intrusion(img: Image.Image, rng: random.Random) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    sides = rng.sample(("left", "right", "top", "bottom"), k=rng.randint(1, 2))
    for side in sides:
        mode = rng.choice(("bar", "neighbor"))
        shade = rng.randint(0, 70)
        if mode == "bar":
            thickness = rng.randint(2, 6)
            inset = rng.randint(0, 6)
            if side == "left":
                draw.rectangle((inset, 0, inset + thickness, SIZE), fill=shade)
            elif side == "right":
                draw.rectangle((SIZE - inset - thickness, 0, SIZE - inset, SIZE), fill=shade)
            elif side == "top":
                draw.rectangle((0, inset, SIZE, inset + thickness), fill=shade)
            else:
                draw.rectangle((0, SIZE - inset - thickness, SIZE, SIZE - inset), fill=shade)
        else:
            # Cropped neighboring glyph strokes along an edge or corner
            for _ in range(rng.randint(2, 4)):
                w = rng.randint(3, 8)
                if side == "left":
                    y0 = rng.randint(0, SIZE - 40)
                    draw.line((0, y0, rng.randint(10, 26), y0 + rng.randint(-12, 24)), fill=shade, width=w)
                elif side == "right":
                    y0 = rng.randint(0, SIZE - 40)
                    draw.line((SIZE - 1, y0, SIZE - rng.randint(10, 26), y0 + rng.randint(-12, 24)), fill=shade, width=w)
                elif side == "top":
                    x0 = rng.randint(0, SIZE - 40)
                    draw.line((x0, 0, x0 + rng.randint(-12, 24), rng.randint(10, 26)), fill=shade, width=w)
                else:
                    x0 = rng.randint(0, SIZE - 40)
                    draw.line((x0, SIZE - 1, x0 + rng.randint(-12, 24), SIZE - rng.randint(10, 26)), fill=shade, width=w)
    return out


def _apply_cutoff(img: Image.Image, rng: random.Random) -> Image.Image:
    left = rng.randint(0, int(SIZE * 0.08))
    right = SIZE - rng.randint(0, int(SIZE * 0.08))
    top = rng.randint(0, int(SIZE * 0.08))
    bottom = SIZE - rng.randint(0, int(SIZE * 0.08))
    cropped = img.crop((left, top, max(left + 32, right), max(top + 32, bottom)))
    scale = rng.uniform(0.82, 1.08)
    nw = max(32, min(SIZE, round(cropped.width * scale)))
    nh = max(32, min(SIZE, round(cropped.height * scale)))
    resized = cropped.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("L", (SIZE, SIZE), 255)
    ox = max(-14, min(SIZE - nw + 14, (SIZE - nw) // 2 + rng.randint(-14, 14)))
    oy = max(-14, min(SIZE - nh + 14, (SIZE - nh) // 2 + rng.randint(-14, 14)))
    canvas.paste(resized, (ox, oy))
    return canvas


def _apply_lowres(img: Image.Image, rng: random.Random) -> Image.Image:
    low = rng.randint(24, 44)
    down_filter = rng.choice((Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.BOX))
    up_filter = rng.choice((Image.Resampling.BILINEAR, Image.Resampling.BICUBIC))
    out = img.resize((low, low), down_filter).resize((SIZE, SIZE), up_filter)
    if rng.random() < 0.7:
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=rng.randint(35, 65))
        buf.seek(0)
        out = Image.open(buf).convert("L")
    return out


def _apply_shade_noisy_bin(img: Image.Image, rng: random.Random, np_rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    alpha = rng.uniform(0.65, 0.95)
    beta = rng.uniform(-15.0, 25.0)
    gx = np.linspace(rng.uniform(-28, 28), rng.uniform(-28, 28), SIZE, dtype=np.float32)[None, :]
    gy = np.linspace(rng.uniform(-28, 28), rng.uniform(-28, 28), SIZE, dtype=np.float32)[:, None]
    # Low-frequency paper mottling that survives thresholding as speckles
    coarse = np_rng.normal(0.0, rng.uniform(14.0, 26.0), (SIZE // 4, SIZE // 4)).astype(np.float32)
    mottle = np.asarray(
        Image.fromarray(np.clip(coarse + 128.0, 0, 255).astype(np.uint8), mode="L")
        .resize((SIZE, SIZE), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) - 128.0
    noisy = np.clip(arr * alpha + beta + gx + gy + mottle, 0, 255).astype(np.uint8)
    t = otsu_threshold(noisy)
    return Image.fromarray(np.where(noisy > t, 255, 0).astype(np.uint8), mode="L")


def apply_degradation(image: Image.Image, kind: str, seed: int) -> Image.Image:
    """Deterministically degrade a glyph image into a 224x224 grayscale PIL image."""
    if kind not in DEGRADATION_KINDS:
        raise ValueError(f"Unknown degradation kind: {kind}")
    base = _to_gray_canvas(image)
    if kind == "clean":
        return base
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    if kind == "specks":
        return _add_dark_specks(base, rng, np_rng)
    if kind == "edge_intrusion":
        return _add_edge_intrusion(base, rng)
    if kind == "cutoff":
        return _apply_cutoff(base, rng)
    if kind == "lowres":
        return _apply_lowres(base, rng)
    if kind == "shade_noisy_bin":
        return _apply_shade_noisy_bin(base, rng, np_rng)
    # combined
    out = _apply_cutoff(base, rng)
    out = _add_edge_intrusion(out, rng)
    out = _add_dark_specks(out, rng, np_rng)
    out = _apply_lowres(out, rng)
    if rng.random() < 0.5:
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.9)))
    return out


def decode_from_logits(
    step_logits_fn,
    itos: list[str],
    *,
    prefix_token: int | None = None,
    max_len: int = 28,
    beam: int = 1,
) -> list[tuple[str, float]]:
    """Grammar-constrained greedy or beam decoding over a single-sample logits callable.

    step_logits_fn(tokens_1d: list[int]) -> np.ndarray of shape (vocab_size,)
    """
    vocab = Vocabulary(itos)
    arities = torch.tensor(_token_arities(itos), dtype=torch.long)
    initial = [BOS] if prefix_token is None else [BOS, prefix_token]
    limit = min(max_len, 48 - len(initial) + 1)

    if beam <= 1:
        seq = list(initial)
        slots = torch.tensor([1], dtype=torch.long)
        score = 0.0
        for step in range(limit):
            logits = torch.from_numpy(step_logits_fn(seq)).float().unsqueeze(0)
            logprobs = grammar_mask(
                torch.log_softmax(logits, dim=-1),
                slots,
                arities,
                step,
                remaining=limit - step - 2,
            )[0]
            choice = int(logprobs.argmax().item())
            score += float(logprobs[choice].item())
            seq.append(choice)
            if choice == EOS:
                break
            if choice >= 4:
                slots = slots + (arities[choice] - 1)
        return [(vocab.decode(seq[len(initial) :]), math.exp(score / max(1, len(seq) - len(initial))))]

    # Beam search (single item)
    # State: (seq, slots_int, score_float, finished_bool)
    beams: list[tuple[list[int], int, float, bool]] = [(list(initial), 1, 0.0, False)]
    for step in range(limit):
        if all(done for _, _, _, done in beams):
            break
        candidates: list[tuple[list[int], int, float, bool]] = []
        for seq, slots_val, score, done in beams:
            if done:
                candidates.append((seq, slots_val, score, True))
                continue
            logits = torch.from_numpy(step_logits_fn(seq)).float().unsqueeze(0)
            slots = torch.tensor([slots_val], dtype=torch.long)
            logprobs = grammar_mask(
                torch.log_softmax(logits, dim=-1),
                slots,
                arities,
                step,
                remaining=limit - step - 2,
            )[0]
            top_vals, top_idx = torch.topk(logprobs, k=min(beam, logprobs.numel()))
            for val, idx in zip(top_vals.tolist(), top_idx.tolist()):
                if not math.isfinite(val):
                    continue
                new_seq = seq + [idx]
                new_done = idx == EOS
                new_slots = slots_val if new_done or idx < 4 else slots_val + int(arities[idx].item()) - 1
                candidates.append((new_seq, new_slots, score + val, new_done))
        candidates.sort(key=lambda item: item[2] / max(1, len(item[0]) - len(initial)), reverse=True)
        beams = candidates[:beam]

    results: list[tuple[str, float]] = []
    for seq, _, score, _ in beams:
        length = max(1, len(seq) - len(initial))
        results.append((vocab.decode(seq[len(initial) :]), math.exp(score / length)))
    return results


class OnnxReader:
    def __init__(self, onnx_dir: Path, *, quant: str = "int8", intra_threads: int = 4):
        import onnxruntime as ort

        self.onnx_dir = Path(onnx_dir)
        suffix = "-int8.onnx" if quant == "int8" else ".onnx"
        enc_path = self.onnx_dir / f"encoder{suffix}"
        dec_path = self.onnx_dir / f"decoder{suffix}"
        if not enc_path.exists() or not dec_path.exists():
            raise FileNotFoundError(f"Missing ONNX files in {self.onnx_dir} for quant={quant}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_threads
        opts.inter_op_num_threads = 1
        self.encoder = ort.InferenceSession(str(enc_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.decoder = ort.InferenceSession(str(dec_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.itos: list[str] = json.loads((self.onnx_dir / "itos.json").read_text(encoding="utf-8"))
        manifest_path = self.onnx_dir / "manifest.json"
        self.max_len = 48
        if manifest_path.exists():
            self.max_len = int(json.loads(manifest_path.read_text(encoding="utf-8")).get("max_len", 48))
        self.zitools_prefix = self.itos.index("<zitools>") if "<zitools>" in self.itos else None

    def read_tensor(self, tensor: np.ndarray, *, beam: int = 1, max_len: int = 28) -> list[tuple[str, float]]:
        memory = self.encoder.run(None, {"images": tensor})[0]
        token_buf = np.full((1, self.max_len), PAD, dtype=np.int64)

        def step_logits(seq: list[int]) -> np.ndarray:
            token_buf.fill(PAD)
            n = min(len(seq), self.max_len)
            token_buf[0, :n] = seq[:n]
            logits = self.decoder.run(None, {"memory": memory, "tokens": token_buf})[0]
            return logits[0, n - 1]

        return decode_from_logits(
            step_logits,
            self.itos,
            prefix_token=self.zitools_prefix,
            max_len=max_len,
            beam=beam,
        )


def load_track(track_dir: Path, *, limit: int = 0, seed: int | None = None) -> list[tuple[Path, dict]]:
    inps = [json.loads(line) for line in (track_dir / "inputs.jsonl").open(encoding="utf-8")]
    refs = {
        r["sample_id"]: r
        for r in (json.loads(line) for line in (track_dir / "references.jsonl").open(encoding="utf-8"))
    }
    rows = [(track_dir / item["image"], refs[item["sample_id"]]) for item in inps if item["sample_id"] in refs]
    if seed is not None:
        rng = random.Random(seed)
        rng.shuffle(rows)
    if limit > 0:
        rows = rows[:limit]
    return rows


def evaluate_rows(
    reader: OnnxReader,
    rows: list[tuple[Path, dict]],
    *,
    degradation: str = "clean",
    seed: int = 42,
    beam: int = 1,
    max_len: int = 28,
    track_name: str = "",
    pred_records: list[dict] | None = None,
) -> dict:
    t0 = time.perf_counter()
    exact_zi = 0
    exact_raw = 0
    top5_zi = 0
    gen_n = gen_zi = sp_n = sp_zi = 0
    for idx, (path, ref) in enumerate(rows):
        with Image.open(path) as im:
            img = apply_degradation(im, degradation, seed + idx) if degradation != "clean" else im
            x = prepare_zitools_raw(img)
        preds = reader.read_tensor(x, beam=beam, max_len=max_len)
        g_raw = unify(ref["ids"])
        g_zi = convert_dialect(ref["ids"], "zitools")
        p_raw = [unify(text) for text, _ in preds]
        p_zi = [convert_dialect(text, "zitools") for text, _ in preds]
        is_raw = int(bool(p_raw) and p_raw[0] == g_raw)
        is_zi = int(bool(p_zi) and p_zi[0] == g_zi)
        is_topk = int(g_zi in p_zi)
        exact_raw += is_raw
        exact_zi += is_zi
        top5_zi += is_topk
        is_special = ("#(" in ref["ids"]) or ("[" in ref["ids"])
        if is_special:
            sp_n += 1
            sp_zi += is_zi
        else:
            gen_n += 1
            gen_zi += is_zi
        if pred_records is not None:
            pred_records.append({
                "track": track_name,
                "degradation": degradation,
                "sample_id": ref.get("sample_id", path.stem),
                "gold": g_zi,
                "pred": p_zi[0] if p_zi else "",
                "special": is_special,
                "exact_zi": bool(is_zi),
                "top_k": bool(is_topk),
            })
    elapsed = time.perf_counter() - t0
    n = len(rows)
    out = {
        "n": n,
        "zi_exact": round(100.0 * exact_zi / max(1, n), 2),
        "raw_exact": round(100.0 * exact_raw / max(1, n), 2),
        "top_k": round(100.0 * top5_zi / max(1, n), 2),
        "general_n": gen_n,
        "general_zi_exact": round(100.0 * gen_zi / max(1, gen_n), 2) if gen_n else None,
        "special_n": sp_n,
        "special_zi_exact": round(100.0 * sp_zi / max(1, sp_n), 2) if sp_n else None,
        "ms_per_img": round(1000.0 * elapsed / max(1, n), 1),
    }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx-dir", type=Path, required=True)
    parser.add_argument("--quant", choices=("int8", "fp32"), default="int8")
    parser.add_argument("--synthetic-dir", type=Path, default=None)
    parser.add_argument("--synthetic-limit", type=int, default=120)
    parser.add_argument(
        "--degradations",
        type=str,
        default=",".join(DEGRADATION_KINDS),
        help="Comma-separated synthetic degradations to evaluate.",
    )
    parser.add_argument(
        "--real-dir",
        action="append",
        default=[],
        help="Real unpreprocessed track as NAME=PATH (repeatable).",
    )
    parser.add_argument("--real-limit", type=int, default=150)
    parser.add_argument("--dot-safety-limit", type=int, default=80)
    parser.add_argument("--beam", type=int, default=1)
    parser.add_argument("--max-len", type=int, default=28)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-shuffle", action="store_true", help="disable seeded shuffling before applying --synthetic-limit / --real-limit")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--predictions-out", type=Path, default=None, help="optional JSONL file of per-image predictions")
    args = parser.parse_args(argv)

    reader = OnnxReader(args.onnx_dir, quant=args.quant, intra_threads=args.threads)
    shuffle_seed = None if args.no_shuffle else args.seed
    pred_records: list[dict] | None = [] if args.predictions_out is not None else None
    report: dict = {
        "onnx_dir": args.onnx_dir.name,
        "quant": args.quant,
        "beam": args.beam,
        "shuffled": shuffle_seed is not None,
        "synthetic": {},
        "dot_safety": {},
        "real": {},
    }

    if args.synthetic_dir is not None:
        all_rows = load_track(args.synthetic_dir, limit=0, seed=shuffle_seed)
        syn_rows = all_rows[: args.synthetic_limit] if args.synthetic_limit > 0 else all_rows
        kinds = [k.strip() for k in args.degradations.split(",") if k.strip()]
        print(f"=== Synthetic unpreprocessed ({args.synthetic_dir.name}, n={len(syn_rows)}, {args.quant}, beam={args.beam}) ===")
        for kind in kinds:
            res = evaluate_rows(
                reader, syn_rows, degradation=kind, seed=args.seed, beam=args.beam, max_len=args.max_len,
                track_name=args.synthetic_dir.name, pred_records=pred_records,
            )
            report["synthetic"][kind] = res
            sp_str = f" (gen={res['general_zi_exact']}% sp={res['special_zi_exact']}%)" if res["special_n"] else ""
            print(f"  {kind:18s}: zi_exact={res['zi_exact']:6.2f}%{sp_str}  raw={res['raw_exact']:6.2f}%  top{args.beam}={res['top_k']:6.2f}%  ({res['ms_per_img']} ms/img)", flush=True)

        dot_rows = [row for row in all_rows if any(ch in row[1]["ids"] for ch in DOT_SAFETY_CHARS)]
        if args.dot_safety_limit > 0:
            dot_rows = dot_rows[: args.dot_safety_limit]
        if dot_rows:
            print(f"=== Dot-stroke safety slice (n={len(dot_rows)}) ===")
            for kind in ("clean", "specks"):
                res = evaluate_rows(
                    reader, dot_rows, degradation=kind, seed=args.seed + 7000, beam=args.beam, max_len=args.max_len,
                    track_name="dot_safety", pred_records=pred_records,
                )
                report["dot_safety"][kind] = res
                print(f"  dot_{kind:14s}: zi_exact={res['zi_exact']:6.2f}%  raw={res['raw_exact']:6.2f}%  ({res['ms_per_img']} ms/img)", flush=True)

    for spec in args.real_dir:
        if "=" in spec:
            name, raw_path = spec.split("=", 1)
            path = Path(raw_path)
        else:
            path = Path(spec)
            name = path.name
        rows = load_track(path, limit=args.real_limit, seed=shuffle_seed)
        res = evaluate_rows(
            reader, rows, degradation="clean", seed=args.seed, beam=args.beam, max_len=args.max_len,
            track_name=f"real:{name}", pred_records=pred_records,
        )
        report["real"][name] = res
        print(f"  real:{name:18s} (n={res['n']:4d}): zi_exact={res['zi_exact']:6.2f}%  raw={res['raw_exact']:6.2f}%  top{args.beam}={res['top_k']:6.2f}%  ({res['ms_per_img']} ms/img)", flush=True)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.predictions_out is not None and pred_records is not None:
        args.predictions_out.parent.mkdir(parents=True, exist_ok=True)
        with args.predictions_out.open("w", encoding="utf-8") as fh:
            for rec in pred_records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
