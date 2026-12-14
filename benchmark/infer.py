#!/usr/bin/env python3
"""Run an IDS adapter on an input-only image manifest.

Input: DATASET/inputs.jsonl, one {sample_id, image, image_sha256} object per
line. Image paths are relative to DATASET. No reference file is read.
Output: a new directory containing predictions.jsonl and run.json. Predictions
have sample_id, status, candidates, error, and execution. Candidate order is
the adapter's order; rank 1 is the only top-1 prediction, including beam runs.
This runner records no timings and is not a performance benchmark.

The default greedy mode calls the shipped CLI reader. ``greedy-batched`` is a
separate configuration requiring ``--no-tta``: it batches the same shipped
em-box preprocessing and constrained greedy decoder. Its returned confidences
can differ from single-image decoding because the shipped decoder accumulates
extra EOS probabilities for finished batch rows; do not compare those scores.
``--cuda-memory-fraction`` limits PyTorch CUDA allocator memory in this process only, not total GPU memory
or allocations by other libraries or processes. Use trusted checkpoints only.
"""
from __future__ import annotations

import argparse
import ast
import base64
import contextlib
import hashlib
import importlib
import importlib.metadata
import io
import json
import os
import platform
import re
import sys
import tempfile
import types
import urllib.request
import warnings
from pathlib import Path

SHA256 = re.compile(r"[0-9a-fA-F]{64}\Z")
ROOT = Path(__file__).resolve().parents[1]


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(dataset: Path) -> list[dict]:
    rows = []
    seen = set()
    with (dataset / "inputs.jsonl").open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at line {line_number}: {exc.msg}") from exc
            if not isinstance(row, dict) or set(row) != {"sample_id", "image", "image_sha256"}:
                raise ValueError(f"line {line_number}: expected only sample_id, image, image_sha256")
            if not isinstance(row["sample_id"], str) or not row["sample_id"]:
                raise ValueError(f"line {line_number}: invalid sample_id")
            if row["sample_id"] in seen:
                raise ValueError(f"line {line_number}: duplicate sample_id {row['sample_id']!r}")
            seen.add(row["sample_id"])
            if not isinstance(row["image"], str) or not row["image"]:
                raise ValueError(f"line {line_number}: invalid image path")
            if not isinstance(row["image_sha256"], str) or not SHA256.fullmatch(row["image_sha256"]):
                raise ValueError(f"line {line_number}: invalid image_sha256")
            rows.append(row)
    return rows


def open_image(dataset: Path, row: dict):
    """Hash and decode the same bytes, after resolving symlinks within dataset."""
    from PIL import Image

    root = dataset.resolve()
    relative = Path(row["image"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("image path must stay within dataset")
    if relative.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif"}:
        raise ValueError("image path must have a supported raster extension")
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("image path must be a file within dataset")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["image_sha256"].lower():
        raise ValueError("image SHA-256 mismatch")
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        return image.copy()


def error_text(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def versions() -> dict:
    result = {"python": platform.python_version(), "platform": platform.platform()}
    for dist in ("torch", "numpy", "Pillow", "timm", "onnxruntime", "transformers", "torchvision", "tokenizers", "scipy", "safetensors"):
        try:
            result[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            result[dist] = None
    return result


def hash_files(paths: list[Path]) -> dict:
    return {str(path.resolve()): file_hash(path) for path in paths}


class HanAdapter:
    def __init__(self, args):
        if args.decode in ("greedy-batched", "beam5-batched") and not args.no_tta:
            raise ValueError(f"{args.decode} requires no_tta")
        sys.path.insert(0, str(ROOT / "src"))
        import torch
        from han2ids.infer import Han2IDS, tensor, variants
        from han2ids.grammar import generate, valid_ids
        from han2ids.forms import unify
        self.unify = unify
        torch.set_num_threads(args.threads)
        self.torch, self.tensor, self.variants = torch, tensor, variants
        self.generate, self.valid_ids = generate, valid_ids
        self.generate_beam_batch = getattr(sys.modules["han2ids.grammar"], "generate_beam_batch", None)
        # The shipped reader loads the checkpoint's own itos and args.
        # Checkpoints must be trusted: the shipped loader uses weights_only=False.
        adapter_dir = getattr(args, "adapter_dir", None)
        router_path = getattr(args, "router", None)
        adapters_map = None
        if adapter_dir is not None:
            ad = Path(adapter_dir)
            if router_path is None and (ad / "router.pt").exists():
                router_path = ad / "router.pt"
            adapters_map = {}
            for name in ("print-style", "historical"):
                cand = ad / f"adapter-{name}.pt"
                if cand.exists():
                    adapters_map[name] = cand
        reader_kwargs = {}
        if router_path is not None or adapters_map:
            reader_kwargs = {
                "router": router_path,
                "adapters": adapters_map,
                "router_threshold": getattr(args, "router_threshold", 0.65),
            }
        self.reader = Han2IDS(
            args.checkpoint,
            device=None if args.device == "auto" else args.device,
            **reader_kwargs,
        )
        self.decode = args.decode
        self.tta = not args.no_tta
        self.dialect = getattr(args, "dialect", "raw")
        self.prefix_token = self.reader._prefix_for(self.dialect) if hasattr(self.reader, "_prefix_for") else None

    def predict(self, images):
        prefix_kw = {"prefix_token": self.prefix_token} if self.prefix_token is not None else {}
        dialect_kw = {"dialect": self.dialect} if self.prefix_token is not None else {}
        if self.decode == "greedy-batched":
            # Exactly the shipped em-box variant and tensor conversion, then
            # one call to the same grammar-constrained greedy decoder.
            batch = self.torch.stack([self.tensor(self.variants(image)[0][1]) for image in images])
            tokens, confidence = self.generate(
                self.reader.model, batch.to(self.reader.device), self.reader.itos, **prefix_kw
            )
            return [[{"text": self.unify(text), "raw_text": text, "score": float(confidence[i]), "variant": "em",
                      "valid": bool(self.valid_ids(text))}]
                    for i, text in enumerate(self.reader.vocab.decode(row.tolist()) for row in tokens)]
        if self.decode == "beam5-pooled":
            readings, _ = self.reader.read_batch_topk(
                images, k=5, tta=self.tta, merge=True,
                dialect="unified" if self.dialect == "raw" else self.dialect,
            )
            return [[{"text": self.unify(x.ids), "score": float(x.confidence),
                      "variant": x.variant, "valid": x.valid} for x in group] for group in readings]
        if self.decode == "beam5-batched":
            if getattr(self.reader, "router", None) is not None and getattr(self.reader, "loaded_adapters", None):
                batch_readings, _ = self.reader.read_batch_topk(images, k=5, **dialect_kw)
                return [[{"text": self.unify(x.ids), "raw_text": x.ids, "score": float(x.confidence),
                          "variant": x.variant, "valid": bool(x.valid)} for x in readings]
                        for readings in batch_readings]
            batch = self.torch.stack([self.tensor(self.variants(image)[0][1]) for image in images])
            beam_lists = self.generate_beam_batch(
                self.reader.model, batch.to(self.reader.device), self.reader.itos, k=5, **prefix_kw
            )
            return [[{"text": self.unify(text), "raw_text": text, "score": float(score), "variant": "em",
                      "valid": bool(self.valid_ids(text))} for text, score in readings]
                    for readings in beam_lists]
        results = []
        for image in images:
            readings = ([self.reader.read(image, tta=self.tta, **dialect_kw)] if self.decode == "greedy"
                        else self.reader.read_topk(image, k=5, tta=self.tta, **dialect_kw))
            results.append([{"text": self.unify(x.ids), "raw_text": x.ids, "score": float(x.confidence),
                             "variant": x.variant, "valid": bool(x.valid)} for x in readings])
        return results

    def execution(self):
        return {"device": str(self.reader.device), "warnings": []}


OMNI_FILES = (
    "openglyph_omni/__init__.py", "openglyph_omni/pipeline.py", "openglyph_omni/preprocess.py",
    "openglyph_omni/protocol.py", "openglyph_omni/modules.py", "openglyph_omni/viterbi.py",
    "base/model.safetensors", "base/config.json", "base/processor_config.json", "base/tokenizer.json",
    "base/tokenizer_config.json", "base/chat_template.jinja", "openglyph-ocr-0.safetensors",
    "speller_long20k.safetensors", "page_joint.safetensors", "box_head_v2.safetensors",
    "detector_head_v3.safetensors", "opener_head.safetensors", "reading_modes.json", "tokens.json",
    "ids-tables.json", "canon.json", "token-counts.json",
)


class OpenGlyphOmniAdapter:
    """Run the trusted release's single-glyph speller on each input crop."""

    def __init__(self, args):
        import torch

        app = args.app.resolve()
        sys.path.insert(0, str(app))
        try:
            import openglyph_omni
        finally:
            sys.path.pop(0)
        if Path(openglyph_omni.__file__).resolve() != (app / "openglyph_omni/__init__.py").resolve():
            raise ValueError("loaded OpenGlyph code differs from --app")
        torch.set_num_threads(args.threads)
        device = args.device
        if device == "cuda" or (device == "auto" and torch.cuda.is_available()):
            device = f"cuda:{args.gpu_index}"
        self.canonicalize = openglyph_omni.auto_canonical_image
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter("always")
            self.reader = openglyph_omni.load(folder=app, device=device, dtype="float32")
        self.warnings = list(dict.fromkeys(str(item.message) for item in emitted))
        self.backend = getattr(self.reader.processor.image_processor, "backend", None)

    def predict(self, images):
        from PIL import Image, ImageOps

        results = []
        for image in images:
            rgba = image.convert("RGBA")
            paper = Image.new("RGB", rgba.size, "white")
            paper.paste(rgba, mask=rgba.getchannel("A"))
            _, gray, _ = self.canonicalize(paper)
            box = ImageOps.invert(gray).getbbox()
            if box is None:
                results.append([])
                continue
            output = self.reader.decode_roi(gray, box, beam_size=1)
            raw = output["raw"]
            text = ""
            if output["ok"] and raw.startswith("<ids>") and raw.endswith("</ids>"):
                text = raw[5:-6]
            results.append([{"text": text}] if text.strip() else [])
        return results

    def execution(self):
        return {"device": str(self.reader.device), "dtype": "float32", "beam_size": 1,
                "crop": "nonwhite bounding box after auto_canonical_image",
                "processor_backend": self.backend, "warnings": self.warnings}


class GlyphAdapter:
    def __init__(self, args):
        # runtime inserts GlyphStudio's vendor directory before loading IDSModelRunner.
        sys.path.insert(0, str(args.app.resolve()))
        from glyphstudio.inference import IDSModelRunner
        self.reader = IDSModelRunner(args.app / "models" / "ids", threads=args.threads,
                                     preference=args.device, gpu_index=args.gpu_index)

    def predict(self, images):
        return self.reader.predict(images)

    def execution(self):
        return {"device": str(self.reader.device), "warnings": list(self.reader.warnings)}


class IdscribeAdapter:
    def __init__(self, args):
        import os
        import numpy as np
        import torch
        from PIL import Image

        torch.set_num_threads(args.threads)
        if args.device == "cuda":
            os.environ["IDSCRIBE_DEVICE"] = f"cuda:{args.gpu_index}"
        elif args.device == "cpu":
            os.environ["IDSCRIBE_DEVICE"] = "cpu"
        elif args.device == "mps":
            os.environ["IDSCRIBE_DEVICE"] = "mps"
        else:
            os.environ.pop("IDSCRIBE_DEVICE", None)
        app_root = args.app.resolve()
        app_str = str(app_root)
        if app_str in sys.path:
            sys.path.remove(app_str)
        sys.path.insert(0, app_str)
        from idscribe import infer as idscribe_infer
        from tools.grammar_decode import constrained_beam

        self.np, self.torch, self.Image = np, torch, Image
        self.idscribe_infer = idscribe_infer
        self.constrained_beam = constrained_beam
        self.state = idscribe_infer.load(force=True)
        self.top_k = 5
        self.beam = max(8, self.top_k + 3)

    def predict(self, images):
        st = self.state
        model, tok, grammar = st["model"], st["tok"], st["grammar"]
        size = st["image_size"]
        arrs = []
        for image in images:
            gray = self.idscribe_infer._to_gray(image)
            arr = self.np.asarray(
                gray.resize((size, size), self.Image.Resampling.BILINEAR), dtype=self.np.float32
            ) / 127.5 - 1.0
            arrs.append(arr)
        x = self.torch.from_numpy(self.np.stack(arrs))[:, None].to(st["device"])
        with self.torch.no_grad():
            memory = self.idscribe_infer._pool_memory(model.encoder(x), st["mem_pool"])
            seqs = self.constrained_beam(
                model, None, tok._id_to_token, tok.bos_id, tok.eos_id,
                beam=self.beam, max_len=st["max_seq_len"], grammar=grammar, return_n=self.beam,
                memory=memory, use_bbox=st["use_bbox"],
            )
        results = []
        for entry in seqs:
            if entry and isinstance(entry[0], int):
                entry = [entry]
            out = []
            seen = set()
            for tokens in entry or []:
                ids = list(tokens[1:]) if tokens and tokens[0] == tok.bos_id else list(tokens)
                text = (tok.decode(ids, strip_special=True) or "").strip()
                if text and text not in seen:
                    seen.add(text)
                    out.append({"text": text})
                if len(out) >= self.top_k:
                    break
            results.append(out)
        return results

    def execution(self):
        return {"device": str(self.state["device"]), "warnings": []}


def _chise_default_model(source: str) -> str | None:
    match = re.search(r"add_argument\([^)]*['\"]--model['\"][^)]*default\s*=\s*['\"]([^'\"]+)['\"]", source)
    return match.group(1) if match else None


def _strip_chise_cli(source: str, filename: str):
    """Compile ids-recognizer.py keeping prompts and functions, dropping CLI/IPFS side effects."""
    skip_targets = {
        "parser", "args", "model_path", "model_separator_pos", "model_name",
        "model", "processor", "config", "proc", "stage1_CID", "stage2_CID",
        "IPFS_CID", "OUTPUT_PATH", "TSV_OUTPUT_PATH",
    }
    tree = ast.parse(source, filename=filename)
    kept = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            kept.append(node)
        elif isinstance(node, ast.Assign):
            names = set()
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
                elif isinstance(target, (ast.Tuple, ast.List)):
                    for elt in target.elts:
                        if isinstance(elt, ast.Name):
                            names.add(elt.id)
            if not (names & skip_targets):
                kept.append(node)
    module_ast = ast.Module(body=kept, type_ignores=[])
    ast.fix_missing_locations(module_ast)
    return compile(module_ast, filename, "exec")


def _install_mlx_stubs():
    """Install minimal mlx/mlx_vlm stubs when running CHISE ids-recognizer with an HTTP VLM backend."""
    if "mlx" not in sys.modules:
        mlx_pkg = types.ModuleType("mlx")
        mlx_core = types.ModuleType("mlx.core")
        mlx_pkg.core = mlx_core
        sys.modules["mlx"] = mlx_pkg
        sys.modules["mlx.core"] = mlx_core
    if "mlx_vlm" not in sys.modules:
        mlx_vlm = types.ModuleType("mlx_vlm")
        mlx_vlm.load = lambda *a, **kw: (None, None)
        mlx_vlm.generate = lambda *a, **kw: None
        prompt_utils = types.ModuleType("mlx_vlm.prompt_utils")
        prompt_utils.apply_chat_template = lambda *a, **kw: ""
        utils = types.ModuleType("mlx_vlm.utils")
        utils.load_config = lambda *a, **kw: {}
        mlx_vlm.prompt_utils = prompt_utils
        mlx_vlm.utils = utils
        sys.modules["mlx_vlm"] = mlx_vlm
        sys.modules["mlx_vlm.prompt_utils"] = prompt_utils
        sys.modules["mlx_vlm.utils"] = utils


def _openai_vlm_call(images, prompt: str, *, base_url: str, model: str, api_key: str | None, timeout: float) -> str:
    content = []
    for img_path in images:
        raw = Path(img_path).read_bytes()
        ext = Path(img_path).suffix.lower().lstrip(".") or "png"
        mime = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png", "webp": "webp", "gif": "gif"}.get(ext, "png")
        b64 = base64.b64encode(raw).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{b64}"}})
    clean_prompt = prompt.replace("<image>", "").strip()
    content.append({"type": "text", "text": clean_prompt})
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_tokens": 1024,
    }).encode("utf-8")
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    text = data["choices"][0]["message"]["content"]
    if isinstance(text, list):
        text = "".join(part.get("text", "") for part in text if isinstance(part, dict))
    return str(text)


class ChiseIdsRecognizerAdapter:
    """Adapter for CHISE/ids-recognizer (main or hybrid branch) via MLX or OpenAI-compatible VLM."""

    def __init__(self, args):
        app_root = args.app.resolve()
        script_path = app_root / "ids-recognizer.py"
        if not script_path.is_file():
            raise ValueError(f"missing chise-ids-recognizer file: {script_path.name}")
        source = script_path.read_text(encoding="utf-8")
        self.layout = "hybrid" if (app_root / "vlm_ocr.py").is_file() else "main"

        backend = getattr(args, "vlm_backend", "auto")
        base_url = getattr(args, "vlm_base_url", None)
        if backend == "auto":
            backend = "openai" if base_url else "mlx"
        self.backend = backend
        self.base_url = base_url
        self.timeout = float(getattr(args, "vlm_timeout", 120.0))

        model_name = getattr(args, "vlm_model", None)
        if not model_name:
            if backend == "mlx":
                model_name = _chise_default_model(source)
            if not model_name:
                raise ValueError("chise-ids-recognizer requires --vlm-model")
        self.model_name = model_name

        api_key = None
        api_key_env = getattr(args, "vlm_api_key_env", None)
        if api_key_env:
            api_key = os.environ.get(api_key_env)
            if not api_key:
                raise ValueError(f"environment variable {api_key_env!r} is not set")
        self._api_key = api_key

        if backend == "openai":
            if not base_url:
                raise ValueError("chise-ids-recognizer with openai backend requires --vlm-base-url")
            _install_mlx_stubs()
            model, processor, config = None, None, {}
        elif backend == "mlx":
            from mlx_vlm import load as mlx_load
            from mlx_vlm.utils import load_config as mlx_load_config
            model, processor = mlx_load(model_name)
            config = mlx_load_config(model_name)
        else:
            raise ValueError(f"unsupported vlm backend: {backend}")

        app_str = str(app_root)
        if app_str in sys.path:
            sys.path.remove(app_str)
        sys.path.insert(0, app_str)

        vlm_ocr_mod = None
        if self.layout == "hybrid":
            for mod_name in ("vlm_ocr", "stage1", "stage2"):
                sys.modules.pop(mod_name, None)
            vlm_ocr_mod = importlib.import_module("vlm_ocr")
            if backend == "openai":
                def _run_vlm(images, prompt, _model=None, _processor=None, _config=None):
                    return _openai_vlm_call(
                        images, prompt, base_url=self.base_url, model=self.model_name,
                        api_key=self._api_key, timeout=self.timeout,
                    )
                vlm_ocr_mod.run_VLM = _run_vlm

        mod = types.ModuleType("chise_ids_recognizer_loaded")
        mod.__file__ = str(script_path)
        code = _strip_chise_cli(source, str(script_path))
        exec(code, mod.__dict__)
        mod.model = model
        mod.processor = processor
        mod.config = config
        if self.layout == "main" and backend == "openai":
            def _run_vlm_main(images, prompt):
                return _openai_vlm_call(
                    images, prompt, base_url=self.base_url, model=self.model_name,
                    api_key=self._api_key, timeout=self.timeout,
                )
            mod.run_VLM = _run_vlm_main
        self._mod = mod
        self._vlm_ocr = vlm_ocr_mod

    def predict(self, images):
        results = []
        for idx, image in enumerate(images):
            with tempfile.TemporaryDirectory(prefix="chise_ids_") as tmpdir:
                img_path = Path(tmpdir) / f"glyph_{idx}.png"
                image.save(img_path, format="PNG")
                # Upstream hybrid/ids-recognizer.py references module global `image_file_name`.
                self._mod.image_file_name = str(img_path)
                with contextlib.redirect_stdout(io.StringIO()):
                    ids = self._mod.manage_OCR_for_glyph_image(
                        str(img_path), self._mod.prompt, tmpdir, tmpdir
                    )
            text = (ids or "").strip() if isinstance(ids, str) else ""
            results.append([{"text": text}] if text else [])
        return results

    def execution(self):
        device = f"openai:{self.base_url}" if self.backend == "openai" else "mlx"
        return {
            "device": device,
            "backend": self.backend,
            "model": self.model_name,
            "layout": self.layout,
            "warnings": [],
        }


def adapter_files(args) -> list[Path]:
    if args.system == "han2ids":
        source = ROOT / "src" / "han2ids"
        return [args.checkpoint] + [source / name for name in
                                    ("infer.py", "model.py", "grammar.py", "tokenizer.py",
                                     "tree.py", "dialects.py", "forms.py", "unified-forms.tsv")]
    if args.system == "openglyph-omni":
        app = args.app.resolve()
        for name in OMNI_FILES:
            if not (app / name).is_file():
                raise ValueError(f"missing OpenGlyph-Omni file: {name}")
        return [app / name for name in OMNI_FILES]
    if args.system == "idscribe":
        app = args.app.resolve()
        paths = [
            app / "assets" / "compactStruct_best.pt",
            app / "assets" / "compactStruct_vocab.txt",
            app / "idscribe" / "__init__.py",
            app / "idscribe" / "infer.py",
            app / "vendor" / "tools" / "grammar_decode.py",
        ]
        paths += sorted((app / "vendor" / "model").glob("*.py"))
        paths += sorted((app / "vendor" / "idsparser").glob("*.py"))
        for path in paths:
            if not path.is_file():
                raise ValueError(f"missing idscribe file: {path.name}")
        return paths
    if args.system == "chise-ids-recognizer":
        app = args.app.resolve()
        script = app / "ids-recognizer.py"
        if not script.is_file():
            raise ValueError(f"missing chise-ids-recognizer file: {script.name}")
        paths = [script]
        for optional in ("vlm_ocr.py", "stage1.py", "stage2.py"):
            cand = app / optional
            if cand.is_file():
                paths.append(cand)
        return paths
    model = args.app / "models" / "ids"
    config = json.loads((model / "inference_config.json").read_text(encoding="utf-8"))
    names = config["checkpoints"] + ["inference_config.json", config["output_policy"],
                                    "normalization.json", "vocab.json"]
    # Checkpoint names in a trusted config still must stay in the model directory.
    paths = []
    for name in names:
        path = (model / name).resolve()
        if not path.is_relative_to(model.resolve()) or not path.is_file():
            raise ValueError(f"invalid model file in config: {name}")
        paths.append(path)
    paths += [args.app / "glyphstudio" / name for name in ("inference.py", "runtime.py", "devices.py")]
    paths += sorted((args.app / "glyphstudio" / "vendor").glob("*.py"))
    return paths


def run(args, adapter_factory=None):
    dataset = args.dataset.resolve()
    rows = load_manifest(dataset)
    if args.limit is not None:
        rows = rows[:args.limit]
    output = args.output.resolve()
    if output == dataset or output.is_relative_to(dataset):
        raise ValueError("output must be outside the dataset directory")
    if args.cuda_memory_fraction is not None:
        if not isinstance(args.cuda_memory_fraction, (int, float)) or not 0 < args.cuda_memory_fraction <= 1:
            raise ValueError("CUDA memory fraction must be in (0, 1]")
        if args.device not in ("auto", "cuda"):
            raise ValueError("CUDA memory fraction requires --device auto or cuda")
    files = hash_files(adapter_files(args))
    metadata = {
        "format": "ids-inference-run-v1", "system": args.system,
        "manifest_sha256": file_hash(dataset / "inputs.jsonl"),
        "runner_sha256": file_hash(Path(__file__)), "files_sha256": files,
        "software": versions(),
        "settings": {"device_requested": args.device, "gpu_index": args.gpu_index,
                     "cuda_memory_fraction": args.cuda_memory_fraction,
                     "cuda_memory_cap_scope": "PyTorch CUDA allocator only" if args.cuda_memory_fraction is not None else None,
                     "batch_size": args.batch_size, "threads": args.threads,
                     "limit": args.limit,
                     "decode": (args.decode if args.system == "han2ids"
                                else "shipped-grammar-beam8-top5" if args.system == "idscribe"
                                else "long20k-greedy-raw-ids" if args.system == "openglyph-omni"
                                else "chise-vlm-pipeline" if args.system == "chise-ids-recognizer"
                                else "shipped-ensemble-beam"),
                     "vlm_backend": getattr(args, "vlm_backend", None) if args.system == "chise-ids-recognizer" else None,
                     "vlm_model": getattr(args, "vlm_model", None) if args.system == "chise-ids-recognizer" else None,
                     "vlm_base_url": getattr(args, "vlm_base_url", None) if args.system == "chise-ids-recognizer" else None,
                     "tta": not args.no_tta if args.system == "han2ids" else None,
                     "dialect": getattr(args, "dialect", "raw") if args.system == "han2ids" else None,
                     "reading": "unified" if args.system == "han2ids" else None,
                     "pooling_dialect": ("unified" if args.dialect == "raw" else args.dialect)
                     if args.system == "han2ids" and args.decode == "beam5-pooled" else None,
                     "score_note": ("Summed completed sequence probabilities after dialect normalization"
                                    if args.system == "han2ids" and args.decode == "beam5-pooled"
                                    else "Shipped batched decoder can accumulate extra EOS scores for finished rows; "
                                    "scores are not comparable to single-image CLI confidence"
                                    if args.system == "han2ids" and args.decode == "greedy-batched" else None),
                     "concurrency": "single-process, serial batches",
                     "timing": "not measured; this is not a speed benchmark"},
        "samples": len(rows), "initialization_error": None, "batch_failures": [],
    }
    if args.system == "glyphstudio":
        metadata["model_config"] = json.loads((args.app / "models" / "ids" / "inference_config.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=False)
    adapter = None
    try:
        if args.cuda_memory_fraction is not None:
            import torch
            if not torch.cuda.is_available() or args.gpu_index >= torch.cuda.device_count():
                raise RuntimeError("CUDA memory limit requested but CUDA device is unavailable")
            torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction, args.gpu_index)
        adapters = {
            "han2ids": HanAdapter,
            "glyphstudio": GlyphAdapter,
            "openglyph-omni": OpenGlyphOmniAdapter,
            "idscribe": IdscribeAdapter,
            "chise-ids-recognizer": ChiseIdsRecognizerAdapter,
        }
        adapter = (adapter_factory or adapters[args.system])(args)
        metadata["initial_execution"] = adapter.execution()
    except Exception as exc:
        metadata["initialization_error"] = error_text(exc)
        metadata["initial_execution"] = None

    def failure(row, exc, execution=None):
        return {"sample_id": row["sample_id"], "status": "error", "candidates": [],
                "error": error_text(exc), "execution": execution}

    def infer_one_batch(batch):
        indexes, images, records = [], [], [None] * len(batch)
        for i, row in enumerate(batch):
            try:
                image = open_image(dataset, row)
                if adapter is None:
                    image.close()
                    raise RuntimeError("adapter initialization failed: " + metadata["initialization_error"])
                indexes.append(i)
                images.append(image)
            except Exception as exc:
                records[i] = failure(row, exc, adapter.execution() if adapter else None)
        def predict_group(group_indexes, group_images):
            try:
                results = adapter.predict(group_images)
                if len(results) != len(group_images):
                    raise RuntimeError("adapter returned wrong batch length")
            except Exception as exc:
                execution = adapter.execution()
                metadata["batch_failures"].append({"sample_ids": [batch[i]["sample_id"] for i in group_indexes],
                                                   "error": error_text(exc), "execution": execution})
                if len(group_images) > 1:
                    # A single bad image must not cause other images to disappear.
                    for i, image in zip(group_indexes, group_images):
                        predict_group([i], [image])
                else:
                    records[group_indexes[0]] = failure(batch[group_indexes[0]], exc, execution)
                return
            execution = adapter.execution()
            for i, candidates in zip(group_indexes, results):
                try:
                    if not isinstance(candidates, list) or not candidates:
                        raise ValueError("adapter returned no candidates")
                    ranked = []
                    for rank, item in enumerate(candidates, 1):
                        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                            raise ValueError("invalid adapter candidate")
                        ranked.append({**item, "rank": rank})
                    json.dumps(ranked, allow_nan=False)
                    records[i] = {"sample_id": batch[i]["sample_id"], "status": "ok",
                                  "candidates": ranked, "error": None, "execution": execution}
                except (ValueError, TypeError) as exc:
                    records[i] = failure(batch[i], exc, execution)

        if images:
            try:
                predict_group(indexes, images)
            finally:
                for image in images:
                    image.close()
        return records

    with (output / "predictions.jsonl").open("x", encoding="utf-8") as handle:
        for start in range(0, len(rows), args.batch_size):
            for record in infer_one_batch(rows[start:start + args.batch_size]):
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    metadata["final_execution"] = adapter.execution() if adapter else None
    (output / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metadata


def positive(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def cuda_fraction(value):
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number in (0, 1]") from exc
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError("must be in (0, 1]")
    return number


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--system", choices=("han2ids", "glyphstudio", "idscribe", "chise-ids-recognizer", "openglyph-omni"), required=True)
    p.add_argument("--checkpoint", type=Path, help="trusted han2ids checkpoint")
    p.add_argument("--app", type=Path, help="trusted GlyphStudio, IDScribe, CHISE ids-recognizer or OpenGlyph-Omni release root")
    p.add_argument("--vlm-backend", choices=("auto", "mlx", "openai"), default="auto",
                   help="VLM backend for chise-ids-recognizer (default: auto)")
    p.add_argument("--vlm-base-url", type=str, default=None,
                   help="OpenAI-compatible VLM base URL for chise-ids-recognizer (e.g. http://127.0.0.1:8000/v1)")
    p.add_argument("--vlm-model", type=str, default=None,
                   help="VLM model path/name for chise-ids-recognizer")
    p.add_argument("--vlm-api-key-env", type=str, default=None,
                   help="environment variable holding bearer token for OpenAI-compatible VLM endpoint")
    p.add_argument("--vlm-timeout", type=float, default=120.0,
                   help="HTTP timeout in seconds for OpenAI-compatible VLM calls")
    p.add_argument("--output", type=Path, required=True, help="new output directory")
    p.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    p.add_argument("--gpu-index", type=int, default=0)
    p.add_argument("--cuda-memory-fraction", type=cuda_fraction,
                   help="cap PyTorch's CUDA allocator on the selected GPU (0 < fraction <= 1); default uncapped")
    p.add_argument("--threads", type=positive, default=4)
    p.add_argument("--batch-size", type=positive, default=1)
    p.add_argument("--limit", type=positive)
    p.add_argument("--decode", choices=("greedy", "greedy-batched", "beam5", "beam5-batched", "beam5-pooled"),
                   default="greedy", help="beam5-pooled sums equivalent tree probabilities across completed beams")
    p.add_argument("--dialect", choices=("raw", "zitools"), default="raw", help="han2ids dual-dialect prefix mode")
    p.add_argument("--no-tta", action="store_true", help="han2ids em-box only")
    p.add_argument("--adapter-dir", type=Path, default=None, help="directory with router.pt and adapter-*.pt")
    p.add_argument("--router", type=Path, default=None, help="override router.pt path")
    p.add_argument("--router-threshold", type=float, default=0.65, help="min router confidence to activate an adapter")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.gpu_index < 0:
        p.error("--gpu-index must be nonnegative")
    vlm_flags_used = (
        args.vlm_backend != "auto"
        or args.vlm_base_url is not None
        or args.vlm_model is not None
        or args.vlm_api_key_env is not None
        or args.vlm_timeout != 120.0
    )
    if args.system != "chise-ids-recognizer" and vlm_flags_used:
        p.error("--vlm-* flags apply only to chise-ids-recognizer")
    if args.system == "chise-ids-recognizer":
        resolved_backend = "openai" if (args.vlm_backend == "auto" and args.vlm_base_url) else (
            "mlx" if args.vlm_backend == "auto" else args.vlm_backend
        )
        if resolved_backend == "openai" and (not args.vlm_base_url or not args.vlm_model):
            p.error("chise-ids-recognizer with openai backend requires --vlm-base-url and --vlm-model")
        if args.vlm_timeout <= 0:
            p.error("--vlm-timeout must be positive")
    if args.system == "han2ids":
        if args.checkpoint is None or args.app is not None:
            p.error("han2ids requires --checkpoint and disallows --app")
        if args.gpu_index != 0:
            p.error("han2ids accepts only --gpu-index 0")
        if args.decode in ("greedy-batched", "beam5-batched") and not args.no_tta:
            p.error(f"--decode {args.decode} requires --no-tta")
    elif args.app is None or args.checkpoint is not None:
        p.error(f"{args.system} requires --app and disallows --checkpoint")
    elif args.decode != "greedy" or args.no_tta:
        p.error("--decode and --no-tta apply only to han2ids")
    try:
        run(args)
    except (OSError, ValueError, KeyError) as exc:
        p.exit(2, f"error: {error_text(exc)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
