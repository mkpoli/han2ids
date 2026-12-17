"""Tests for the opset-17 in-graph ONNX clean-up module."""
from __future__ import annotations

import numpy as np
import torch

from han2ids.onnx_cleanup import OnnxCleanup


def _to_tensor(gray_u8: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(gray_u8.astype(np.float32) / 255.0)
    return ((x - 0.5) * 2.0).unsqueeze(0).unsqueeze(0).expand(1, 3, -1, -1).contiguous()


def _to_u8(tensor: torch.Tensor) -> np.ndarray:
    arr = ((tensor[0, 0].detach().numpy() + 1.0) * 0.5 * 255.0).clip(0, 255)
    return arr.astype(np.uint8)


def test_clean_glyph_and_small_dot_are_preserved() -> None:
    arr = np.full((224, 224), 255, dtype=np.uint8)
    # Main stroke (80x12) + legitimate 丶 dot (8x10)
    arr[60:72, 70:150] = 0
    arr[110:120, 106:114] = 0

    mod = OnnxCleanup().eval()
    out = _to_u8(mod(_to_tensor(arr)))

    # Main stroke and legitimate 8x10 dot remain dark
    assert out[66, 110] < 30
    assert out[115, 110] < 30
    # Background stays white
    assert out[10, 10] > 245


def test_dark_specks_are_erased() -> None:
    arr = np.full((224, 224), 255, dtype=np.uint8)
    # Main stroke
    arr[60:72, 60:160] = 0
    # Isolated 3x3 and 4x4 dark speckles
    arr[20:23, 20:23] = 0
    arr[180:184, 170:174] = 20

    mod = OnnxCleanup().eval()
    out = _to_u8(mod(_to_tensor(arr)))

    assert out[66, 110] < 30
    assert out[21, 21] > 240
    assert out[182, 172] > 240


def test_shaded_and_inverted_inputs_are_normalized() -> None:
    arr = np.full((224, 224), 210, dtype=np.uint8)
    # Left-to-right shading ramp
    ramp = np.linspace(-45, 25, 224, dtype=np.float32)[None, :]
    shaded = np.clip(arr.astype(np.float32) + ramp, 0, 255).astype(np.uint8)
    shaded[80:94, 70:150] = 55

    mod = OnnxCleanup().eval()
    out_shaded = _to_u8(mod(_to_tensor(shaded)))
    assert out_shaded[10, 10] > 235
    assert out_shaded[10, 210] > 235
    assert out_shaded[87, 110] < 80

    # Inverted light-on-dark
    inv = np.full((224, 224), 20, dtype=np.uint8)
    inv[80:94, 70:150] = 235
    out_inv = _to_u8(mod(_to_tensor(inv)))
    assert out_inv[10, 10] > 235
    assert out_inv[87, 110] < 40


def test_gray_canvas_strokes_stretch_to_black_and_blank_stays_white() -> None:
    mod = OnnxCleanup().eval()
    for stroke_val in (102, 153):  # #666 and #999 drawing canvas strokes on white
        arr = np.full((224, 224), 255, dtype=np.uint8)
        arr[60:76, 50:174] = stroke_val
        arr[60:170, 104:120] = stroke_val
        out = _to_u8(mod(_to_tensor(arr)))
        assert out[68, 112] < 25, f"stroke {stroke_val} stayed too light: {out[68, 112]}"
        assert out[10, 10] > 248

    blank = np.full((224, 224), 255, dtype=np.uint8)
    out_blank = _to_u8(mod(_to_tensor(blank)))
    assert out_blank.min() > 250


def test_onnx_export_roundtrip(tmp_path) -> None:
    import onnxruntime as ort

    mod = OnnxCleanup().eval()
    dummy = torch.zeros(1, 3, 224, 224)
    onnx_path = tmp_path / "cleanup.onnx"
    torch.onnx.export(
        mod,
        (dummy,),
        str(onnx_path),
        input_names=["images"],
        output_names=["cleaned"],
        opset_version=17,
        dynamo=False,
        do_constant_folding=True,
        training=torch.onnx.TrainingMode.EVAL,
    )
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    arr = np.full((224, 224), 255, dtype=np.uint8)
    arr[60:72, 60:160] = 0
    arr[20:23, 20:23] = 0
    x = _to_tensor(arr)
    y_pt = mod(x).detach().numpy()
    y_ort = sess.run(None, {"images": x.numpy()})[0]
    assert np.allclose(y_pt, y_ort, atol=1e-4)
