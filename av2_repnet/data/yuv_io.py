"""10-bit 4:2:0 YUV (yuv420p10le) I/O and exact BT.709 limited-range conversion."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple
import numpy as np


def read_yuv420p10le_frame(
    path: str | Path, width: int, height: int, frame_idx: int = 0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a single 10-bit 4:2:0 frame returning (Y, Cb, Cr) uint16 arrays."""
    y_sz = width * height
    uv_sz = (width // 2) * (height // 2)
    frame_bytes = (y_sz + 2 * uv_sz) * 2
    with open(path, "rb") as f:
        f.seek(frame_idx * frame_bytes)
        buf = f.read(frame_bytes)
    if len(buf) != frame_bytes:
        raise EOFError(f"Short read on {path} frame {frame_idx}: got {len(buf)}/{frame_bytes} bytes")
    raw = np.frombuffer(buf, dtype="<u2")
    y = raw[:y_sz].reshape(height, width).copy()
    cb = raw[y_sz : y_sz + uv_sz].reshape(height // 2, width // 2).copy()
    cr = raw[y_sz + uv_sz :].reshape(height // 2, width // 2).copy()
    return y, cb, cr


def write_yuv420p10le_frame(
    path: str | Path,
    y: np.ndarray,
    cb: np.ndarray,
    cr: np.ndarray,
    append: bool = False,
) -> None:
    """Write a single 10-bit 4:2:0 frame in little-endian uint16 format."""
    mode = "ab" if append else "wb"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, mode) as f:
        f.write(np.ascontiguousarray(y, dtype="<u2").tobytes())
        f.write(np.ascontiguousarray(cb, dtype="<u2").tobytes())
        f.write(np.ascontiguousarray(cr, dtype="<u2").tobytes())


def yuv420_to_rgb_bt709(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    """Exact BT.709 limited-range 10-bit YUV (dyadic [0,1)) to 8-bit lossless RGB."""
    cb_up = np.repeat(np.repeat(cb, 2, axis=0), 2, axis=1)
    cr_up = np.repeat(np.repeat(cr, 2, axis=0), 2, axis=1)

    yn = (y - 64.0 / 1024.0) * (1024.0 / 876.0)
    cbn = (cb_up - 512.0 / 1024.0) * (1024.0 / 896.0)
    crn = (cr_up - 512.0 / 1024.0) * (1024.0 / 896.0)

    r = yn + 1.5748 * crn
    g = yn - 0.187324 * cbn - 0.468124 * crn
    b = yn + 1.8556 * cbn
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
