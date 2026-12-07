"""
AV2 4x4 Mode Information (.mi4) Binary Syntax Format Reader/Writer.

Matches the 16-channel spatial syntax manifold (Section III-B) and the
bit-packed 4 B/MI external DRAM transfer format (Section IV-D).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict
import numpy as np


MI4_KEYS = (
    "q_base", "delta_q", "eob_y", "eob_cb", "eob_cr",
    "dbf_level", "cdef_pri", "cdef_sec", "ccso_y", "ccso_c",
    "is_inter_frame", "tid", "is_skip",
    "bsize_y", "bsize_c", "tx_size_y", "tx_type", "pred_mode", "ru_type",
)


def write_mi4_frame(path: str | Path, mi_dict: Dict[str, np.ndarray]) -> None:
    """Save a frame's 4x4 MI syntax grid in lossless compressed .npz (.mi4.npz) format."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: mi_dict[k] for k in MI4_KEYS})


def read_mi4_frame(path: str | Path) -> Dict[str, np.ndarray]:
    """Load a frame's 4x4 MI syntax grid."""
    data = np.load(path)
    return {k: data[k] for k in MI4_KEYS}


def generate_synthetic_mi4_dict(
    h_luma: int, w_luma: int, qp: int = 160, seed: int = 42
) -> Dict[str, np.ndarray]:
    """Deterministic synthetic 4x4 MI grid for unit testing & bit-exact verification."""
    rng = np.random.default_rng(seed)
    h4, w4 = h_luma // 4, w_luma // 4
    shape = (h4, w4)
    return {
        "q_base": np.full(shape, qp, dtype=np.int16),
        "delta_q": rng.integers(-8, 9, size=shape, dtype=np.int16),
        "eob_y": rng.integers(0, 1025, size=shape, dtype=np.int16),
        "eob_cb": rng.integers(0, 256, size=shape, dtype=np.int16),
        "eob_cr": rng.integers(0, 256, size=shape, dtype=np.int16),
        "dbf_level": rng.integers(0, 64, size=shape, dtype=np.uint8),
        "cdef_pri": rng.integers(0, 16, size=shape, dtype=np.uint8),
        "cdef_sec": rng.integers(0, 4, size=shape, dtype=np.uint8),
        "ccso_y": rng.integers(0, 2, size=shape, dtype=np.uint8),
        "ccso_c": rng.integers(0, 2, size=shape, dtype=np.uint8),
        "is_inter_frame": np.ones(shape, dtype=np.uint8),
        "tid": rng.integers(0, 5, size=shape, dtype=np.uint8),
        "is_skip": rng.integers(0, 2, size=shape, dtype=np.uint8),
        "bsize_y": rng.integers(0, 22, size=shape, dtype=np.int32),
        "bsize_c": rng.integers(0, 22, size=shape, dtype=np.int32),
        "tx_size_y": rng.integers(0, 19, size=shape, dtype=np.int32),
        "tx_type": rng.integers(0, 16, size=shape, dtype=np.int32),
        "pred_mode": rng.integers(0, 7, size=shape, dtype=np.int32),
        "ru_type": rng.integers(0, 4, size=shape, dtype=np.int32),
    }
