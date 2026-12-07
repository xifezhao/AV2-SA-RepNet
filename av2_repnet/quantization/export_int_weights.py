"""
Binary Weight & Scale Exporter (.av2rep) for Standalone C++17 & CUDA Integer Engines.

Format specification (little-endian, strictly deterministic):
  Header (9 x int32):
    magic ('AV2R' = 0x52325641), version (1), C, N, C_s, bit_depth,
    s_syn_in, s_tail, use_syntax (0/1)
  Payload (ordered identically to C++17 loader):
    1. 6 embedding tables (int8): V_j * d_j bytes each
    2. syn.conv1, syn.conv2: int8 w, int32 b, int32 ds
    3. stem: int8 w, int32 b, int32 ds
    4. For idx in 0..N-1:
         dw, pw1: int8 w, int32 b, int32 ds
         s_u (int32), s_g (int32)
         if (idx + 1) % 2 == 0 and use_syntax:
           s_gam (int32), s_sft_out (int32)
           sft_gam (w, b, ds), sft_bet (w, b, ds)
         pw2: int8 w, int32 b, int32 ds
    5. tail: int8 w, int32 b, int32 ds
"""

from __future__ import annotations

import struct
from pathlib import Path
import numpy as np

from .qat_wrapper import QuantizedAV2SARepNet
from .p999_calibrator import verify_theorem1_margin


AV2REP_MAGIC = 0x52325641  # 'AV2R'


def _write_conv(f, params: dict, prefix: str) -> None:
    w = np.ascontiguousarray(params[f"{prefix}.w"], dtype=np.int8)
    b = np.ascontiguousarray(params[f"{prefix}.b"], dtype=np.int32)
    ds = np.ascontiguousarray(params[f"{prefix}.ds"], dtype=np.int32)
    f.write(w.tobytes())
    f.write(b.tobytes())
    f.write(ds.tobytes())


def export_av2rep_binary(qmodel: QuantizedAV2SARepNet, out_path: str | Path) -> dict:
    """Verify Theorem 1 and export deterministic binary model for C++17/CUDA engines."""
    margin = verify_theorem1_margin(qmodel.model)
    params = qmodel.extract_integer_parameters()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    m = qmodel.model
    use_syn = 1 if (m.use_syntax and m.syntax_encoder is not None) else 0
    s_syn_in = qmodel.scales.get("syn_in", 0)
    s_tail = qmodel.scales["tail_out"]

    with open(out_path, "wb") as f:
        header = struct.pack(
            "<9i",
            AV2REP_MAGIC,
            1,
            m.channels,
            m.num_blocks,
            m.c_s,
            qmodel.bit_depth,
            s_syn_in,
            s_tail,
            use_syn,
        )
        f.write(header)

        if use_syn:
            for j in range(6):
                e = np.ascontiguousarray(params[f"emb.{j}"], dtype=np.int8)
                f.write(e.tobytes())
            _write_conv(f, params, "syn.conv1")
            _write_conv(f, params, "syn.conv2")

        _write_conv(f, params, "stem")

        for idx in range(m.num_blocks):
            _write_conv(f, params, f"blk.{idx}.dw")
            _write_conv(f, params, f"blk.{idx}.pw1")
            s_u = qmodel.scales[f"blk{idx}_pw1_out"]
            s_g = qmodel.scales[f"blk{idx}_gate_out"]
            f.write(struct.pack("<2i", s_u, s_g))

            if use_syn and ((idx + 1) % 2 == 0):
                s_gam = qmodel.scales[f"blk{idx}_sft_gamma"]
                s_sft_out = qmodel.scales[f"blk{idx}_sft_out"]
                f.write(struct.pack("<2i", s_gam, s_sft_out))
                _write_conv(f, params, f"blk.{idx}.sft_gam")
                _write_conv(f, params, f"blk.{idx}.sft_bet")

            _write_conv(f, params, f"blk.{idx}.pw2")

        _write_conv(f, params, "tail")

    return margin
