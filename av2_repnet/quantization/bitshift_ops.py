"""
Saturation-Safe Three-Branch Bit-Shift Operator R_shift(z, Delta_s, b_out)
and STE Quantization Primitives.

Implements Eq. (28) and Eqs. (26)-(27) of the AV2-SA-RepNet manuscript.
"""

from __future__ import annotations

import math
import numpy as np
import torch


def r_shift_int32_np(z: np.ndarray, delta_s: int, b_out: int) -> np.ndarray:
    """
    Exact bit-exact NumPy int32 implementation of Eq. (28):
      R_shift(z, delta_s, b_out):
        - delta_s > 0: clamp((z + 2^(delta_s - 1)) >>_arith delta_s, Q_min, Q_max)
        - delta_s == 0: clamp(z, Q_min, Q_max)
        - delta_s < 0: clamp(z, ceil(Q_min * 2^delta_s), floor(Q_max * 2^delta_s)) << (-delta_s)
    """
    z32 = np.asarray(z, dtype=np.int32)
    q_min = -(1 << (b_out - 1))
    q_max = (1 << (b_out - 1)) - 1

    if delta_s > 0:
        # Use int64 only for assertion check if desired; actual arithmetic is pure int32
        half = np.int32(1 << (delta_s - 1))
        shifted = (z32 + half) >> np.int32(delta_s)
        return np.clip(shifted, q_min, q_max).astype(np.int32)
    elif delta_s == 0:
        return np.clip(z32, q_min, q_max).astype(np.int32)
    else:
        shift_l = -delta_s
        pre_min = math.ceil(q_min * (2.0 ** delta_s))
        pre_max = math.floor(q_max * (2.0 ** delta_s))
        clamped = np.clip(z32, pre_min, pre_max).astype(np.int32)
        return (clamped << np.int32(shift_l)).astype(np.int32)


def round_half_up_ste(x: torch.Tensor) -> torch.Tensor:
    """Round-half-up floor(x + 0.5) with Straight-Through Estimator (STE) gradient."""
    y = torch.floor(x + 0.5)
    return x + (y - x).detach()


def fake_quant_activation_ste(x: torch.Tensor, s_a: int, b_a: int) -> torch.Tensor:
    """
    Static frozen power-of-two activation fake quantization with STE:
      x_hat = clamp(floor(x * 2^s_a + 0.5), -2^(b_a-1), 2^(b_a-1)-1) * 2^(-s_a).
    """
    scale = 2.0 ** s_a
    q_min = float(-(1 << (b_a - 1)))
    q_max = float((1 << (b_a - 1)) - 1)
    q = torch.clamp(round_half_up_ste(x * scale), q_min, q_max)
    return q * (2.0 ** (-s_a))


def quantize_weight_int8_ste(
    w: torch.Tensor, s_w: torch.Tensor, b_w: int = 8
) -> torch.Tensor:
    """
    Eq. (26) with STE: per-channel power-of-two symmetric weight fake quantization.
    s_w: IntTensor of shape (C_out,)
    """
    shape = [w.shape[0]] + [1] * (w.ndim - 1)
    scale = torch.pow(2.0, s_w.to(w.dtype)).view(shape)
    inv_scale = torch.pow(2.0, -s_w.to(w.dtype)).view(shape)
    q_min = float(-(1 << (b_w - 1)))
    q_max = float((1 << (b_w - 1)) - 1)
    q = torch.clamp(round_half_up_ste(w * scale), q_min, q_max)
    return q * inv_scale


def quantize_bias_int32_ste(
    b: torch.Tensor, s_w: torch.Tensor, s_a: int, bound: int = (1 << 28)
) -> torch.Tensor:
    """Eq. (27) with STE: product-aligned bias quantized to [-2^28, 2^28 - 1]."""
    exp = s_w.to(b.dtype) + float(s_a)
    scale = torch.pow(2.0, exp)
    inv_scale = torch.pow(2.0, -exp)
    q = torch.clamp(round_half_up_ste(b * scale), float(-bound), float(bound - 1))
    return q * inv_scale


def r_shift_ste_torch(z_int: torch.Tensor, delta_s: int, b_out: int) -> torch.Tensor:
    """PyTorch int32 exact evaluation of Eq. (28) (for bit-exact verification)."""
    z_np = z_int.detach().cpu().numpy().astype(np.int32)
    out_np = r_shift_int32_np(z_np, delta_s, b_out)
    return torch.from_numpy(out_np).to(z_int.device)
