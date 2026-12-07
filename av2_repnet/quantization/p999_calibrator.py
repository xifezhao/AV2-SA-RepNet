"""
One-Shot P99.9-Frozen Static Activation Calibration and Theorem 1 Non-Overflow Verification.

Implements Eq. (23) and Theorem 1 (Section IV-C) of the AV2-SA-RepNet manuscript.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Tuple
import numpy as np
import torch
import torch.nn as nn

from .l1_projection import compute_per_channel_sw, project_l1_ball_channelwise


THEOREM1_INT32_BOUND = 1_342_701_568  # 2^30 + 2^28 + 2^19 = 1,342,701,568 (~2^30.32 < 2^31 - 1)
INT32_MAX = (1 << 31) - 1


def compute_p999_shift(abs_samples: np.ndarray, bit_width: int, eps: float = 1e-6) -> int:
    """Eq. (23): s_A = floor(log2((2^(b_A - 1) - 1) / max(P_99.9(|A|), eps)))."""
    p999 = float(np.percentile(abs_samples, 99.9))
    max_int = float((1 << (bit_width - 1)) - 1)
    return int(math.floor(math.log2(max_int / max(p999, eps))))


class P999StaticCalibrator:
    """
    Collects activation magnitudes across a representative calibration loader
    at the Stage-2/Stage-3 boundary (k = K_2, strictly AFTER 5-branch folding)
    and permanently freezes all activation shift exponents s_A^(l).
    """

    def __init__(self, bit_depth: int = 10, max_samples_per_tensor: int = 500_000):
        self.bit_depth = bit_depth
        self.max_samples = max_samples_per_tensor
        self._buffers: Dict[str, List[np.ndarray]] = {}

    def _record(self, key: str, tensor: torch.Tensor) -> None:
        arr = tensor.detach().abs().reshape(-1).cpu().numpy()
        if arr.size > 16384:
            step = max(1, arr.size // 16384)
            arr = arr[::step]
        self._buffers.setdefault(key, []).append(arr)

    @torch.no_grad()
    def calibrate(
        self,
        model: nn.Module,
        calib_batches: Iterable[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        device: torch.device,
    ) -> Dict[str, int]:
        """
        Run one-shot calibration on a folded AV2SARepNet.
        Returns frozen shift dictionary for all tensors in Table III.
        """
        assert getattr(model, "deploy", False), "Model MUST be folded (switch_to_deploy) before P99.9 calibration!"
        model.eval()
        self._buffers.clear()

        for batch in calib_batches:
            y, cb, cr, s_cont, s_cat = [t.to(device) for t in batch[:5]]
            from ..models.dyadic_io import space_to_depth_420

            x_t = space_to_depth_420(y, cb, cr)
            self._record("stem_in", x_t)

            e_s = None
            if model.use_syntax and model.syntax_encoder is not None:
                s_emb = model.syntax_encoder.embed_categorical(s_cat)
                s_t = torch.cat([s_cont, s_emb], dim=1)
                self._record("syn_in", s_t)
                h1 = torch.relu(model.syntax_encoder.conv1(s_t))
                self._record("syn_conv1_out", h1)
                e_s = torch.relu(model.syntax_encoder.conv2(h1))
                self._record("syn_conv2_out", e_s)

            f = model.stem(x_t)
            self._record("highway", f)

            for idx, blk in enumerate(model.blocks):
                h_dw = blk.forward_dw(f)
                self._record(f"blk{idx}_dw_out", h_dw)
                u = blk.pw1(h_dw)
                self._record(f"blk{idx}_pw1_out", u)
                u1, u2 = torch.chunk(u, 2, dim=1)
                g = u1 * u2
                self._record(f"blk{idx}_gate_out", g)
                if blk.use_sft and blk.sft_proj is not None and e_s is not None:
                    gb = blk.sft_proj(e_s)
                    gamma_low, beta_low = torch.chunk(gb, 2, dim=1)
                    self._record(f"blk{idx}_sft_gamma", gamma_low)
                    gb_up = torch.nn.functional.interpolate(gb, scale_factor=2, mode="nearest")
                    gamma, beta = torch.chunk(gb_up, 2, dim=1)
                    g = (1.0 + gamma) * g + beta
                    self._record(f"blk{idx}_sft_out", g)
                delta = blk.pw2(g)
                f = f + delta
                self._record("highway", f)

            dx_t = model.tail(f)
            self._record("tail_out", dx_t)

        scales: Dict[str, int] = {}
        # Stem input X_t is exact 2^-B normalized (B=10 -> integer sample in [0, 1023] at scale B=10)
        scales["stem_in"] = self.bit_depth

        def _get_arr(k: str) -> np.ndarray:
            arr = np.concatenate(self._buffers[k])
            if arr.size > self.max_samples:
                arr = arr[: self.max_samples]
            return arr

        # Shared INT16 highway scale s_hw (Section IV-B2 item 4)
        scales["highway"] = compute_p999_shift(_get_arr("highway"), bit_width=16)

        if "syn_in" in self._buffers:
            scales["syn_in"] = compute_p999_shift(_get_arr("syn_in"), bit_width=8)
            scales["syn_conv1_out"] = compute_p999_shift(_get_arr("syn_conv1_out"), bit_width=8)
            scales["syn_conv2_out"] = compute_p999_shift(_get_arr("syn_conv2_out"), bit_width=8)

        for idx, blk in enumerate(model.blocks):
            scales[f"blk{idx}_dw_out"] = compute_p999_shift(_get_arr(f"blk{idx}_dw_out"), bit_width=8)
            s_u = compute_p999_shift(_get_arr(f"blk{idx}_pw1_out"), bit_width=8)
            scales[f"blk{idx}_pw1_out"] = s_u
            # Eq. (30): setting s_G = 2 * s_U maps [-16256, 16384] directly into INT16 with zero truncation
            scales[f"blk{idx}_gate_out"] = 2 * s_u
            if blk.use_sft:
                # Section IV-B2 item 3: s_gamma in [0, 7] so |2^{s_gamma} + gamma_int| <= 255
                s_gam_raw = compute_p999_shift(_get_arr(f"blk{idx}_sft_gamma"), bit_width=8)
                scales[f"blk{idx}_sft_gamma"] = max(0, min(7, s_gam_raw))
                scales[f"blk{idx}_sft_out"] = compute_p999_shift(_get_arr(f"blk{idx}_sft_out"), bit_width=16)

        scales["tail_out"] = compute_p999_shift(_get_arr("tail_out"), bit_width=16)
        return scales


@torch.no_grad()
def verify_theorem1_margin(model: nn.Module) -> Dict[str, float]:
    """
    Static algebraic verification of Theorem 1 on every convolutional layer:
      - Checks ||W_hat_{c,int}||_1 <= 2^15 for all channels c
      - Computes worst-case algebraic bound M_L1 * 2^15 + 2^28 + 2^19 <= 1,342,701,568 (< 2^31 - 1)
    """
    max_l1_int = 0
    worst_layer = ""
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d):
            w = mod.weight.data
            s_w = compute_per_channel_sw(w)
            w_proj = project_l1_ball_channelwise(w, s_w)
            shape = [w.shape[0]] + [1] * (w.ndim - 1)
            scale = torch.pow(2.0, s_w.to(w.dtype)).view(shape)
            w_int = torch.clamp(torch.floor(w_proj * scale + 0.5), -128.0, 127.0)
            l1_per_c = w_int.abs().reshape(w.shape[0], -1).sum(dim=1)
            layer_max = int(l1_per_c.max().item())
            if layer_max > max_l1_int:
                max_l1_int = layer_max
                worst_layer = name

    worst_acc_bound = max_l1_int * (1 << 15) + (1 << 28) + (1 << 19)
    assert max_l1_int <= (1 << 15), f"Theorem 1 violated at {worst_layer}: M_L1={max_l1_int} > 32768"
    assert worst_acc_bound <= THEOREM1_INT32_BOUND < INT32_MAX, (
        f"Theorem 1 INT32 bound exceeded: {worst_acc_bound}"
    )
    return {
        "max_l1_int": float(max_l1_int),
        "worst_layer": worst_layer,
        "algebraic_acc_bound": float(worst_acc_bound),
        "algebraic_acc_log2": math.log2(worst_acc_bound),
        "int32_headroom_bits": math.log2(INT32_MAX) - math.log2(worst_acc_bound),
    }
