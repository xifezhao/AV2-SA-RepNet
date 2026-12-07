"""
Post-Folding Hybrid W8A8/A16 QAT Wrapper and Exact Pure-Integer Reference Executor.

Implements:
  - Table III layer-wise bit-width schedule (W8A16 on Stem/DW/PW2/Tail/Highway,
    W8A8 on Syntax/PW1, INT8xINT8->INT16 SimpleGate, INT32 product-domain SFT beta)
  - Stage-3 QAT forward pass with STE + post-step floating-point L1 projection
  - Pure int32 bit-exact inference (mirroring C++17 engine bit-for-bit) with
    peak |Acc + 2^(Delta_s - 1)| instrumentation for Table VII verification.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.av2_sa_repnet import AV2SARepNet
from ..models.dyadic_io import space_to_depth_420, depth_to_space_420
from .l1_projection import compute_per_channel_sw, project_l1_ball_channelwise
from .bitshift_ops import (
    fake_quant_activation_ste,
    quantize_weight_int8_ste,
    quantize_bias_int32_ste,
    r_shift_int32_np,
)


def _conv2d_int32_np(
    x_int: np.ndarray,
    w_int: np.ndarray,
    b_int: np.ndarray,
    delta_s: np.ndarray,
    b_out: int,
    groups: int = 1,
    padding: int = 0,
    peak_acc_tracker: List[int] = None,
) -> np.ndarray:
    """
    Pure int32 reference 2D convolution with reflective padding and Eq. (28) R_shift.
    x_int: (C_in, H, W) int32
    w_int: (C_out, C_in//groups, kH, kW) int32
    b_int: (C_out,) int32
    delta_s: (C_out,) int32
    """
    c_in, h, w = x_int.shape
    c_out, c_per_g, kh, kw = w_int.shape
    if padding > 0:
        x_pad = np.pad(x_int, ((0, 0), (padding, padding), (padding, padding)), mode="reflect")
    else:
        x_pad = x_int

    out = np.zeros((c_out, h, w), dtype=np.int32)
    # Vectorized over spatial (h, w) using int32 accumulation (exact two's complement)
    if groups == c_in and groups == c_out:
        for c in range(c_out):
            acc = np.full((h, w), b_int[c], dtype=np.int32)
            for ky in range(kh):
                for kx in range(kw):
                    acc = acc + w_int[c, 0, ky, kx] * x_pad[c, ky : ky + h, kx : kx + w]
            ds = int(delta_s[c])
            if peak_acc_tracker is not None:
                half = (1 << (ds - 1)) if ds > 0 else 0
                pk = int(np.max(np.abs(acc.astype(np.int64) + half)))
                if pk > peak_acc_tracker[0]:
                    peak_acc_tracker[0] = pk
            out[c] = r_shift_int32_np(acc, ds, b_out)
    else:
        assert groups == 1
        # im2col-style accumulation in int32
        for c in range(c_out):
            acc = np.full((h, w), b_int[c], dtype=np.int32)
            for ic in range(c_in):
                for ky in range(kh):
                    for kx in range(kw):
                        wv = w_int[c, ic, ky, kx]
                        if wv != 0:
                            acc = acc + wv * x_pad[ic, ky : ky + h, kx : kx + w]
            ds = int(delta_s[c])
            if peak_acc_tracker is not None:
                half = (1 << (ds - 1)) if ds > 0 else 0
                pk = int(np.max(np.abs(acc.astype(np.int64) + half)))
                if pk > peak_acc_tracker[0]:
                    peak_acc_tracker[0] = pk
            out[c] = r_shift_int32_np(acc, ds, b_out)
    return out


class QuantizedAV2SARepNet(nn.Module):
    """
    Wraps a folded AV2SARepNet with frozen P99.9 static activation scales for Stage-3 QAT
    and bit-exact pure-integer inference.

    Supports Table VII regimes:
      - regime="hybrid"    : Proposed W8A8/A16 (Table III)
      - regime="w8a8"      : Uniform W8A8 QAT baseline
      - regime="full_int16": SADL-aligned Full INT16 baseline
    """

    def __init__(
        self,
        model: AV2SARepNet,
        frozen_scales: Dict[str, int],
        regime: str = "hybrid",
        bit_depth: int = 10,
    ):
        super().__init__()
        assert model.deploy, "Fold model via switch_to_deploy() before Stage-3 QAT!"
        self.model = model
        self.scales = dict(frozen_scales)
        self.regime = regime
        self.bit_depth = bit_depth

        if regime == "hybrid":
            self.b_w = 8
            self.b_hw = 16
            self.b_gate = 16
            self.b_int = 8
        elif regime == "w8a8":
            self.b_w = 8
            self.b_hw = 8
            self.b_gate = 8
            self.b_int = 8
        elif regime == "full_int16":
            self.b_w = 16
            self.b_hw = 16
            self.b_gate = 16
            self.b_int = 16
        else:
            raise ValueError(f"Unknown quantization regime: {regime}")

    def _qconv(
        self,
        conv: nn.Conv2d,
        x: torch.Tensor,
        s_in: int,
        s_out: int,
        b_out: int,
    ) -> torch.Tensor:
        s_w = compute_per_channel_sw(conv.weight)
        w_proj = project_l1_ball_channelwise(conv.weight, s_w) if self.b_w == 8 else conv.weight
        w_q = quantize_weight_int8_ste(w_proj, s_w, b_w=self.b_w)
        b_q = quantize_bias_int32_ste(conv.bias, s_w, s_in) if conv.bias is not None else None

        if conv.padding_mode == "reflect" and conv.padding != (0, 0):
            p = conv.padding[0]
            x_pad = F.pad(x, (p, p, p, p), mode="reflect")
            y = F.conv2d(x_pad, w_q, b_q, stride=conv.stride, padding=0, groups=conv.groups)
        else:
            y = F.conv2d(x, w_q, b_q, stride=conv.stride, padding=conv.padding, groups=conv.groups)
        return fake_quant_activation_ste(y, s_out, b_out)

    @torch.no_grad()
    def apply_post_step_l1_projection(self) -> None:
        """Apply Eq. (25) L1 projection after every Stage-3 optimizer step on K_fan > 256 layers."""
        if self.b_w != 8:
            return
        for mod in self.model.modules():
            if isinstance(mod, nn.Conv2d):
                k_fan = mod.weight.shape[1] * mod.weight.shape[2] * mod.weight.shape[3]
                if k_fan > 256:
                    s_w = compute_per_channel_sw(mod.weight.data)
                    mod.weight.data.copy_(project_l1_ball_channelwise(mod.weight.data, s_w))

    def forward(
        self,
        y: torch.Tensor,
        cb: torch.Tensor,
        cr: torch.Tensor,
        s_cont: Optional[torch.Tensor] = None,
        s_cat: Optional[torch.Tensor] = None,
        return_gate_inputs: bool = False,
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], List[Tuple[torch.Tensor, torch.Tensor]]]:
        """Stage-3 QAT forward pass using frozen P99.9 static scales and STE."""
        x_t = space_to_depth_420(y, cb, cr)
        x_q = fake_quant_activation_ste(x_t, self.scales["stem_in"], self.b_hw)

        e_s = None
        if self.model.use_syntax and self.model.syntax_encoder is not None:
            s_emb = self.model.syntax_encoder.embed_categorical(s_cat)
            s_t = torch.cat([s_cont, s_emb], dim=1)
            s_q = fake_quant_activation_ste(s_t, self.scales["syn_in"], self.b_int)
            h1 = F.relu(
                self._qconv(
                    self.model.syntax_encoder.conv1,
                    s_q,
                    self.scales["syn_in"],
                    self.scales["syn_conv1_out"],
                    self.b_int,
                )
            )
            e_s = F.relu(
                self._qconv(
                    self.model.syntax_encoder.conv2,
                    h1,
                    self.scales["syn_conv1_out"],
                    self.scales["syn_conv2_out"],
                    self.b_int,
                )
            )

        s_hw = self.scales["highway"]
        f = self._qconv(self.model.stem, x_q, self.scales["stem_in"], s_hw, self.b_hw)

        gates: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for idx, blk in enumerate(self.model.blocks):
            s_dw_out = self.scales[f"blk{idx}_dw_out"]
            s_u = self.scales[f"blk{idx}_pw1_out"]
            s_g = self.scales[f"blk{idx}_gate_out"]

            h_dw = self._qconv(blk.dw_deploy, f, s_hw, s_dw_out, self.b_int)
            # Pre-clamp PW1 output returned for Stage-3 L_range outlier regularizer (Eq. 43)
            s_w_pw1 = compute_per_channel_sw(blk.pw1.weight)
            w_pw1_q = quantize_weight_int8_ste(blk.pw1.weight, s_w_pw1, b_w=self.b_w)
            b_pw1_q = quantize_bias_int32_ste(blk.pw1.bias, s_w_pw1, s_dw_out)
            u_raw = F.conv2d(h_dw, w_pw1_q, b_pw1_q)
            if return_gate_inputs:
                gates.append(torch.chunk(u_raw, 2, dim=1))

            u_q = fake_quant_activation_ste(u_raw, s_u, self.b_int)
            u1, u2 = torch.chunk(u_q, 2, dim=1)
            g = fake_quant_activation_ste(u1 * u2, s_g, self.b_gate)

            s_pw2_in = s_g
            if blk.use_sft and blk.sft_proj is not None and e_s is not None:
                s_gam = self.scales[f"blk{idx}_sft_gamma"]
                s_sft_out = self.scales[f"blk{idx}_sft_out"]
                s_w_sft = compute_per_channel_sw(blk.sft_proj.weight)
                w_sft_q = quantize_weight_int8_ste(blk.sft_proj.weight, s_w_sft, b_w=self.b_w)
                b_sft_q = quantize_bias_int32_ste(blk.sft_proj.bias, s_w_sft, self.scales["syn_conv2_out"])
                gb_low = F.conv2d(e_s, w_sft_q, b_sft_q)
                gb = F.interpolate(gb_low, scale_factor=2, mode="nearest")
                gam_raw, bet_raw = torch.chunk(gb, 2, dim=1)
                gam_q = fake_quant_activation_ste(gam_raw, s_gam, self.b_int)
                # Beta quantized in INT32 product domain (s_gam + s_g, +/- 2^28)
                bet_scale = 2.0 ** (s_gam + s_g)
                bet_q = (
                    torch.clamp(
                        torch.floor(bet_raw * bet_scale + 0.5) - bet_raw * bet_scale + bet_raw * bet_scale,
                        float(-(1 << 28)),
                        float((1 << 28) - 1),
                    )
                    * (2.0 ** (-(s_gam + s_g)))
                )
                g = fake_quant_activation_ste((1.0 + gam_q) * g + bet_q, s_sft_out, self.b_gate)
                s_pw2_in = s_sft_out

            delta = self._qconv(blk.pw2, g, s_pw2_in, s_hw, self.b_hw)
            f = fake_quant_activation_ste(f + delta, s_hw, self.b_hw)

        dx_t = self._qconv(self.model.tail, f, s_hw, self.scales["tail_out"], self.b_hw)
        return depth_to_space_420(dx_t), gates

    @torch.no_grad()
    def extract_integer_parameters(self) -> Dict[str, np.ndarray]:
        """Quantize all weights, biases, embeddings, and shifts to exact integer arrays."""
        params: Dict[str, np.ndarray] = {}

        def _pack_conv(prefix: str, conv: nn.Conv2d, s_in: int, s_out: int) -> None:
            w = conv.weight.data.cpu()
            b = conv.bias.data.cpu()
            s_w = compute_per_channel_sw(w)
            w_proj = project_l1_ball_channelwise(w, s_w)
            shape = [w.shape[0]] + [1] * (w.ndim - 1)
            scale_w = torch.pow(2.0, s_w.to(w.dtype)).view(shape)
            w_int = torch.clamp(torch.floor(w_proj * scale_w + 0.5), -128.0, 127.0).to(torch.int8).numpy()
            exp_b = s_w.to(b.dtype) + float(s_in)
            b_int = torch.clamp(
                torch.floor(b * torch.pow(2.0, exp_b) + 0.5), float(-(1 << 28)), float((1 << 28) - 1)
            ).to(torch.int32).numpy()
            delta_s = (s_w.numpy().astype(np.int32) + np.int32(s_in) - np.int32(s_out)).astype(np.int32)
            params[f"{prefix}.w"] = w_int
            params[f"{prefix}.b"] = b_int
            params[f"{prefix}.ds"] = delta_s
            params[f"{prefix}.sw"] = s_w.numpy().astype(np.int32)

        _pack_conv("stem", self.model.stem, self.scales["stem_in"], self.scales["highway"])

        if self.model.use_syntax and self.model.syntax_encoder is not None:
            s_syn_in = self.scales["syn_in"]
            for j, emb in enumerate(self.model.syntax_encoder.embeddings):
                e_w = emb.weight.data.cpu()
                e_int = torch.clamp(
                    torch.floor(e_w * (2.0 ** s_syn_in) + 0.5), -128.0, 127.0
                ).to(torch.int8).numpy()
                params[f"emb.{j}"] = e_int
            _pack_conv("syn.conv1", self.model.syntax_encoder.conv1, s_syn_in, self.scales["syn_conv1_out"])
            _pack_conv(
                "syn.conv2",
                self.model.syntax_encoder.conv2,
                self.scales["syn_conv1_out"],
                self.scales["syn_conv2_out"],
            )

        s_hw = self.scales["highway"]
        for idx, blk in enumerate(self.model.blocks):
            s_dw_out = self.scales[f"blk{idx}_dw_out"]
            s_u = self.scales[f"blk{idx}_pw1_out"]
            s_g = self.scales[f"blk{idx}_gate_out"]
            _pack_conv(f"blk.{idx}.dw", blk.dw_deploy, s_hw, s_dw_out)
            _pack_conv(f"blk.{idx}.pw1", blk.pw1, s_dw_out, s_u)

            s_pw2_in = s_g
            if blk.use_sft and blk.sft_proj is not None:
                s_gam = self.scales[f"blk{idx}_sft_gamma"]
                s_sft_out = self.scales[f"blk{idx}_sft_out"]
                # Split SFT projection into gamma (INT8 at s_gam) and beta (INT32 at s_gam + s_g)
                c_mid = blk.channels
                w_all = blk.sft_proj.weight.data.cpu()
                b_all = blk.sft_proj.bias.data.cpu()
                s_w_all = compute_per_channel_sw(w_all)
                shape = [w_all.shape[0]] + [1] * (w_all.ndim - 1)
                w_int = torch.clamp(
                    torch.floor(w_all * torch.pow(2.0, s_w_all.to(w_all.dtype)).view(shape) + 0.5),
                    -128.0,
                    127.0,
                ).to(torch.int8).numpy()
                s_in_sft = self.scales["syn_conv2_out"]
                b_int = torch.clamp(
                    torch.floor(b_all * torch.pow(2.0, s_w_all.to(b_all.dtype) + float(s_in_sft)) + 0.5),
                    float(-(1 << 28)),
                    float((1 << 28) - 1),
                ).to(torch.int32).numpy()

                params[f"blk.{idx}.sft_gam.w"] = w_int[:c_mid]
                params[f"blk.{idx}.sft_gam.b"] = b_int[:c_mid]
                params[f"blk.{idx}.sft_gam.ds"] = (
                    s_w_all[:c_mid].numpy().astype(np.int32) + np.int32(s_in_sft) - np.int32(s_gam)
                )

                params[f"blk.{idx}.sft_bet.w"] = w_int[c_mid:]
                params[f"blk.{idx}.sft_bet.b"] = b_int[c_mid:]
                params[f"blk.{idx}.sft_bet.ds"] = (
                    s_w_all[c_mid:].numpy().astype(np.int32) + np.int32(s_in_sft) - np.int32(s_gam + s_g)
                )
                s_pw2_in = s_sft_out

            _pack_conv(f"blk.{idx}.pw2", blk.pw2, s_pw2_in, s_hw)

        _pack_conv("tail", self.model.tail, s_hw, self.scales["tail_out"])
        return params

    @torch.no_grad()
    def forward_pure_int32_np(
        self,
        y_int: np.ndarray,
        cb_int: np.ndarray,
        cr_int: np.ndarray,
        s_cont: np.ndarray,
        s_cat: np.ndarray,
        eta_t: int = 1,
        k_vec: Tuple[int, int, int] = (8, 8, 8),
    ) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], Dict[str, float]]:
        """
        100% pure two's-complement int32 inference matching C++17 engine bit-for-bit.
        Inputs:
          y_int:  (H, W) uint16/int32 in [0, 2^B - 1]
          cb_int: (H/2, W/2) uint16/int32
          cr_int: (H/2, W/2) uint16/int32
          s_cont: (8, H/4, W/4) float32 in [0, 1)
          s_cat:  (6, H/4, W/4) int32
        Returns:
          (y_out, cb_out, cr_out) uint16 in [0, 2^B - 1], plus peak accumulator telemetry.
        """
        params = self.extract_integer_parameters()
        peak_acc = [0]

        h, w = y_int.shape
        # Lossless U_2 on integer luma
        y00 = y_int[0::2, 0::2].astype(np.int32)
        y01 = y_int[0::2, 1::2].astype(np.int32)
        y10 = y_int[1::2, 0::2].astype(np.int32)
        y11 = y_int[1::2, 1::2].astype(np.int32)
        x_int = np.stack([y00, y01, y10, y11, cb_int.astype(np.int32), cr_int.astype(np.int32)], axis=0)

        # Quarter-res syntax path
        e_s_int = None
        if self.model.use_syntax and self.model.syntax_encoder is not None:
            s_syn_in = self.scales["syn_in"]
            s_cont_int = np.clip(np.floor(s_cont * (2.0 ** s_syn_in) + 0.5), -128, 127).astype(np.int32)
            emb_parts = []
            for j in range(6):
                tbl = params[f"emb.{j}"].astype(np.int32)  # (V_j, d_j)
                e_part = np.transpose(tbl[s_cat[j]], (2, 0, 1))  # (d_j, H/4, W/4)
                emb_parts.append(e_part)
            s_t_int = np.concatenate([s_cont_int] + emb_parts, axis=0)
            h1 = _conv2d_int32_np(
                s_t_int, params["syn.conv1.w"].astype(np.int32), params["syn.conv1.b"],
                params["syn.conv1.ds"], b_out=8, padding=1, peak_acc_tracker=peak_acc
            )
            h1 = np.maximum(h1, 0)
            e_s_int = _conv2d_int32_np(
                h1, params["syn.conv2.w"].astype(np.int32), params["syn.conv2.b"],
                params["syn.conv2.ds"], b_out=8, padding=1, peak_acc_tracker=peak_acc
            )
            e_s_int = np.maximum(e_s_int, 0)

        # Stem
        f_int = _conv2d_int32_np(
            x_int, params["stem.w"].astype(np.int32), params["stem.b"],
            params["stem.ds"], b_out=16, padding=1, peak_acc_tracker=peak_acc
        )

        # N RepBlocks
        for idx, blk in enumerate(self.model.blocks):
            c = blk.channels
            h_dw = _conv2d_int32_np(
                f_int, params[f"blk.{idx}.dw.w"].astype(np.int32), params[f"blk.{idx}.dw.b"],
                params[f"blk.{idx}.dw.ds"], b_out=8, groups=c, padding=1, peak_acc_tracker=peak_acc
            )
            u_int = _conv2d_int32_np(
                h_dw, params[f"blk.{idx}.pw1.w"].astype(np.int32), params[f"blk.{idx}.pw1.b"],
                params[f"blk.{idx}.pw1.ds"], b_out=8, padding=0, peak_acc_tracker=peak_acc
            )
            # Eq. (30): SimpleGate INT8 x INT8 -> INT16
            s_u = self.scales[f"blk{idx}_pw1_out"]
            s_g = self.scales[f"blk{idx}_gate_out"]
            g_prod = u_int[:c] * u_int[c:]
            g_int = r_shift_int32_np(g_prod, 2 * s_u - s_g, b_out=16)

            if blk.use_sft and e_s_int is not None:
                s_gam = self.scales[f"blk{idx}_sft_gamma"]
                s_sft_out = self.scales[f"blk{idx}_sft_out"]
                gam_low = _conv2d_int32_np(
                    e_s_int, params[f"blk.{idx}.sft_gam.w"].astype(np.int32), params[f"blk.{idx}.sft_gam.b"],
                    params[f"blk.{idx}.sft_gam.ds"], b_out=8, padding=0, peak_acc_tracker=peak_acc
                )
                bet_low = _conv2d_int32_np(
                    e_s_int, params[f"blk.{idx}.sft_bet.w"].astype(np.int32), params[f"blk.{idx}.sft_bet.b"],
                    params[f"blk.{idx}.sft_bet.ds"], b_out=29, padding=0, peak_acc_tracker=peak_acc
                )
                gam_up = np.repeat(np.repeat(gam_low, 2, axis=1), 2, axis=2)
                bet_up = np.repeat(np.repeat(bet_low, 2, axis=1), 2, axis=2)
                # Eqs. (31)-(32): INT32 product-domain SFT
                acc_sft = ((1 << s_gam) + gam_up) * g_int + bet_up
                ds_sft = s_gam + s_g - s_sft_out
                half = (1 << (ds_sft - 1)) if ds_sft > 0 else 0
                pk = int(np.max(np.abs(acc_sft.astype(np.int64) + half)))
                if pk > peak_acc[0]:
                    peak_acc[0] = pk
                g_int = r_shift_int32_np(acc_sft, ds_sft, b_out=16)

            delta_f = _conv2d_int32_np(
                g_int, params[f"blk.{idx}.pw2.w"].astype(np.int32), params[f"blk.{idx}.pw2.b"],
                params[f"blk.{idx}.pw2.ds"], b_out=16, padding=0, peak_acc_tracker=peak_acc
            )
            f_int = np.clip(f_int + delta_f, -32768, 32767).astype(np.int32)

        # Tail
        dx_int = _conv2d_int32_np(
            f_int, params["tail.w"].astype(np.int32), params["tail.b"],
            params["tail.ds"], b_out=16, padding=1, peak_acc_tracker=peak_acc
        )

        # U_2^-1 on luma residual
        dy_int = np.zeros((h, w), dtype=np.int32)
        dy_int[0::2, 0::2] = dx_int[0]
        dy_int[0::2, 1::2] = dx_int[1]
        dy_int[1::2, 0::2] = dx_int[2]
        dy_int[1::2, 1::2] = dx_int[3]
        dcb_int = dx_int[4]
        dcr_int = dx_int[5]

        # Eq. (33): Exact 2^B dyadic residual scaling & output reconstruction
        s_tail = self.scales["tail_out"]
        ds_out = s_tail - self.bit_depth + 3
        max_px = (1 << self.bit_depth) - 1
        b_res = self.bit_depth + 1

        if eta_t == 0:
            y_out = y_int.astype(np.uint16)
            cb_out = cb_int.astype(np.uint16)
            cr_out = cr_int.astype(np.uint16)
        else:
            y_out = np.clip(
                y_int.astype(np.int32) + r_shift_int32_np(k_vec[0] * dy_int, ds_out, b_res), 0, max_px
            ).astype(np.uint16)
            cb_out = np.clip(
                cb_int.astype(np.int32) + r_shift_int32_np(k_vec[1] * dcb_int, ds_out, b_res), 0, max_px
            ).astype(np.uint16)
            cr_out = np.clip(
                cr_int.astype(np.int32) + r_shift_int32_np(k_vec[2] * dcr_int, ds_out, b_res), 0, max_px
            ).astype(np.uint16)

        telemetry = {
            "peak_acc_abs": float(peak_acc[0]),
            "peak_acc_log2": math.log2(max(1, peak_acc[0])),
        }
        return (y_out, cb_out, cr_out), telemetry
