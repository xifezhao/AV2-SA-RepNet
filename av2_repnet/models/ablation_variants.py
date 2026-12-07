"""
Controlled Architectural & Syntax Ablation Variants (Table VI, Section V-C).

All variants inherit Tier-BAL-S (C=48, N=7, C_s=16) as the baseline:
  Group (a) 4:2:0 Domain:
    - A1_fullres_444:      Full-res 4:4:4 backbone (bilinear-upsampled chroma, 55,056 MACs/px)
    - A2_separate_yc:      Separate luma (U_2) & chroma branches (no cross-component fusion)
  Group (b) AV2 Syntax Manifold:
    - B1_no_syntax:        w/o syntax branch (14,232 MACs/px)
    - B2_scalar_qp_stem:   Scalar frame-QP map concatenated at Stem input (7-ch Stem, 14,340 MACs/px)
    - B3_logq_only_sft:    1-ch LUT_logQ SFT only (14,709 MACs/px)
    - B4_raw_sdp_enum:     Replace physical-footprint I_SDP with raw enum (bsize^Y != bsize^C)
    - B5_mask_upstream:    Mask out dbf, cdef, CCSO, RU_Type
  Group (c) Backbone Operators:
    - C1_single_branch:    Single-branch 3x3 DWConv training (w/o 5-branch RepConv)
    - C2_gelu_isomac:      Replace SimpleGate with iso-MAC GELU (C -> 1.5C -> C, 14,760 MACs/px)
    - C3_no_dyadic_scale:  Identical network, evaluated with omega_t = 1, eta_t = 1
  Group (d) FGS Hook:
    - D1_post_fgs:         Identical network, evaluated after AV2 FGS (§7.21.7)
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .av2_sa_repnet import AV2SARepNet
from .repblock import AV2RepBlock
from .dyadic_io import space_to_depth_420, depth_to_space_420


class FullRes444AblationNet(nn.Module):
    """Group (a) A1: Full-resolution HxW 4:4:4 backbone with bilinear chroma upsampling."""

    def __init__(self, channels: int = 48, num_blocks: int = 7, c_s: int = 16, deploy: bool = False):
        super().__init__()
        from .syntax_manifold import AV2SyntaxManifold

        self.syntax_encoder = AV2SyntaxManifold(c_s=c_s)
        self.stem = nn.Conv2d(3, channels, kernel_size=3, padding=1, padding_mode="reflect", bias=True)
        self.blocks = nn.ModuleList(
            [
                AV2RepBlock(channels=channels, use_sft=((i + 1) % 2 == 0), c_s=c_s, deploy=deploy)
                for i in range(num_blocks)
            ]
        )
        self.tail = nn.Conv2d(channels, 3, kernel_size=3, padding=1, padding_mode="reflect", bias=True)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def switch_to_deploy(self) -> None:
        for blk in self.blocks:
            blk.switch_to_deploy()

    def forward(self, y, cb, cr, s_cont=None, s_cat=None, return_gate_inputs=False):
        cb_up = F.interpolate(cb, scale_factor=2, mode="bilinear", align_corners=False)
        cr_up = F.interpolate(cr, scale_factor=2, mode="bilinear", align_corners=False)
        x = torch.cat([y, cb_up, cr_up], dim=1)
        e_s = self.syntax_encoder(s_cont, s_cat)
        # Upsample E_s by 2x to H/2xW/2 so block's internal 2x NN reaches full HxW
        e_s_half = F.interpolate(e_s, scale_factor=2, mode="nearest")
        f = self.stem(x)
        gates = []
        for blk in self.blocks:
            f, g = blk(f, e_s=e_s_half, return_gate_inputs=return_gate_inputs)
            if g is not None:
                gates.append(g)
        dx = self.tail(f)
        dy = dx[:, 0:1]
        dcb = F.avg_pool2d(dx[:, 1:2], kernel_size=2, stride=2)
        dcr = F.avg_pool2d(dx[:, 2:3], kernel_size=2, stride=2)
        return (dy, dcb, dcr), gates


class ScalarQPStemAblationNet(nn.Module):
    """Group (b) B2: 7-channel Stem concatenating a scalar frame-QP map (no SFT branch)."""

    def __init__(self, channels: int = 48, num_blocks: int = 7, deploy: bool = False):
        super().__init__()
        self.stem = nn.Conv2d(7, channels, kernel_size=3, padding=1, padding_mode="reflect", bias=True)
        self.blocks = nn.ModuleList(
            [AV2RepBlock(channels=channels, use_sft=False, deploy=deploy) for _ in range(num_blocks)]
        )
        self.tail = nn.Conv2d(channels, 6, kernel_size=3, padding=1, padding_mode="reflect", bias=True)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def switch_to_deploy(self) -> None:
        for blk in self.blocks:
            blk.switch_to_deploy()

    def forward(self, y, cb, cr, s_cont=None, s_cat=None, return_gate_inputs=False):
        x_t = space_to_depth_420(y, cb, cr)
        # Channel 0 of s_cont is local LUT_logQ; take spatial mean for scalar frame-QP map
        qp_scalar = s_cont[:, 0:1].mean(dim=(2, 3), keepdim=True).expand(-1, 1, x_t.shape[2], x_t.shape[3])
        f = self.stem(torch.cat([x_t, qp_scalar], dim=1))
        gates = []
        for blk in self.blocks:
            f, g = blk(f, e_s=None, return_gate_inputs=return_gate_inputs)
            if g is not None:
                gates.append(g)
        dx_t = self.tail(f)
        return depth_to_space_420(dx_t), gates


class LogQOnlySFTAblationNet(nn.Module):
    """Group (b) B3: 1-channel LUT_logQ syntax encoder feeding even-block SFT."""

    def __init__(self, channels: int = 48, num_blocks: int = 7, c_s: int = 16, deploy: bool = False):
        super().__init__()
        self.syn_conv1 = nn.Conv2d(1, c_s, kernel_size=3, padding=1, padding_mode="reflect", bias=True)
        self.syn_conv2 = nn.Conv2d(c_s, c_s, kernel_size=3, padding=1, padding_mode="reflect", bias=True)
        self.stem = nn.Conv2d(6, channels, kernel_size=3, padding=1, padding_mode="reflect", bias=True)
        self.blocks = nn.ModuleList(
            [
                AV2RepBlock(channels=channels, use_sft=((i + 1) % 2 == 0), c_s=c_s, deploy=deploy)
                for i in range(num_blocks)
            ]
        )
        self.tail = nn.Conv2d(channels, 6, kernel_size=3, padding=1, padding_mode="reflect", bias=True)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def switch_to_deploy(self) -> None:
        for blk in self.blocks:
            blk.switch_to_deploy()

    def forward(self, y, cb, cr, s_cont=None, s_cat=None, return_gate_inputs=False):
        x_t = space_to_depth_420(y, cb, cr)
        e_s = F.relu(self.syn_conv2(F.relu(self.syn_conv1(s_cont[:, 0:1]))))
        f = self.stem(x_t)
        gates = []
        for blk in self.blocks:
            f, g = blk(f, e_s=e_s, return_gate_inputs=return_gate_inputs)
            if g is not None:
                gates.append(g)
        dx_t = self.tail(f)
        return depth_to_space_420(dx_t), gates


class SeparateYCAblationNet(nn.Module):
    """Group (a) A2: Separate luma (U_2, 4-ch) and chroma (2-ch) branches with no cross-component fusion."""

    def __init__(self, channels: int = 48, num_blocks: int = 7, c_s: int = 16, deploy: bool = False):
        super().__init__()
        from .syntax_manifold import AV2SyntaxManifold

        c_y = (channels * 2) // 3
        c_c = channels - c_y
        self.syntax_encoder = AV2SyntaxManifold(c_s=c_s)
        self.stem_y = nn.Conv2d(4, c_y, kernel_size=3, padding=1, padding_mode="reflect", bias=True)
        self.stem_c = nn.Conv2d(2, c_c, kernel_size=3, padding=1, padding_mode="reflect", bias=True)
        self.blocks_y = nn.ModuleList(
            [AV2RepBlock(channels=c_y, use_sft=((i + 1) % 2 == 0), c_s=c_s, deploy=deploy) for i in range(num_blocks)]
        )
        self.blocks_c = nn.ModuleList(
            [AV2RepBlock(channels=c_c, use_sft=((i + 1) % 2 == 0), c_s=c_s, deploy=deploy) for i in range(num_blocks)]
        )
        self.tail_y = nn.Conv2d(c_y, 4, kernel_size=3, padding=1, padding_mode="reflect", bias=True)
        self.tail_c = nn.Conv2d(c_c, 2, kernel_size=3, padding=1, padding_mode="reflect", bias=True)
        nn.init.zeros_(self.tail_y.weight); nn.init.zeros_(self.tail_y.bias)
        nn.init.zeros_(self.tail_c.weight); nn.init.zeros_(self.tail_c.bias)

    def switch_to_deploy(self) -> None:
        for blk in self.blocks_y:
            blk.switch_to_deploy()
        for blk in self.blocks_c:
            blk.switch_to_deploy()

    def forward(self, y, cb, cr, s_cont=None, s_cat=None, return_gate_inputs=False):
        x_t = space_to_depth_420(y, cb, cr)
        e_s = self.syntax_encoder(s_cont, s_cat)
        fy = self.stem_y(x_t[:, :4])
        fc = self.stem_c(x_t[:, 4:])
        gates = []
        for by, bc in zip(self.blocks_y, self.blocks_c):
            fy, gy = by(fy, e_s=e_s, return_gate_inputs=return_gate_inputs)
            fc, gc = bc(fc, e_s=e_s, return_gate_inputs=return_gate_inputs)
            if gy is not None:
                gates.append(gy)
        dx_t = torch.cat([self.tail_y(fy), self.tail_c(fc)], dim=1)
        return depth_to_space_420(dx_t), gates


def build_ablation_model(variant: str, deploy: bool = False) -> nn.Module:
    """Factory for all Table VI ablation variants on Tier-BAL-S (C=48, N=7, C_s=16)."""
    if variant in ("Baseline", "B4_raw_sdp_enum", "C3_no_dyadic_scale", "D1_post_fgs"):
        return AV2SARepNet(channels=48, num_blocks=7, c_s=16, deploy=deploy)
    if variant == "A1_fullres_444":
        return FullRes444AblationNet(channels=48, num_blocks=7, c_s=16, deploy=deploy)
    if variant == "A2_separate_yc":
        return SeparateYCAblationNet(channels=48, num_blocks=7, c_s=16, deploy=deploy)
    if variant == "B1_no_syntax":
        return AV2SARepNet(channels=48, num_blocks=7, c_s=16, deploy=deploy, use_syntax=False)
    if variant == "B2_scalar_qp_stem":
        return ScalarQPStemAblationNet(channels=48, num_blocks=7, deploy=deploy)
    if variant == "B3_logq_only_sft":
        return LogQOnlySFTAblationNet(channels=48, num_blocks=7, c_s=16, deploy=deploy)
    if variant == "B5_mask_upstream":
        return AV2SARepNet(channels=48, num_blocks=7, c_s=16, deploy=deploy, mask_ru_type=True)
    if variant == "C1_single_branch":
        return AV2SARepNet(channels=48, num_blocks=7, c_s=16, deploy=deploy, single_branch_ablation=True)
    if variant == "C2_gelu_isomac":
        return AV2SARepNet(channels=48, num_blocks=7, c_s=16, deploy=deploy, use_gelu_ablation=True)
    raise ValueError(f"Unknown ablation variant: {variant}")
