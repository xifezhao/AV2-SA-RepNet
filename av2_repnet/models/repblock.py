"""
Normalization-Free 5-Branch Re-Parameterized AV2-RepBlock, Transcendental-Free
SimpleGate, and Interleaved Even-Block SFT Modulation.

Implements Eqs. (15)-(22) of the AV2-SA-RepNet manuscript.
"""

from __future__ import annotations

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class AV2RepBlock(nn.Module):
    """
    AV2-RepBlock (Section III-C):
      - Training mode (deploy=False): 5 parallel normalization-free depthwise branches:
          DW 3x3, DW 1x1, DW 1x3 (Horz), DW 3x1 (Vert), Identity scale alpha * F.
      - Deployed mode (deploy=True): Single algebraically folded DW 3x3 kernel
          (K_hat, b_hat) via Eqs. (16)-(17).
      - PW1 (1x1, C -> 2C) -> SimpleGate (U1 * U2) -> Even-block SFT -> PW2 (1x1, C -> C) + F_{l-1}.
    """

    def __init__(
        self,
        channels: int,
        use_sft: bool = False,
        c_s: int = 16,
        deploy: bool = False,
        single_branch_ablation: bool = False,
        use_gelu_ablation: bool = False,
    ):
        super().__init__()
        self.channels = channels
        self.use_sft = use_sft
        self.c_s = c_s
        self.deploy = deploy or single_branch_ablation
        self.single_branch_ablation = single_branch_ablation
        self.use_gelu_ablation = use_gelu_ablation

        if self.deploy:
            self.dw_deploy = nn.Conv2d(
                channels, channels, kernel_size=3, padding=1, padding_mode="reflect",
                groups=channels, bias=True
            )
        else:
            # Eq. (15): 5 normalization-free parallel depthwise branches
            self.dw_3x3 = nn.Conv2d(
                channels, channels, kernel_size=(3, 3), padding=(1, 1), padding_mode="reflect",
                groups=channels, bias=True
            )
            self.dw_1x1 = nn.Conv2d(
                channels, channels, kernel_size=(1, 1), padding=0,
                groups=channels, bias=True
            )
            self.dw_1x3 = nn.Conv2d(
                channels, channels, kernel_size=(1, 3), padding=(0, 1), padding_mode="reflect",
                groups=channels, bias=True
            )
            self.dw_3x1 = nn.Conv2d(
                channels, channels, kernel_size=(3, 1), padding=(1, 0), padding_mode="reflect",
                groups=channels, bias=True
            )
            self.alpha = nn.Parameter(torch.ones(1, channels, 1, 1))

        # Pointwise expansion & contraction
        if use_gelu_ablation:
            # Table VI Group (c) ablation: iso-MAC GELU (C -> 1.5C -> C => 3C^2 MACs)
            mid_c = (3 * channels) // 2
            self.pw1 = nn.Conv2d(channels, mid_c, kernel_size=1, bias=True)
            self.pw2 = nn.Conv2d(mid_c, channels, kernel_size=1, bias=True)
            sft_channels = mid_c
        else:
            # Eq. (18)-(19): PW1 (C -> 2C) + SimpleGate -> C -> PW2 (C -> C)
            self.pw1 = nn.Conv2d(channels, 2 * channels, kernel_size=1, bias=True)
            self.pw2 = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
            sft_channels = channels

        if use_sft:
            # Eq. (20): Quarter-res 1x1 projection E_s -> [gamma || beta]
            self.sft_proj = nn.Conv2d(c_s, 2 * sft_channels, kernel_size=1, bias=True)
            nn.init.zeros_(self.sft_proj.weight)
            nn.init.zeros_(self.sft_proj.bias)
        else:
            self.sft_proj = None

    def get_folded_dw_params(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Eqs. (16)-(17): Exact algebraic linear folding of the 5 training branches
        into a single 3x3 depthwise kernel (K_hat, b_hat).
        """
        if self.deploy:
            return self.dw_deploy.weight.data.clone(), self.dw_deploy.bias.data.clone()

        k_hat = self.dw_3x3.weight.data.clone()
        # Pad 1x1 to center (1, 1)
        k_hat[:, :, 1:2, 1:2] += self.dw_1x1.weight.data
        # Pad 1x3 to middle row (1, 0:3)
        k_hat[:, :, 1:2, :] += self.dw_1x3.weight.data
        # Pad 3x1 to middle col (0:3, 1)
        k_hat[:, :, :, 1:2] += self.dw_3x1.weight.data
        # Dirac impulse E_delta scaled by alpha
        k_hat[:, :, 1, 1] += self.alpha.data.view(self.channels, 1)

        b_hat = (
            self.dw_3x3.bias.data
            + self.dw_1x1.bias.data
            + self.dw_1x3.bias.data
            + self.dw_3x1.bias.data
        )
        return k_hat, b_hat

    def switch_to_deploy(self) -> None:
        """Fold 5-branch DWConv in-place into single deployed 3x3 DWConv (prior to Stage-3 QAT)."""
        if self.deploy:
            return
        k_hat, b_hat = self.get_folded_dw_params()
        device = k_hat.device
        dtype = k_hat.dtype
        self.dw_deploy = nn.Conv2d(
            self.channels, self.channels, kernel_size=3, padding=1, padding_mode="reflect",
            groups=self.channels, bias=True
        ).to(device=device, dtype=dtype)
        self.dw_deploy.weight.data.copy_(k_hat)
        self.dw_deploy.bias.data.copy_(b_hat)

        for attr in ("dw_3x3", "dw_1x1", "dw_1x3", "dw_3x1", "alpha"):
            if hasattr(self, attr):
                delattr(self, attr)
        self.deploy = True

    def forward_dw(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.dw_deploy(x)
        return (
            self.dw_3x3(x)
            + self.dw_1x1(x)
            + self.dw_1x3(x)
            + self.dw_3x1(x)
            + self.alpha * x
        )

    def forward(
        self,
        x: torch.Tensor,
        e_s: Optional[torch.Tensor] = None,
        return_gate_inputs: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Args:
            x: (B, C, H/2, W/2)
            e_s: (B, C_s, H/4, W/4) quarter-res syntax latent (used if use_sft=True)
            return_gate_inputs: if True, returns (U1, U2) for Stage-3 L_range outlier regularization.
        """
        h = self.forward_dw(x)
        u = self.pw1(h)

        gate_inputs = None
        if self.use_gelu_ablation:
            g = F.gelu(u)
        else:
            u1, u2 = torch.chunk(u, 2, dim=1)
            if return_gate_inputs:
                gate_inputs = (u1, u2)
            g = u1 * u2  # Eq. (19): Transcendental-free SimpleGate

        if self.use_sft and self.sft_proj is not None and e_s is not None:
            # Eq. (20)-(21): 1x1 projection at H/4xW/4 + exact 2x nearest-neighbor upsample
            gb_low = self.sft_proj(e_s)
            gb = F.interpolate(gb_low, scale_factor=2, mode="nearest")
            gamma, beta = torch.chunk(gb, 2, dim=1)
            g = (1.0 + gamma) * g + beta

        delta = self.pw2(g)
        out = x + delta  # Eq. (22): Residual highway
        return out, gate_inputs
