"""
AV2-SA-RepNet (tau = 0): Complete Spatial Syntax-Aware Re-Parameterized Neural Post-Filter.

Assembles:
  - Native 4:2:0 Space-to-Depth U_2 -> 6-ch X_t (Eqs. 6-7)
  - 16-ch 4x4 MI Spatial Syntax Manifold & Quarter-Res Encoder -> E_s (Eqs. 8-13)
  - Stem 3x3 (6 -> C, Eq. 14)
  - N x AV2-RepBlock with even-block SFT modulation (Eqs. 15-22)
  - Zero-initialized Tail 3x3 (C -> 6, Eq. 19/20) -> U_2^-1 -> residual Delta I_t
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn

from .dyadic_io import space_to_depth_420, depth_to_space_420
from .syntax_manifold import AV2SyntaxManifold
from .repblock import AV2RepBlock


# Official Four Complexity Tiers (Table IV)
TIER_SPECS: Dict[str, Dict[str, int]] = {
    "Tier-Micro-S": {"C": 24, "N": 4, "C_s": 16},
    "Tier-UL-S": {"C": 32, "N": 4, "C_s": 16},
    "Tier-BAL-S": {"C": 48, "N": 7, "C_s": 16},
    "Tier-HQ-S": {"C": 64, "N": 6, "C_s": 16},
}


class AV2SARepNet(nn.Module):
    """Spatial AV2-SA-RepNet (tau = 0)."""

    def __init__(
        self,
        channels: int = 48,
        num_blocks: int = 7,
        c_s: int = 16,
        deploy: bool = False,
        use_syntax: bool = True,
        single_branch_ablation: bool = False,
        use_gelu_ablation: bool = False,
        mask_ru_type: bool = False,
    ):
        super().__init__()
        self.channels = channels
        self.num_blocks = num_blocks
        self.c_s = c_s
        self.deploy = deploy or single_branch_ablation
        self.use_syntax = use_syntax

        self.syntax_encoder: Optional[AV2SyntaxManifold] = (
            AV2SyntaxManifold(c_s=c_s, mask_ru_type=mask_ru_type) if use_syntax else None
        )

        # Eq. (14): Stem 3x3 (6 -> C) with reflective picture-boundary padding
        self.stem = nn.Conv2d(6, channels, kernel_size=3, padding=1, padding_mode="reflect", bias=True)

        # N cascaded AV2-RepBlocks; SFT injected at every even block l in {2, 4, ..., 2*floor(N/2)}
        self.blocks = nn.ModuleList(
            [
                AV2RepBlock(
                    channels=channels,
                    use_sft=(use_syntax and ((idx + 1) % 2 == 0)),
                    c_s=c_s,
                    deploy=self.deploy,
                    single_branch_ablation=single_branch_ablation,
                    use_gelu_ablation=use_gelu_ablation,
                )
                for idx in range(num_blocks)
            ]
        )

        # Zero-initialized Tail 3x3 (C -> 6) so training starts from exact identity Delta I_t = 0
        self.tail = nn.Conv2d(channels, 6, kernel_size=3, padding=1, padding_mode="reflect", bias=True)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def switch_to_deploy(self) -> None:
        """Algebraically fold all N blocks prior to Stage-3 QAT or deployment."""
        for blk in self.blocks:
            blk.switch_to_deploy()
        self.deploy = True

    def forward_joint(
        self,
        x_t: torch.Tensor,
        s_cont: Optional[torch.Tensor] = None,
        s_cat: Optional[torch.Tensor] = None,
        return_gate_inputs: bool = False,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Run backbone in native 4:2:0 half-resolution joint domain.
        Args:
            x_t:    (B, 6, H/2, W/2)
            s_cont: (B, 8, H/4, W/4)
            s_cat:  (B, 6, H/4, W/4) LongTensor
        Returns:
            dx_t:   (B, 6, H/2, W/2) predicted residual in joint domain
            gates:  list of (U1, U2) tuples if return_gate_inputs=True
        """
        e_s = None
        if self.use_syntax and self.syntax_encoder is not None:
            assert s_cont is not None and s_cat is not None, "Syntax tensors required when use_syntax=True"
            e_s = self.syntax_encoder(s_cont, s_cat)

        f = self.stem(x_t)
        gates: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for blk in self.blocks:
            f, g_in = blk(f, e_s=e_s, return_gate_inputs=return_gate_inputs)
            if g_in is not None:
                gates.append(g_in)

        dx_t = self.tail(f)
        return dx_t, gates

    def forward(
        self,
        y: torch.Tensor,
        cb: torch.Tensor,
        cr: torch.Tensor,
        s_cont: Optional[torch.Tensor] = None,
        s_cat: Optional[torch.Tensor] = None,
        return_gate_inputs: bool = False,
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], List[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Full 4:2:0 forward pass returning unclipped residual planes (dY, dCb, dCr).
        """
        x_t = space_to_depth_420(y, cb, cr)
        dx_t, gates = self.forward_joint(
            x_t, s_cont=s_cont, s_cat=s_cat, return_gate_inputs=return_gate_inputs
        )
        dy, dcb, dcr = depth_to_space_420(dx_t)
        return (dy, dcb, dcr), gates


def build_tier_model(tier_name: str, deploy: bool = False, **kwargs) -> AV2SARepNet:
    """Factory for the four official complexity tiers in Table IV."""
    if tier_name not in TIER_SPECS:
        raise ValueError(f"Unknown tier '{tier_name}'. Expected one of {list(TIER_SPECS.keys())}")
    spec = TIER_SPECS[tier_name]
    return AV2SARepNet(
        channels=spec["C"],
        num_blocks=spec["N"],
        c_s=spec["C_s"],
        deploy=deploy,
        **kwargs,
    )
