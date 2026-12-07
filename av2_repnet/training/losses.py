"""
Three-Stage Loss Formulation (Section IV-E, Eqs. 42-44):
  - L_fid:     4:1:1 (2/3, 1/6, 1/6) Charbonnier (eps=1e-3) + lambda_grad=0.05 Sobel edge loss
  - L_MS-SSIM: Analytical 3-scale structural dissimilarity (alpha_perc=0.02, Stage 2+)
  - L_range:   Non-circular P99.9-frozen SimpleGate outlier regularizer (gamma_qat=0.1, Stage 3)
  All fidelity losses evaluate strictly on unclipped residual sum I_tilde_t.
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    diff = pred - target
    return torch.mean(torch.sqrt(diff * diff + eps * eps))


def sobel_gradient_loss(pred_y: torch.Tensor, target_y: torch.Tensor) -> torch.Tensor:
    kx = (
        torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            device=pred_y.device, dtype=pred_y.dtype,
        ).view(1, 1, 3, 3)
        / 8.0
    )
    ky = kx.transpose(2, 3)

    def _mag(img: torch.Tensor) -> torch.Tensor:
        img_p = F.pad(img, (1, 1, 1, 1), mode="reflect")
        gx = F.conv2d(img_p, kx)
        gy = F.conv2d(img_p, ky)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    return F.l1_loss(_mag(pred_y), _mag(target_y))


def _ssim_single_scale(x: torch.Tensor, y: torch.Tensor, win_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    coords = torch.arange(win_size, device=x.device, dtype=x.dtype) - win_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    win = (g.unsqueeze(1) @ g.unsqueeze(0)).view(1, 1, win_size, win_size)
    pad = win_size // 2

    mu_x = F.conv2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), win)
    mu_y = F.conv2d(F.pad(y, (pad, pad, pad, pad), mode="reflect"), win)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y

    sig_x2 = F.conv2d(F.pad(x * x, (pad, pad, pad, pad), mode="reflect"), win) - mu_x2
    sig_y2 = F.conv2d(F.pad(y * y, (pad, pad, pad, pad), mode="reflect"), win) - mu_y2
    sig_xy = F.conv2d(F.pad(x * y, (pad, pad, pad, pad), mode="reflect"), win) - mu_xy

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)) / ((mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2))
    return ssim_map.mean()


def analytical_3scale_ms_ssim_loss(pred_y: torch.Tensor, target_y: torch.Tensor) -> torch.Tensor:
    """Section IV-E2: 1/3 * sum_{m=0..2} (1 - SSIM(down_{2^m} pred_y, down_{2^m} target_y))."""
    loss = pred_y.new_tensor(0.0)
    x, y = pred_y, target_y
    for m in range(3):
        if m > 0:
            x = F.avg_pool2d(x, kernel_size=2, stride=2)
            y = F.avg_pool2d(y, kernel_size=2, stride=2)
        loss = loss + (1.0 - _ssim_single_scale(x, y))
    return loss / 3.0


def p999_simplegate_range_loss(
    gate_inputs: List[Tuple[torch.Tensor, torch.Tensor]],
    s_u_list: List[int],
) -> torch.Tensor:
    """
    Eq. (43): Non-circular outlier regularizer penalizing SimpleGate inputs exceeding
    permanently frozen P99.9 ceiling tau_clip^(l) = 127 * 2^{-s_U^(l)}.
    """
    loss = gate_inputs[0][0].new_tensor(0.0)
    for (u1, u2), s_u in zip(gate_inputs, s_u_list):
        ceil_val = 127.0 * (2.0 ** (-s_u))
        loss = loss + torch.mean(F.relu(u1.abs() - ceil_val) ** 2)
        loss = loss + torch.mean(F.relu(u2.abs() - ceil_val) ** 2)
    return loss


class AV2ThreeStageLoss(nn.Module):
    """Eq. (44): Unified three-stage objective L_total(k)."""

    def __init__(
        self,
        lambda_grad: float = 0.05,
        alpha_perc: float = 0.02,
        gamma_qat: float = 0.10,
        charb_eps: float = 1e-3,
    ):
        super().__init__()
        self.lambda_grad = lambda_grad
        self.alpha_perc = alpha_perc
        self.gamma_qat = gamma_qat
        self.charb_eps = charb_eps

    def forward(
        self,
        pred_planes: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        gt_planes: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        stage: int,
        gate_inputs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        s_u_list: Optional[List[int]] = None,
    ) -> torch.Tensor:
        py, pcb, pcr = pred_planes
        gy, gcb, gcr = gt_planes

        l_fid = (
            (2.0 / 3.0) * charbonnier_loss(py, gy, self.charb_eps)
            + (1.0 / 6.0) * charbonnier_loss(pcb, gcb, self.charb_eps)
            + (1.0 / 6.0) * charbonnier_loss(pcr, gcr, self.charb_eps)
            + self.lambda_grad * sobel_gradient_loss(py, gy)
        )
        total = l_fid
        if stage >= 2:
            total = total + self.alpha_perc * analytical_3scale_ms_ssim_loss(py, gy)
        if stage >= 3 and gate_inputs is not None and s_u_list is not None:
            total = total + self.gamma_qat * p999_simplegate_range_loss(gate_inputs, s_u_list)
        return total
