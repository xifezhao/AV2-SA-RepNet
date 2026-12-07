"""
Per-Channel Power-of-Two Weight Scale Computation and Exact Euclidean L1-Ball Projection.

Implements Eqs. (24)-(25) of the AV2-SA-RepNet manuscript:
  - s_{W,c} = floor(log2(127 / max(||W_c||_inf, eps)))
  - For K_fan = k_h * k_w * C_in > 256 (e.g., Tail 3x3 with C in {32,48,64}):
      R_{L1, c} = (2^15 - K_fan / 2) * 2^{-s_{W,c}}
      W_tilde_c = Pi_{l1}(W_c; R_{L1, c}) via exact Duchi et al. (2008) projection.
  - Monotonic shrinkage |W_tilde_{c,i}| <= |W_{c,i}| guarantees s_{W,c} remains valid
    and ||W_hat_{c,int}||_1 <= 2^15 after round-half-up quantization.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def compute_per_channel_sw(weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Eq. (24): Per-output-channel power-of-two weight shift exponent s_{W,c} in Z."""
    w_flat = weight.detach().reshape(weight.shape[0], -1)
    max_abs = w_flat.abs().amax(dim=1).clamp(min=eps)
    sw = torch.floor(torch.log2(127.0 / max_abs)).to(torch.int32)
    return sw


@torch.no_grad()
def _project_vector_l1_ball(v: torch.Tensor, radius: float) -> torch.Tensor:
    """
    Exact Euclidean projection onto the L1 ball {x : ||x||_1 <= radius}
    (Duchi et al., ICML 2008). Monotonically shrinks every coordinate: |x_i| <= |v_i|.
    """
    if radius <= 0.0:
        return torch.zeros_like(v)
    abs_v = v.abs()
    if abs_v.sum().item() <= radius:
        return v
    u, _ = torch.sort(abs_v, descending=True)
    cssv = torch.cumsum(u, dim=0) - radius
    ind = torch.arange(1, u.numel() + 1, device=v.device, dtype=u.dtype)
    cond = u - cssv / ind > 0
    rho = int(torch.nonzero(cond, as_tuple=False)[-1].item())
    theta = cssv[rho] / float(rho + 1)
    return torch.sign(v) * torch.clamp(abs_v - theta, min=0.0)


@torch.no_grad()
def project_l1_ball_channelwise(
    weight: torch.Tensor,
    s_w: torch.Tensor,
    fan_in_threshold: int = 256,
    l1_int_bound: int = 32768,  # 2^15
) -> torch.Tensor:
    """
    Eq. (25): Apply floating-point Euclidean L1-ball projection per output channel
    whenever K_fan = k_h * k_w * C_in > fan_in_threshold.
    """
    c_out = weight.shape[0]
    w_flat = weight.reshape(c_out, -1)
    k_fan = w_flat.shape[1]
    if k_fan <= fan_in_threshold:
        return weight

    w_proj = w_flat.clone()
    margin = float(l1_int_bound) - 0.5 * float(k_fan)
    for c in range(c_out):
        radius = margin * (2.0 ** (-int(s_w[c].item())))
        w_proj[c] = _project_vector_l1_ball(w_flat[c], radius)
    return w_proj.reshape_as(weight)
