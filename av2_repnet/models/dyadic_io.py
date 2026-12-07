"""
Dyadic 2^-B sample normalization, reflective boundary padding, native 4:2:0
Space-to-Depth (U_2 / U_2^-1), and closed-form frame-level dyadic residual scaling.

Implements Eqs. (1)-(7) and Eq. (21) of the AV2-SA-RepNet manuscript.
"""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn.functional as F


def dyadic_normalize(x_int: torch.Tensor, bit_depth: int = 10) -> torch.Tensor:
    """Eq. (1): Exact power-of-two normalization into D_B = {k * 2^-B}."""
    return x_int.to(torch.float32) * (2.0 ** (-bit_depth))


def dyadic_clamp_and_round(x_dyadic: torch.Tensor, bit_depth: int = 10) -> torch.Tensor:
    """Eq. (4): Round-half-up (floor(2^B * x + 0.5)) and clamp to [0, 2^B - 1], returning D_B."""
    scale = float(1 << bit_depth)
    max_val = float((1 << bit_depth) - 1)
    q_int = torch.clamp(torch.floor(x_dyadic * scale + 0.5), 0.0, max_val)
    return q_int * (2.0 ** (-bit_depth))


def reflective_pad_to_mult4(
    y: torch.Tensor, cb: torch.Tensor, cr: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[int, int]]:
    """
    Section III-A1: Reflective boundary extension P_ref on bottom/right borders
    so luma (H, W) is a multiple of 4 (4x4 MI grid alignment).
    Input shapes:
      y:  (B, 1, H0, W0)
      cb: (B, 1, H0//2, W0//2)
      cr: (B, 1, H0//2, W0//2)
    """
    _, _, h0, w0 = y.shape
    h_pad = ((h0 + 3) // 4) * 4 - h0
    w_pad = ((w0 + 3) // 4) * 4 - w0
    if h_pad > 0 or w_pad > 0:
        y = F.pad(y, (0, w_pad, 0, h_pad), mode="reflect")
        cb = F.pad(cb, (0, w_pad // 2, 0, h_pad // 2), mode="reflect")
        cr = F.pad(cr, (0, w_pad // 2, 0, h_pad // 2), mode="reflect")
    return y, cb, cr, (h0, w0)


def crop_from_pad(
    y: torch.Tensor, cb: torch.Tensor, cr: torch.Tensor, orig_hw: Tuple[int, int]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Crop padded 4:2:0 planes back to active picture dimensions (H0, W0)."""
    h0, w0 = orig_hw
    return (
        y[:, :, :h0, :w0],
        cb[:, :, : h0 // 2, : w0 // 2],
        cr[:, :, : h0 // 2, : w0 // 2],
    )


def space_to_depth_420(y: torch.Tensor, cb: torch.Tensor, cr: torch.Tensor) -> torch.Tensor:
    """
    Eqs. (6)-(7): Lossless 2x2 polyphase space-to-depth U_2 on luma concatenated
    with native 4:2:0 chroma -> X_t in R^{B x 6 x H/2 x W/2}.
    Explicit indexing: [U_2(Y)]_{c, u, v} = Y_{0, 2u + floor(c/2), 2v + (c mod 2)}.
    """
    y_unshuffled = F.pixel_unshuffle(y, downscale_factor=2)
    return torch.cat([y_unshuffled, cb, cr], dim=1)


def depth_to_space_420(dx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Eq. (20): Inverse polyphase rearrangement U_2^-1 on channels 0:4 for luma
    and direct extraction of channels 4, 5 for Cb, Cr.
    """
    dy = F.pixel_shuffle(dx[:, 0:4, :, :], upscale_factor=2)
    dcb = dx[:, 4:5, :, :]
    dcr = dx[:, 5:6, :, :]
    return dy, dcb, dcr


@torch.no_grad()
def solve_closed_form_dyadic_scale(
    gt_planes: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    lr_planes: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    delta_planes: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    bit_depth: int = 10,
    eps: float = 1e-8,
    strict_per_plane: bool = True,
    rdo_mse_margin: float = 0.0,
) -> Tuple[int, Tuple[int, int, int]]:
    """
    Eq. (21) & Section III-C3:
    Closed-form encoder least-squares projection onto Q_dyadic = {k/8 | k in 0..15}
    plus strict frame-level RDO enable gate eta_t in {0, 1}.

    Args:
        strict_per_plane: If True (recommended for TCSVT production), zero out k_c
            on any plane whose 10-bit rounded reconstruction does not strictly
            reduce that plane's MSE.
        rdo_mse_margin: Minimum weighted-MSE reduction required to pay the 2-byte
            frame OBU_METADATA signaling cost (delta_D > lambda_QP * delta_R).

    Returns:
        eta_t: 1 if 10-bit rounded reconstruction beats the RDO margin, else 0.
        k_vec: (k_Y, k_Cb, k_Cr) integers in [0, 15], where omega_c = k_c / 8.
    """
    k_list = []
    mse_lr_list = []
    mse_enh_list = []

    for gt, lr, delta in zip(gt_planes, lr_planes, delta_planes):
        diff = gt - lr
        num = torch.sum(diff * delta).item()
        den = torch.sum(delta * delta).item() + eps
        omega_cont = num / den
        k_c = int(round(omega_cont * 8.0))
        k_c = max(0, min(15, k_c))

        mse_lr = torch.mean((gt - lr) ** 2).item()
        if k_c > 0:
            recon = dyadic_clamp_and_round(lr + (k_c / 8.0) * delta, bit_depth=bit_depth)
            mse_enh = torch.mean((gt - recon) ** 2).item()
            if strict_per_plane and mse_enh >= mse_lr:
                k_c = 0
                mse_enh = mse_lr
        else:
            mse_enh = mse_lr

        k_list.append(k_c)
        mse_lr_list.append(mse_lr)
        mse_enh_list.append(mse_enh)

    if k_list[0] == 0 and k_list[1] == 0 and k_list[2] == 0:
        return 0, (0, 0, 0)

    # Official AOM-CTC v9.0 4:1:1 (2/3, 1/6, 1/6) weighted MSE criterion for eta_t
    w = (2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0)
    weighted_mse_lr = sum(wi * m for wi, m in zip(w, mse_lr_list))
    weighted_mse_enh = sum(wi * m for wi, m in zip(w, mse_enh_list))
    eta_t = 1 if (weighted_mse_lr - weighted_mse_enh) > rdo_mse_margin else 0
    if eta_t == 0:
        return 0, (0, 0, 0)
    return 1, (k_list[0], k_list[1], k_list[2])


def compute_dyadic_rdo_mse_margin(
    qp: int,
    width: int,
    height: int,
    bit_depth: int = 10,
    metadata_bytes: int = 2,
) -> float:
    """
    Approximate AV2 RDO MSE threshold (in 2^-B normalized domain) corresponding to
    paying `metadata_bytes` (16 bits) in OBU_METADATA for a frame of size W x H.
    Ensures eta_t = 0 whenever bitrate tax exceeds PSNR gain on tiny RA/LD frames.
    """
    # Standard AV2/AVM lambda scaling approximation in 10-bit integer domain:
    # lambda_int ~ 0.0005 * 2^((qp - 110) / 20), converted to 2^-B normalized domain
    q_exp = max(-2.0, min(8.0, (qp - 110.0) / 20.0))
    lambda_int = 0.25 * (2.0 ** q_exp)
    bits = float(metadata_bytes * 8)
    n_luma = float(width * height)
    delta_mse_int = (lambda_int * bits) / max(n_luma, 1.0)
    scale = float(1 << bit_depth)
    return delta_mse_int / (scale * scale)


def compute_sequence_metadata_bytes(eta_flags: list[int], active_frame_bytes: int = 2) -> int:
    """
    Exact OBU_METADATA byte accounting for a sequence:
    - If all frames have eta_t == 0, sequence-level filter is disabled (0 bytes).
    - Otherwise, 1 sequence header byte + ceil(N/8) enable-bitmask bytes +
      `active_frame_bytes` only for frames where eta_t == 1.
    """
    n_active = sum(1 for e in eta_flags if e == 1)
    if n_active == 0:
        return 0
    bitmask_bytes = (len(eta_flags) + 7) // 8
    return 1 + bitmask_bytes + n_active * active_frame_bytes
