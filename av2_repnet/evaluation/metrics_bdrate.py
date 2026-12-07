"""
AOM-CTC v9.0 Statistical Metrics:
  - PSNR-Y & APSNR-YUV (Eq. 45: 2/3, 1/6, 1/6 sequence-averaged MSE weighting)
  - Six-QP PCHIP BD-rate in logarithmic bitrate domain (plus Low/Mid/High sub-ranges)
  - VMAF / VMAF-NEG >= 99.5 saturation sanitization & SSIM-dB (-10*log10(1 - SSIM))
  - libvmaf v3.1.0 (aom_ctc v7.0 preset) subprocess runner.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.interpolate import PchipInterpolator


def compute_psnr_from_mse(mse: float, bit_depth: int = 10) -> float:
    peak = float((1 << bit_depth) - 1)
    if mse <= 0.0:
        return 100.0
    return 10.0 * math.log10((peak * peak) / mse)


def compute_apsnr_yuv(
    mse_y: float, mse_cb: float, mse_cr: float, bit_depth: int = 10
) -> float:
    """Eq. (45): Official AOM-CTC v9.0 Aggregate YUV PSNR (2/3, 1/6, 1/6 MSE weights)."""
    agg_mse = (2.0 / 3.0) * mse_y + (1.0 / 6.0) * mse_cb + (1.0 / 6.0) * mse_cr
    return compute_psnr_from_mse(agg_mse, bit_depth=bit_depth)


def ssim_to_db(ssim: float) -> float:
    """Section V-A3: -10 * log10(1 - SSIM) prior to PCHIP BD-rate integration."""
    return -10.0 * math.log10(max(1e-12, 1.0 - ssim))


def sanitize_vmaf_saturation(
    rates: Sequence[float], qualities: Sequence[float], thresh: float = 99.5
) -> Tuple[np.ndarray, np.ndarray]:
    """
    AOM-CTC v9.0 VMAF/VMAF-NEG saturation rule:
    If non-monotonicity occurs at >= 99.5, prune the non-monotonic point and all higher-bitrate points.
    """
    order = np.argsort(rates)
    r = np.asarray(rates, dtype=np.float64)[order]
    q = np.asarray(qualities, dtype=np.float64)[order]
    for i in range(1, len(q)):
        if q[i] <= q[i - 1] and (q[i] >= thresh or q[i - 1] >= thresh):
            return r[:i], q[:i]
    return r, q


def compute_pchip_bdrate(
    r_anchor: Sequence[float],
    q_anchor: Sequence[float],
    r_test: Sequence[float],
    q_test: Sequence[float],
    is_vmaf: bool = False,
) -> Optional[float]:
    """
    AOM-CTC v9.0 Bjøntegaard Delta-rate (%) using PCHIP interpolation of log(rate) vs. quality.
    Negative values denote bitrate savings at equivalent quality.
    Returns None if non-monotonicity invalidates the curve (excluding saturation pruning for VMAF).
    """
    if is_vmaf:
        ra, qa = sanitize_vmaf_saturation(r_anchor, q_anchor)
        rt, qt = sanitize_vmaf_saturation(r_test, q_test)
    else:
        oa = np.argsort(r_anchor)
        ot = np.argsort(r_test)
        ra, qa = np.asarray(r_anchor, dtype=np.float64)[oa], np.asarray(q_anchor, dtype=np.float64)[oa]
        rt, qt = np.asarray(r_test, dtype=np.float64)[ot], np.asarray(q_test, dtype=np.float64)[ot]

    if len(qa) < 2 or len(qt) < 2:
        return None
    if np.any(np.diff(qa) <= 0.0) or np.any(np.diff(qt) <= 0.0):
        return None

    q_min = max(float(qa[0]), float(qt[0]))
    q_max = min(float(qa[-1]), float(qt[-1]))
    if q_max <= q_min:
        return None

    p_anchor = PchipInterpolator(qa, np.log(ra))
    p_test = PchipInterpolator(qt, np.log(rt))
    int_anchor = float(p_anchor.integrate(q_min, q_max))
    int_test = float(p_test.integrate(q_min, q_max))
    avg_diff = (int_test - int_anchor) / (q_max - q_min)
    return (math.exp(avg_diff) - 1.0) * 100.0


def compute_subrange_bdrates(
    r_anchor: Sequence[float],
    q_anchor: Sequence[float],
    r_test: Sequence[float],
    q_test: Sequence[float],
) -> Dict[str, Optional[float]]:
    """
    Compute full 6-QP BD-rate plus Low (QP1-4: indices 2:6 high-QP/low-rate),
    Mid (QP2-5: indices 1:5), and High (QP3-6: indices 0:4) sub-ranges.
    Assumes inputs are ordered by ascending QP (descending bitrate) or descending QP;
    sorts by ascending bitrate first so index 0 = lowest quality (highest QP).
    """
    oa = np.argsort(r_anchor)
    ot = np.argsort(r_test)
    ra, qa = np.asarray(r_anchor)[oa], np.asarray(q_anchor)[oa]
    rt, qt = np.asarray(r_test)[ot], np.asarray(q_test)[ot]
    return {
        "full_6qp": compute_pchip_bdrate(ra, qa, rt, qt),
        "low_q": compute_pchip_bdrate(ra[:4], qa[:4], rt[:4], qt[:4]),
        "mid_q": compute_pchip_bdrate(ra[1:5], qa[1:5], rt[1:5], qt[1:5]),
        "high_q": compute_pchip_bdrate(ra[2:6], qa[2:6], rt[2:6], qt[2:6]),
    }


def run_libvmaf_aom_ctc(
    ref_yuv: str | Path,
    dist_yuv: str | Path,
    width: int,
    height: int,
    out_json: str | Path,
    vmaf_bin: str = "vmaf",
) -> Dict[str, float]:
    """Run libvmaf v3.1.0 with AOM-CTC metrics: VMAF, VMAF-NEG, SSIM, CIEDE2000, CAMBI."""
    cmd = [
        vmaf_bin,
        "--reference", str(ref_yuv),
        "--distorted", str(dist_yuv),
        "--width", str(width),
        "--height", str(height),
        "--pixel_format", "420",
        "--bitdepth", "10",
        "--model", "version=vmaf_v0.6.1:name=vmaf",
        "--model", "version=vmaf_v0.6.1neg:name=vmaf_neg",
        "--feature", "float_ssim",
        "--feature", "ciede",
        "--feature", "cambi",
        "--json",
        "--output", str(out_json),
    ]
    subprocess.run(cmd, check=True)
    with open(out_json, "r", encoding="utf-8") as f:
        res = json.load(f)
    pm = res["pooled_metrics"]
    return {
        "vmaf": float(pm["vmaf"]["mean"]),
        "vmaf_neg": float(pm["vmaf_neg"]["mean"]),
        "ssim": float(pm["float_ssim"]["mean"]),
        "ssim_db": ssim_to_db(float(pm["float_ssim"]["mean"])),
        "ciede2000": float(pm["ciede2000"]["mean"]),
        "cambi": float(pm["cambi"]["mean"]),
    }
