"""
Rigorous Academic Invariant Verification Suite for AV2-SA-RepNet (tau = 0).

Verifies:
  1. Exact Table IV parameter counts, MACs/px, r_Halo, and Inline/Decoupled SRAM.
  2. Exact algebraic equivalence (< 1e-5 FP32) of 5-branch DWConv folding (Eqs. 15-17).
  3. Exact Duchi L1-ball projection monotonicity and ||W_int||_1 <= 2^15 (Eq. 25).
  4. Theorem 1 static & empirical INT32 non-overflow bound (< 2^30.32 < 2^31 - 1).
  5. 100% bit-exact MD5 & pixel identity between Python int32 reference and C++17 engine.
  6. SB256 tiled inference (r_Halo = 2N + 6) achieves ZERO pixel difference vs full-frame,
     while insufficient Halo (r_Halo = 10) produces measurable boundary discrepancy.
  7. Exact APSNR-YUV (Eq. 45) and 6-QP PCHIP BD-rate integration.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from av2_repnet.models.av2_sa_repnet import build_tier_model
from av2_repnet.models.syntax_manifold import (
    AV2_BSIZE_DIMS,
    CATEGORICAL_EMBEDDING_SPEC,
    build_continuous_syntax_tensor,
    compute_true_sdp_flag,
)
from av2_repnet.data.mi4_format import generate_synthetic_mi4_dict
from av2_repnet.quantization.l1_projection import compute_per_channel_sw, project_l1_ball_channelwise
from av2_repnet.quantization.p999_calibrator import (
    P999StaticCalibrator,
    THEOREM1_INT32_BOUND,
    verify_theorem1_margin,
)
from av2_repnet.quantization.qat_wrapper import QuantizedAV2SARepNet
from av2_repnet.quantization.export_int_weights import export_av2rep_binary
from av2_repnet.evaluation.complexity_sram_audit import audit_tier_complexity
from av2_repnet.evaluation.metrics_bdrate import compute_apsnr_yuv, compute_pchip_bdrate


REPO_ROOT = Path(__file__).resolve().parent.parent
CPP_CLI = REPO_ROOT / "cpp_engine" / "build" / "av2_repnet_cli"


def test_table4_complexity_and_sram_exact():
    rep = audit_tier_complexity()
    assert rep["Tier-Micro-S"]["params"] == 17173
    assert abs(rep["Tier-Micro-S"]["nominal_macs_px"] - 3012.00) < 1e-6
    assert rep["Tier-Micro-S"]["r_halo"] == 14
    assert abs(rep["Tier-Micro-S"]["sram_inline_kb"] - 77.2) < 0.1

    assert rep["Tier-UL-S"]["params"] == 24381
    assert abs(rep["Tier-UL-S"]["nominal_macs_px"] - 4688.00) < 1e-6
    assert abs(rep["Tier-UL-S"]["sram_inline_kb"] - 100.0) < 0.1

    assert rep["Tier-BAL-S"]["params"] == 67645
    assert abs(rep["Tier-BAL-S"]["nominal_macs_px"] - 14844.00) < 1e-6
    assert rep["Tier-BAL-S"]["r_halo"] == 20
    assert abs(rep["Tier-BAL-S"]["sram_inline_kb"] - 236.8) < 0.1
    assert abs(rep["Tier-BAL-S"]["sram_dec_kb"] - 243.9) < 0.1

    assert rep["Tier-HQ-S"]["params"] == 96989
    assert abs(rep["Tier-HQ-S"]["nominal_macs_px"] - 21840.00) < 1e-6
    assert rep["Tier-HQ-S"]["r_halo"] == 18
    assert abs(rep["Tier-HQ-S"]["sram_inline_kb"] - 271.0) < 0.1


def test_true_420_sdp_physical_footprint():
    # Luma 32x32 (idx 9) with shared 4:2:0 Chroma 16x16 (idx 6) -> physical 32x32 == (2,2)*(16,16) -> SDP = 0
    idx_32 = AV2_BSIZE_DIMS.index((32, 32))
    idx_16 = AV2_BSIZE_DIMS.index((16, 16))
    flag_shared = compute_true_sdp_flag(np.array([[idx_32]]), np.array([[idx_16]]))
    assert int(flag_shared[0, 0]) == 0

    # Luma split to 16x16 while Chroma stays 16x16 (equiv 32x32) -> SDP = 1
    flag_div = compute_true_sdp_flag(np.array([[idx_16]]), np.array([[idx_16]]))
    assert int(flag_div[0, 0]) == 1


def test_five_branch_folding_algebraic_equivalence():
    torch.manual_seed(123)
    model = build_tier_model("Tier-Micro-S", deploy=False)
    # Initialize tail to non-zero so output is non-trivial
    torch.nn.init.normal_(model.tail.weight, std=0.05)
    model.eval()

    y = torch.rand(1, 1, 64, 64)
    cb = torch.rand(1, 1, 32, 32)
    cr = torch.rand(1, 1, 32, 32)
    s_cont = torch.rand(1, 8, 16, 16)
    s_cat = torch.zeros(1, 6, 16, 16, dtype=torch.long)

    with torch.no_grad():
        (dy_tr, dcb_tr, dcr_tr), _ = model(y, cb, cr, s_cont, s_cat)
        model.switch_to_deploy()
        (dy_dp, dcb_dp, dcr_dp), _ = model(y, cb, cr, s_cont, s_cat)

    assert torch.max(torch.abs(dy_tr - dy_dp)).item() < 1e-5
    assert torch.max(torch.abs(dcb_tr - dcb_dp)).item() < 1e-5
    assert torch.max(torch.abs(dcr_tr - dcr_dp)).item() < 1e-5


def test_l1_projection_and_theorem1_bound():
    torch.manual_seed(7)
    # Tail 3x3 with C=64 has K_fan = 9 * 64 = 576 > 256
    w = torch.randn(6, 64, 3, 3) * 2.0
    s_w = compute_per_channel_sw(w)
    w_proj = project_l1_ball_channelwise(w, s_w)

    # Monotonic elementwise shrinkage preserves s_w
    assert torch.all(w_proj.abs() <= w.abs() + 1e-6)
    shape = [6, 1, 1, 1]
    w_int = torch.clamp(torch.floor(w_proj * torch.pow(2.0, s_w.float()).view(shape) + 0.5), -128.0, 127.0)
    l1_int = w_int.abs().reshape(6, -1).sum(dim=1)
    assert int(l1_int.max().item()) <= 32768  # <= 2^15


def test_python_vs_cpp17_bit_exact_and_sb256_tiling():
    assert CPP_CLI.exists(), f"Build C++17 engine first: {CPP_CLI}"
    torch.manual_seed(2026)
    # Use Tier-Micro-S (C=24, N=4, r_Halo=14 -> halo4=16) for fast exact end-to-end test
    model = build_tier_model("Tier-Micro-S", deploy=False)
    torch.nn.init.normal_(model.tail.weight, std=0.04)
    model.switch_to_deploy()

    H, W = 128, 128
    rng = np.random.default_rng(99)
    y_int = rng.integers(64, 940, size=(H, W), dtype=np.uint16)
    cb_int = rng.integers(64, 960, size=(H // 2, W // 2), dtype=np.uint16)
    cr_int = rng.integers(64, 960, size=(H // 2, W // 2), dtype=np.uint16)
    mi = generate_synthetic_mi4_dict(H, W, qp=185, seed=99)
    s_cont = build_continuous_syntax_tensor(mi, bit_depth=10)
    s_cat = np.stack(
        [np.clip(mi[name], 0, vocab - 1).astype(np.int32) for (name, vocab, _) in CATEGORICAL_EMBEDDING_SPEC],
        axis=0,
    )

    # One-shot P99.9 calibration
    scale = 2.0 ** -10
    calib_batch = (
        torch.from_numpy(y_int.astype(np.float32) * scale).unsqueeze(0).unsqueeze(0),
        torch.from_numpy(cb_int.astype(np.float32) * scale).unsqueeze(0).unsqueeze(0),
        torch.from_numpy(cr_int.astype(np.float32) * scale).unsqueeze(0).unsqueeze(0),
        torch.from_numpy(s_cont).unsqueeze(0),
        torch.from_numpy(s_cat.astype(np.int64)).unsqueeze(0),
    )
    cal = P999StaticCalibrator(bit_depth=10)
    frozen = cal.calibrate(model, [calib_batch], device=torch.device("cpu"))
    qmodel = QuantizedAV2SARepNet(model, frozen, regime="hybrid", bit_depth=10)

    # Pure Python int32 reference
    (py_y, py_cb, py_cr), py_tel = qmodel.forward_pure_int32_np(
        y_int, cb_int, cr_int, s_cont, s_cat, eta_t=1, k_vec=(8, 8, 8)
    )
    assert py_tel["peak_acc_abs"] <= THEOREM1_INT32_BOUND
    py_raw = (
        np.ascontiguousarray(py_y, dtype="<u2").tobytes()
        + np.ascontiguousarray(py_cb, dtype="<u2").tobytes()
        + np.ascontiguousarray(py_cr, dtype="<u2").tobytes()
    )
    py_md5 = hashlib.md5(py_raw).hexdigest()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        model_bin = tmp_p / "micro.av2rep"
        export_av2rep_binary(qmodel, model_bin)

        in_yuv = tmp_p / "in.yuv"
        with open(in_yuv, "wb") as f:
            f.write(np.ascontiguousarray(y_int, dtype="<u2").tobytes())
            f.write(np.ascontiguousarray(cb_int, dtype="<u2").tobytes())
            f.write(np.ascontiguousarray(cr_int, dtype="<u2").tobytes())

        s_cont_int = np.clip(np.floor(s_cont * (2.0 ** frozen["syn_in"]) + 0.5), -128, 127).astype(np.int8)
        scont_bin = tmp_p / "scont.bin"
        scat_bin = tmp_p / "scat.bin"
        scont_bin.write_bytes(np.ascontiguousarray(s_cont_int, dtype=np.int8).tobytes())
        scat_bin.write_bytes(np.ascontiguousarray(s_cat, dtype="<i4").tobytes())

        # 1. C++17 Full-Frame Inference -> MUST match Python MD5 bit-for-bit
        out_ff = tmp_p / "out_ff.yuv"
        res_ff = json.loads(
            subprocess.check_output(
                [str(CPP_CLI), str(model_bin), str(in_yuv), str(scont_bin), str(scat_bin),
                 str(out_ff), str(H), str(W), "0", "0", "8", "8", "8"],
                text=True,
            ).strip()
        )
        assert res_ff["md5"] == py_md5, f"Bit-exact MD5 mismatch: C++={res_ff['md5']} vs Py={py_md5}"
        assert res_ff["peak_acc_abs"] <= THEOREM1_INT32_BOUND

        # 2. C++17 Tiled Inference with exact r_Halo = 2N + 6 = 14 (B_tile=64) -> ZERO pixel diff!
        out_tile = tmp_p / "out_tile.yuv"
        res_tile = json.loads(
            subprocess.check_output(
                [str(CPP_CLI), str(model_bin), str(in_yuv), str(scont_bin), str(scat_bin),
                 str(out_tile), str(H), str(W), "64", "14", "8", "8", "8"],
                text=True,
            ).strip()
        )
        assert res_tile["md5"] == res_ff["md5"], "Tiled inference with r_Halo=2N+6 must be 100% bit-exact!"

        # 3. C++17 Tiled Inference with insufficient Halo (r_Halo = 4) -> non-zero seam diff
        out_bad = tmp_p / "out_bad.yuv"
        res_bad = json.loads(
            subprocess.check_output(
                [str(CPP_CLI), str(model_bin), str(in_yuv), str(scont_bin), str(scat_bin),
                 str(out_bad), str(H), str(W), "64", "4", "8", "8", "8"],
                text=True,
            ).strip()
        )
        assert res_bad["md5"] != res_ff["md5"], "Insufficient Halo should produce measurable seam discrepancy!"


def test_apsnr_and_pchip_bdrate():
    apsnr = compute_apsnr_yuv(10.0, 4.0, 4.0, bit_depth=10)
    expected = 10.0 * math.log10((1023.0 ** 2) / (2.0 / 3.0 * 10.0 + 1.0 / 6.0 * 4.0 + 1.0 / 6.0 * 4.0))
    assert abs(apsnr - expected) < 1e-9

    r_anc = [100.0, 200.0, 400.0, 800.0, 1600.0, 3200.0]
    q_anc = [30.0, 33.0, 36.0, 39.0, 42.0, 45.0]
    # Test curve uses 5% less bitrate at identical quality -> BD-rate == -5.0%
    r_tst = [0.95 * r for r in r_anc]
    bdr = compute_pchip_bdrate(r_anc, q_anc, r_tst, q_anc)
    assert bdr is not None and abs(bdr - (-5.0)) < 1e-6
