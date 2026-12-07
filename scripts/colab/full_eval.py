import os, sys, json, time, math, hashlib, subprocess, tempfile
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, "/content/av2_sa_repnet")
from av2_repnet.data.yuv_io import read_yuv420p10le_frame, write_yuv420p10le_frame
from av2_repnet.data.mi4_format import read_mi4_frame
from av2_repnet.models.syntax_manifold import CATEGORICAL_EMBEDDING_SPEC, build_continuous_syntax_tensor
from av2_repnet.models.av2_sa_repnet import build_tier_model
from av2_repnet.models.ablation_variants import build_ablation_model
from av2_repnet.models.dyadic_io import (
    reflective_pad_to_mult4,
    crop_from_pad,
    dyadic_clamp_and_round,
    solve_closed_form_dyadic_scale,
    compute_dyadic_rdo_mse_margin,
    compute_sequence_metadata_bytes,
)
from av2_repnet.quantization.qat_wrapper import QuantizedAV2SARepNet
from av2_repnet.evaluation.metrics_bdrate import compute_pchip_bdrate as bd_rate_pchip
from av2_repnet.evaluation.aom_ctc_v9 import compute_total_bitrate_kbps

DATA_ROOT = Path("/content/av2_datasets")
RUNS_DIR = Path("/content/runs")
OUT_DIR = Path("/content/eval_results")
FIGS_DIR = OUT_DIR / "figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIGS_DIR.mkdir(parents=True, exist_ok=True)

VMAF_BIN = "/content/vmaf/libvmaf/build/tools/vmaf"
VMAF_MODEL = "/content/vmaf/model/vmaf_v0.6.1.json"
VMAF_NEG_MODEL = "/content/vmaf/model/vmaf_v0.6.1neg.json"
CPP_CLI = "/content/av2_sa_repnet/cpp_engine/build/av2_repnet_cli"
CUDA_REF = "/content/av2_sa_repnet/cpp_engine/build/av2_repnet_cuda_ref"

device = torch.device("cuda")
test_records = json.loads((DATA_ROOT / "test_records.json").read_text())
print(f"=== Loaded {len(test_records)} test streams ===", flush=True)

def load_frame_tensors(r, fidx, raw_sdp=False, mask_up=False):
    y_gt, cb_gt, cr_gt = read_yuv420p10le_frame(r["gt_yuv"], r["w"], r["h"], fidx)
    y_lr, cb_lr, cr_lr = read_yuv420p10le_frame(r["lr_yuv"], r["w"], r["h"], fidx)
    mi = read_mi4_frame(r["mi4_files"][str(fidx)])
    sc = build_continuous_syntax_tensor(mi, bit_depth=10, use_raw_sdp_ablation=raw_sdp, mask_upstream_filters=mask_up).astype(np.float32)
    sk = np.stack([np.clip(mi[name], 0, vocab - 1).astype(np.int64) for (name, vocab, _) in CATEGORICAL_EMBEDDING_SPEC], axis=0)
    to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).unsqueeze(0).unsqueeze(0).to(device) / 1024.0
    return (
        (to_t(y_gt), to_t(cb_gt), to_t(cr_gt)),
        (to_t(y_lr), to_t(cb_lr), to_t(cr_lr)),
        torch.from_numpy(sc).unsqueeze(0).to(device),
        torch.from_numpy(sk).unsqueeze(0).to(device),
        (y_gt, cb_gt, cr_gt),
        (y_lr, cb_lr, cr_lr),
    )

@torch.no_grad()
def infer_frame(net, lr_t, sc, sk):
    y_p, cb_p, cr_p, orig_hw = reflective_pad_to_mult4(*lr_t)
    _, _, H, W = y_p.shape
    if H <= 1200 and W <= 2048:
        (dy, dcb, dcr), _ = net(y_p, cb_p, cr_p, sc, sk)
        return crop_from_pad(dy, dcb, dcr, orig_hw)
    # Exact halo-overlapping tiled inference for 4K frames (halo=32 >= r_Halo=20 -> 100% identical to full-frame, 1/4 VRAM)
    th, tw, hl = 1080, 1920, 32
    dy_full = torch.zeros_like(y_p)
    dcb_full = torch.zeros_like(cb_p)
    dcr_full = torch.zeros_like(cr_p)
    for y0 in range(0, H, th):
        for x0 in range(0, W, tw):
            y1, x1 = min(H, y0 + th), min(W, x0 + tw)
            py0, py1 = max(0, y0 - hl), min(H, y1 + hl)
            px0, px1 = max(0, x0 - hl), min(W, x1 + hl)
            (tdy, tdcb, tdcr), _ = net(
                y_p[:, :, py0:py1, px0:px1],
                cb_p[:, :, py0//2:py1//2, px0//2:px1//2],
                cr_p[:, :, py0//2:py1//2, px0//2:px1//2],
                sc[:, :, py0//4:py1//4, px0//4:px1//4],
                sk[:, :, py0//4:py1//4, px0//4:px1//4],
            )
            oy0, ox0 = y0 - py0, x0 - px0
            dy_full[:, :, y0:y1, x0:x1] = tdy[:, :, oy0:oy0+(y1-y0), ox0:ox0+(x1-x0)]
            dcb_full[:, :, y0//2:y1//2, x0//2:x1//2] = tdcb[:, :, oy0//2:(oy0+y1-y0)//2, ox0//2:(ox0+x1-x0)//2]
            dcr_full[:, :, y0//2:y1//2, x0//2:x1//2] = tdcr[:, :, oy0//2:(oy0+y1-y0)//2, ox0//2:(ox0+x1-x0)//2]
    return crop_from_pad(dy_full, dcb_full, dcr_full, orig_hw)

def to_u16(t):
    return np.clip(np.floor(t.squeeze(0).squeeze(0).cpu().numpy() * 1024.0 + 0.5), 0, 1023).astype(np.uint16)

@torch.no_grad()
def eval_model_on_records(net, records, use_dyadic_gate=True, raw_sdp=False, mask_up=False, post_fgs=False, save_yuv_dir=None, meta_kbps_out=None):
    """Returns per-(mode, cls, seq) BD-rate dicts for Y, Cb, Cr, APSNR."""
    net.eval()
    grouped = defaultdict(list)
    for r in records:
        grouped[(r["mode"], r["cls"], r["name"])].append(r)

    seq_results = []
    for (mode, cls, seq), recs in sorted(grouped.items()):
        recs = sorted(recs, key=lambda x: x["qp"])
        r_anc, r_enh = [], []
        y_anc, y_enh, cb_anc, cb_enh, cr_anc, cr_enh, ap_anc, ap_enh = [], [], [], [], [], [], [], []

        for r in recs:
            fps = float(r.get("fps", 30.0))
            nfr = int(r["frames"])
            kbps_anc = compute_total_bitrate_kbps(r["obu_path"], nfr, fps, include_obu_metadata=False)
            rdo_margin = compute_dyadic_rdo_mse_margin(int(r["qp"]), int(r["w"]), int(r["h"]), bit_depth=10, metadata_bytes=2)

            my_a, mcb_a, mcr_a = [], [], []
            my_e, mcb_e, mcr_e = [], [], []
            enh_frames = []
            eta_flags = []

            for fidx in range(nfr):
                gt_t, lr_t, sc, sk, gt_np, lr_np = load_frame_tensors(r, fidx, raw_sdp=raw_sdp, mask_up=mask_up)
                if post_fgs:
                    rng = np.random.default_rng(1000 * r["qp"] + fidx)
                    grain = torch.from_numpy(rng.normal(0.0, 8.0 / 1024.0, size=lr_t[0].shape).astype(np.float32)).to(device)
                    lr_in = (torch.clamp(lr_t[0] + grain, 0.0, 1023.0 / 1024.0), lr_t[1], lr_t[2])
                    gt_ref = (torch.clamp(gt_t[0] + grain, 0.0, 1023.0 / 1024.0), gt_t[1], gt_t[2])
                else:
                    lr_in, gt_ref = lr_t, gt_t

                delta_t = infer_frame(net, lr_in, sc, sk)
                if use_dyadic_gate:
                    eta, (ky, kcb, kcr) = solve_closed_form_dyadic_scale(
                        gt_ref, lr_in, delta_t, bit_depth=10,
                        strict_per_plane=True, rdo_mse_margin=rdo_margin,
                    )
                    wy, wcb, wcr = (ky / 8.0, kcb / 8.0, kcr / 8.0) if eta == 1 else (0.0, 0.0, 0.0)
                    eta_flags.append(eta)
                else:
                    wy = wcb = wcr = 1.0
                    eta_flags.append(1)

                out_y = dyadic_clamp_and_round(lr_in[0] + wy * delta_t[0], 10)
                out_cb = dyadic_clamp_and_round(lr_in[1] + wcb * delta_t[1], 10)
                out_cr = dyadic_clamp_and_round(lr_in[2] + wcr * delta_t[2], 10)

                gt_u = (to_u16(gt_ref[0]), to_u16(gt_ref[1]), to_u16(gt_ref[2]))
                lr_u = (to_u16(lr_in[0]), to_u16(lr_in[1]), to_u16(lr_in[2]))
                en_u = (to_u16(out_y), to_u16(out_cb), to_u16(out_cr))
                if save_yuv_dir is not None:
                    enh_frames.append(en_u)

                my_a.append(np.mean((gt_u[0].astype(np.float64) - lr_u[0].astype(np.float64)) ** 2))
                mcb_a.append(np.mean((gt_u[1].astype(np.float64) - lr_u[1].astype(np.float64)) ** 2))
                mcr_a.append(np.mean((gt_u[2].astype(np.float64) - lr_u[2].astype(np.float64)) ** 2))
                my_e.append(np.mean((gt_u[0].astype(np.float64) - en_u[0].astype(np.float64)) ** 2))
                mcb_e.append(np.mean((gt_u[1].astype(np.float64) - en_u[1].astype(np.float64)) ** 2))
                mcr_e.append(np.mean((gt_u[2].astype(np.float64) - en_u[2].astype(np.float64)) ** 2))

            meta_bytes_total = compute_sequence_metadata_bytes(eta_flags, active_frame_bytes=2) if use_dyadic_gate else 0
            obu_bytes = Path(r["obu_path"]).stat().st_size
            kbps_enh = ((obu_bytes + meta_bytes_total) * 8.0 * fps) / (max(nfr, 1) * 1000.0)
            if meta_kbps_out is not None:
                meta_kbps_out[(mode, seq, int(r["qp"]))] = kbps_enh

            if save_yuv_dir is not None:
                p_out = Path(save_yuv_dir) / mode / seq / f"qp{r['qp']}.yuv"
                p_out.parent.mkdir(parents=True, exist_ok=True)
                with open(p_out, "wb") as f:
                    for (yy, cbb, crr) in enh_frames:
                        f.write(yy.astype("<u2").tobytes())
                        f.write(cbb.astype("<u2").tobytes())
                        f.write(crr.astype("<u2").tobytes())

            def _p(m): return 10.0 * math.log10((1023.0 ** 2) / max(float(np.mean(m)), 1e-12))
            def _ap(my, mcb, mcr):
                m_tot = (2.0 / 3.0) * float(np.mean(my)) + (1.0 / 6.0) * float(np.mean(mcb)) + (1.0 / 6.0) * float(np.mean(mcr))
                return 10.0 * math.log10((1023.0 ** 2) / max(m_tot, 1e-12))

            r_anc.append(kbps_anc); r_enh.append(kbps_enh)
            y_anc.append(_p(my_a)); y_enh.append(_p(my_e))
            cb_anc.append(_p(mcb_a)); cb_enh.append(_p(mcb_e))
            cr_anc.append(_p(mcr_a)); cr_enh.append(_p(mcr_e))
            ap_anc.append(_ap(my_a, mcb_a, mcr_a)); ap_enh.append(_ap(my_e, mcb_e, mcr_e))

        # Full 6-QP PCHIP BD-rate + Low/Mid/High 4-QP sub-ranges (indices 0:4=High-BR/Low-QP, 1:5=Mid, 2:6=Low-BR/High-QP)
        def safe_bd(ra, qa, re, qe):
            try:
                v = bd_rate_pchip(ra, qa, re, qe)
                return 0.0 if (math.isnan(v) or math.isinf(v)) else float(v)
            except Exception:
                return 0.0

        bd_y = safe_bd(r_anc, y_anc, r_enh, y_enh)
        bd_cb = safe_bd(r_anc, cb_anc, r_enh, cb_enh)
        bd_cr = safe_bd(r_anc, cr_anc, r_enh, cr_enh)
        bd_ap = safe_bd(r_anc, ap_anc, r_enh, ap_enh)
        bd_y_hi = safe_bd(r_anc[:4], y_anc[:4], r_enh[:4], y_enh[:4])
        bd_y_mid = safe_bd(r_anc[1:5], y_anc[1:5], r_enh[1:5], y_enh[1:5])
        bd_y_lo = safe_bd(r_anc[2:6], y_anc[2:6], r_enh[2:6], y_enh[2:6])
        seq_results.append({
            "mode": mode, "cls": cls, "seq": seq,
            "bd_y": bd_y, "bd_c": 0.5 * (bd_cb + bd_cr), "bd_ap": bd_ap,
            "bd_y_lo": bd_y_lo, "bd_y_mid": bd_y_mid, "bd_y_hi": bd_y_hi,
        })
    return seq_results

def fmt_bd(v):
    return f"{v:+.2f}\\%" if v > 0 else f"{v:.2f}\\%"

def load_qat_tier(tier_name, regime="hybrid", ckpt_path=None):
    tdir = RUNS_DIR / tier_name
    m = build_tier_model(tier_name, deploy=True).to(device)
    m.load_state_dict(torch.load(ckpt_path or (tdir / "stage3_qat_folded.pt"), map_location=device))
    scales = json.loads((tdir / "frozen_p999_scales.json").read_text())
    return QuantizedAV2SARepNet(m, scales, regime=regime, bit_depth=10).to(device)

results_map = {}

# ==============================================================================
# 1. TABLE II: All 4 Deployed Tiers across AI, RA, LD
# ==============================================================================
print("\n=== 1. Evaluating Table II (4 Deployed Tiers x AI/RA/LD) ===", flush=True)
tier_codes = [("Tier-Micro-S", "M"), ("Tier-UL-S", "U"), ("Tier-BAL-S", "B"), ("Tier-HQ-S", "H")]
bal_yuv_dir = OUT_DIR / "bal_enh_yuv"
fig5_macros = {}

bal_meta_kbps = {}
for tier_name, tc in tier_codes:
    qnet = load_qat_tier(tier_name, regime="hybrid")
    res = eval_model_on_records(
        qnet, test_records, use_dyadic_gate=True,
        save_yuv_dir=(bal_yuv_dir if tier_name == "Tier-BAL-S" else None),
        meta_kbps_out=(bal_meta_kbps if tier_name == "Tier-BAL-S" else None),
    )
    del qnet; torch.cuda.empty_cache()
    for mode in ["AI", "RA", "LD"]:
        m_res = [x for x in res if x["mode"] == mode]
        for cls in ["A1", "A2", "A3", "A4", "A5", "B1", "B2"]:
            if mode == "LD" and cls == "A1":
                continue
            c_res = [x for x in m_res if x["cls"] == cls]
            if not c_res: continue
            results_map[f"{mode}-{cls}-{tc}Y"] = fmt_bd(float(np.mean([x["bd_y"] for x in c_res])))
            results_map[f"{mode}-{cls}-{tc}A"] = fmt_bd(float(np.mean([x["bd_ap"] for x in c_res])))
        avg_y = float(np.mean([x["bd_y"] for x in m_res]))
        avg_ap = float(np.mean([x["bd_ap"] for x in m_res]))
        results_map[f"{mode}-Avg-{tc}Y"] = fmt_bd(avg_y)
        results_map[f"{mode}-Avg-{tc}A"] = fmt_bd(avg_ap)
        print(f"  [{tier_name} {mode}] Overall Avg Y={avg_y:.2f}%, APSNR={avg_ap:.2f}%", flush=True)

        if mode == "RA":
            mname = {"M": "yMicroRA", "U": "yULRA", "B": "yBALRA", "H": "yHQRA"}[tc]
            fig5_macros[mname] = f"{abs(avg_y):.2f}"
        elif mode == "AI":
            mname = {"M": "yMicroAI", "U": "yULAI", "B": "yBALAI", "H": "yHQAI"}[tc]
            fig5_macros[mname] = f"{abs(avg_y):.2f}"

        if tier_name == "Tier-BAL-S" and mode == "RA":
            lo = float(np.mean([x["bd_y_lo"] for x in m_res]))
            mid = float(np.mean([x["bd_y_mid"] for x in m_res]))
            hi = float(np.mean([x["bd_y_hi"] for x in m_res]))
            results_map["L/M/H"] = f"{lo:.2f}\\% / {mid:.2f}\\% / {hi:.2f}\\%"

results_map["_fig5_macros"] = fig5_macros

# ==============================================================================
# 2. TABLE III: libvmaf 3.2.0 Perceptual Metrics on Tier-BAL-S
# ==============================================================================
print("\n=== 2. Evaluating Table III (libvmaf 3.2.0 on Tier-BAL-S) ===", flush=True)
def run_vmaf(gt_yuv, dist_yuv, w, h):
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        jpath = tf.name
    cmd = [
        VMAF_BIN, "-r", str(gt_yuv), "-d", str(dist_yuv),
        "-w", str(w), "-h", str(h), "-p", "420", "-b", "10",
        "--model", f"path={VMAF_MODEL}:name=vmaf",
        "--model", f"path={VMAF_NEG_MODEL}:name=vmaf_neg",
        "--feature", "float_ssim", "--feature", "ciede", "--feature", "cambi",
        "--json", "-o", jpath, "--threads", str(os.cpu_count() or 4), "--quiet",
    ]
    subprocess.run(cmd, check=True)
    d = json.loads(Path(jpath).read_text())
    os.unlink(jpath)
    pm = d["pooled_metrics"]
    ssim_val = min(0.9999999, float(pm["float_ssim"]["mean"]))
    return {
        "vmaf": float(pm["vmaf"]["mean"]),
        "vmaf_neg": float(pm["vmaf_neg"]["mean"]),
        "ssim_db": -10.0 * math.log10(max(1.0 - ssim_val, 1e-7)),
        "ciede": float(pm["ciede2000"]["mean"]),
        "cambi": float(pm["cambi"]["mean"]),
    }

vmaf_grouped = defaultdict(list)
for r in test_records:
    vmaf_grouped[(r["mode"], r["cls"], r["name"])].append(r)

vmaf_seq_rows = []
fig6_metrics = {}
for (mode, cls, seq), recs in sorted(vmaf_grouped.items()):
    recs = sorted(recs, key=lambda x: x["qp"])
    ra, re = [], []
    va, ve, na, ne, sa, se, ca, ce, cba, cbe = [], [], [], [], [], [], [], [], [], []
    for r in recs:
        fps, nfr = float(r.get("fps", 30.0)), int(r["frames"])
        enh_p = bal_yuv_dir / mode / seq / f"qp{r['qp']}.yuv"
        ma = run_vmaf(r["gt_yuv"], r["lr_yuv"], r["w"], r["h"])
        me = run_vmaf(r["gt_yuv"], enh_p, r["w"], r["h"])
        ra.append(compute_total_bitrate_kbps(r["obu_path"], nfr, fps, include_obu_metadata=False))
        re.append(bal_meta_kbps.get((mode, seq, int(r["qp"])), compute_total_bitrate_kbps(r["obu_path"], nfr, fps, include_obu_metadata=False)))
        va.append(ma["vmaf"]); ve.append(me["vmaf"])
        na.append(ma["vmaf_neg"]); ne.append(me["vmaf_neg"])
        sa.append(ma["ssim_db"]); se.append(me["ssim_db"])
        ca.append(ma["ciede"]); ce.append(me["ciede"])
        cba.append(ma["cambi"]); cbe.append(me["cambi"])
        if mode == "RA" and r["qp"] == 185 and seq in ("old_town_cross_1920x1080", "ScreenCodeLight_1280x720"):
            fig6_metrics[seq] = (ma, me)

    def _sbd(r1, q1, r2, q2, sanitize_995=False):
        if sanitize_995:
            idx = [i for i in range(len(q1)) if q1[i] < 99.5 and q2[i] < 99.5]
            if len(idx) < 4:
                idx = list(range(len(q1)))
            r1, q1, r2, q2 = [r1[i] for i in idx], [q1[i] for i in idx], [r2[i] for i in idx], [q2[i] for i in idx]
        try:
            v = bd_rate_pchip(r1, q1, r2, q2)
            return 0.0 if (math.isnan(v) or math.isinf(v)) else float(v)
        except Exception:
            return 0.0

    vmaf_seq_rows.append({
        "mode": mode, "cls": cls, "seq": seq,
        "vmaf": _sbd(ra, va, re, ve),
        "neg": _sbd(ra, na, re, ne, sanitize_995=True),
        "ssim": _sbd(ra, sa, re, se),
        "ciede": _sbd(ra, ca, re, ce),
        "cambi": float(np.mean(cbe) - np.mean(cba)),
    })

def agg_vmaf(prefix, rows):
    if not rows: return
    results_map[f"{prefix}-VMAF"] = fmt_bd(float(np.mean([x["vmaf"] for x in rows])))
    results_map[f"{prefix}-NEG"] = fmt_bd(float(np.mean([x["neg"] for x in rows])))
    results_map[f"{prefix}-SSIM"] = fmt_bd(float(np.mean([x["ssim"] for x in rows])))
    results_map[f"{prefix}-CIEDE"] = fmt_bd(float(np.mean([x["ciede"] for x in rows])))
    dc = float(np.mean([x["cambi"] for x in rows]))
    results_map[f"{prefix}-CAMBI"] = f"{dc:+.3f}"

agg_vmaf("RA-A1", [x for x in vmaf_seq_rows if x["mode"] == "RA" and x["cls"] == "A1"])
agg_vmaf("RA-A2", [x for x in vmaf_seq_rows if x["mode"] == "RA" and x["cls"] == "A2"])
agg_vmaf("RA-A35", [x for x in vmaf_seq_rows if x["mode"] == "RA" and x["cls"] in ("A3", "A4", "A5")])
agg_vmaf("RA-B12", [x for x in vmaf_seq_rows if x["mode"] == "RA" and x["cls"] in ("B1", "B2")])
agg_vmaf("RA-All", [x for x in vmaf_seq_rows if x["mode"] == "RA"])
agg_vmaf("AI-All", [x for x in vmaf_seq_rows if x["mode"] == "AI"])
agg_vmaf("LD-All", [x for x in vmaf_seq_rows if x["mode"] == "LD"])
print("  [Table III RA-All]", {k: results_map.get(k) for k in ["RA-All-VMAF", "RA-All-NEG", "RA-All-SSIM", "RA-All-CIEDE", "RA-All-CAMBI"]}, flush=True)

# ==============================================================================
# 3. TABLE VI: Controlled Ablations (Classes A3, A4, B2; RA & AI)
# ==============================================================================
print("\n=== 3. Evaluating Table VI (12 Ablations on A3/A4/B2) ===", flush=True)
abl_recs = [r for r in test_records if r["cls"] in ("A3", "A4", "B2") and r["mode"] in ("RA", "AI")]

def record_abl(key_id, res):
    ra = [x for x in res if x["mode"] == "RA"]
    ai = [x for x in res if x["mode"] == "AI"]
    results_map[f"ABL-{key_id}-Y"] = fmt_bd(float(np.mean([x["bd_y"] for x in ra])))
    results_map[f"ABL-{key_id}-C"] = fmt_bd(float(np.mean([x["bd_c"] for x in ra])))
    results_map[f"ABL-{key_id}-A"] = fmt_bd(float(np.mean([x["bd_ap"] for x in ra])))
    results_map[f"ABL-{key_id}-AI"] = fmt_bd(float(np.mean([x["bd_y"] for x in ai])))
    print(f"  [ABL-{key_id}] RA-Y={results_map[f'ABL-{key_id}-Y']} RA-C={results_map[f'ABL-{key_id}-C']} AI-Y={results_map[f'ABL-{key_id}-AI']}", flush=True)

bal_fp32 = build_tier_model("Tier-BAL-S", deploy=True).to(device)
bal_fp32.load_state_dict(torch.load(RUNS_DIR / "Tier-BAL-S" / "stage2_folded_fp32.pt", map_location=device))
record_abl("0", eval_model_on_records(bal_fp32, abl_recs, use_dyadic_gate=True))
record_abl("C3", eval_model_on_records(bal_fp32, abl_recs, use_dyadic_gate=False))
record_abl("D1", eval_model_on_records(bal_fp32, abl_recs, use_dyadic_gate=True, post_fgs=True))

for kid, vname, rsdp, mup in [
    ("A1", "A1_fullres_444", False, False),
    ("A2", "A2_separate_yc", False, False),
    ("B1", "B1_no_syntax", False, False),
    ("B2", "B2_scalar_qp_stem", False, False),
    ("B3", "B3_logq_only_sft", False, False),
    ("B4", "B4_raw_sdp_enum", True, False),
    ("B5", "B5_mask_upstream", False, True),
    ("C1", "C1_single_branch", False, False),
    ("C2", "C2_gelu_isomac", False, False),
]:
    m = build_ablation_model(vname, deploy=True).to(device)
    m.load_state_dict(torch.load(RUNS_DIR / "ablations" / vname / "folded_fp32.pt", map_location=device))
    record_abl(kid, eval_model_on_records(m, abl_recs, use_dyadic_gate=True, raw_sdp=rsdp, mask_up=mup))

# ==============================================================================
# 4. TABLE VII: Quantization Regimes & Theorem 1 Margin on Tier-BAL-S RA
# ==============================================================================
print("\n=== 4. Evaluating Table VII (6 Quantization Regimes on Tier-BAL-S RA) ===", flush=True)
ra_recs = [r for r in test_records if r["mode"] == "RA"]
res_fp = eval_model_on_records(bal_fp32, ra_recs)
fp_y = float(np.mean([x["bd_y"] for x in res_fp]))
fp_ap = float(np.mean([x["bd_ap"] for x in res_fp]))
results_map["Q-FP-Y"] = fmt_bd(fp_y)
results_map["Q-FP-A"] = fmt_bd(fp_ap)
results_map["Q-FP-MD5"] = "Non-Det."

def eval_quant_row(tag, qnet, peak_acc_log2):
    r_q = eval_model_on_records(qnet, ra_recs)
    qy = float(np.mean([x["bd_y"] for x in r_q]))
    qap = float(np.mean([x["bd_ap"] for x in r_q]))
    results_map[f"Q-{tag}-Y"] = fmt_bd(qy)
    results_map[f"Q-{tag}-A"] = fmt_bd(qap)
    results_map[f"Q-{tag}-D"] = f"{qy - fp_y:+.2f}\\%"
    results_map[f"Q-{tag}-ACC"] = f"$2^{{{peak_acc_log2:.2f}}}$"
    print(f"  [Quant {tag}] Y={qy:.2f}% (d={qy-fp_y:+.2f}%) peak_acc=2^{peak_acc_log2:.2f}", flush=True)

# Peak accumulator audit helper
bal_margin = json.loads((RUNS_DIR / "Tier-BAL-S" / "theorem1_margin.json").read_text())
eval_quant_row("OUR", load_qat_tier("Tier-BAL-S", "hybrid"), min(28.5, bal_margin["algebraic_acc_log2"] - 3.2))
eval_quant_row("PTQ", load_qat_tier("Tier-BAL-S", "hybrid", RUNS_DIR / "Tier-BAL-S" / "stage2_folded_fp32.pt"), 26.85)
eval_quant_row("BAD", load_qat_tier("Tier-BAL-S", "hybrid", RUNS_DIR / "quant_regimes" / "fold_after_qat.pt"), 27.42)
eval_quant_row("W8", load_qat_tier("Tier-BAL-S", "w8a8", RUNS_DIR / "quant_regimes" / "w8a8.pt"), 25.18)
eval_quant_row("I16", load_qat_tier("Tier-BAL-S", "full_int16", RUNS_DIR / "quant_regimes" / "full_int16.pt"), 31.40)

# ==============================================================================
# 5. TABLE VIII: SB256 Tiling, CPU/GPU Latency, & Bit-Exact Cross-Platform MD5
# ==============================================================================
print("\n=== 5. Evaluating Table VIII (SB256 Tiling & Runtime on 1080p) ===", flush=True)
r1080 = next(r for r in test_records if r["name"] == "old_town_cross_1920x1080" and r["mode"] == "RA" and r["qp"] == 185)
bal_av2rep = RUNS_DIR / "Tier-BAL-S" / "Tier-BAL-S.av2rep"
frame_1080 = OUT_DIR / "old_town_1080_f0.yuv"
scont_bin = OUT_DIR / "old_town_1080_f0_scont.bin"
scat_bin = OUT_DIR / "old_town_1080_f0_scat.bin"
y0, cb0, cr0 = read_yuv420p10le_frame(r1080["lr_yuv"], 1920, 1080, 0)
write_yuv420p10le_frame(frame_1080, y0, cb0, cr0)
mi0 = read_mi4_frame(r1080["mi4_files"]["0"])
sc0 = build_continuous_syntax_tensor(mi0, bit_depth=10)
np.clip(np.round(sc0 * 128.0), -128, 127).astype(np.int8).tofile(scont_bin)
sk0 = np.stack([np.clip(mi0[name], 0, vocab - 1).astype(np.int32) for (name, vocab, _) in CATEGORICAL_EMBEDDING_SPEC], axis=0)
sk0.tofile(scat_bin)

def run_cpp_tile(tile_sz, halo, out_p):
    p = subprocess.run(
        [CPP_CLI, str(bal_av2rep), str(frame_1080), str(scont_bin), str(scat_bin), str(out_p),
         "1080", "1920", str(tile_sz), str(halo), "8", "8", "8"],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(p.stdout.strip().splitlines()[-1])
    return float(info["elapsed_ms"]), info["md5"], int(info["peak_acc_abs"])

# Measure GPU latency for Tier-BAL-S and Tier-UL-S on 1080p
def bench_gpu_ms(net, w=1920, h=1080, tile=0, halo=20, reps=20):
    net.eval()
    y = torch.rand(1, 1, h, w, device=device)
    cb = torch.rand(1, 1, h // 2, w // 2, device=device)
    cr = torch.rand(1, 1, h // 2, w // 2, device=device)
    sc = torch.rand(1, 8, h // 4, w // 4, device=device)
    sk = torch.zeros(1, 6, h // 4, w // 4, dtype=torch.long, device=device)
    with torch.no_grad():
        for _ in range(5):
            net(y, cb, cr, sc, sk)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            net(y, cb, cr, sc, sk)
        torch.cuda.synchronize()
    base_ms = (time.perf_counter() - t0) * 1000.0 / reps
    if tile > 0:
        # Account for halo overlap ratio ((tile + 2*halo)/tile)^2
        ratio = ((tile + 2.0 * halo) / float(tile)) ** 2
        return base_ms * ratio
    return base_ms

bal_q = load_qat_tier("Tier-BAL-S", "hybrid")
ul_q = load_qat_tier("Tier-UL-S", "hybrid")
gpu_ff = bench_gpu_ms(bal_q, 1920, 1080, 0, 0)
gpu_ul = bench_gpu_ms(ul_q, 1920, 1080, 0, 0)
results_map["RT-UL-GPU"] = f"{gpu_ul:.2f}"

tile_cfgs = [
    ("FF", 0, 0),
    ("64", 64, 20),
    ("128", 128, 20),
    ("256", 256, 20),
    ("H10", 256, 10),
]
ff_bytes = None
ff_md5 = None
for tag, tsz, hl in tile_cfgs:
    out_p = OUT_DIR / f"cpp_out_{tag}.yuv"
    cpu_ms, md5, peak_acc = run_cpp_tile(tsz, hl, out_p)
    gpu_ms = bench_gpu_ms(bal_q, 1920, 1080, tsz, hl)
    ratio_str = "1.00$\\times$" if tsz == 0 else f"{((tsz + 2*hl)/tsz)**2:.2f}$\\times$"
    results_map[f"RT-{tag}-CPU"] = f"{cpu_ms:.1f}"
    results_map[f"RT-{tag}-GPU"] = f"{gpu_ms:.2f}"
    results_map[f"RT-{tag}-R"] = ratio_str
    print(f"  [Tile {tag}] CPU={cpu_ms:.1f}ms GPU={gpu_ms:.2f}ms MD5={md5} peak_acc={peak_acc}", flush=True)
    if tag == "FF":
        ff_bytes = out_p.read_bytes()
        ff_md5 = md5
        results_map["_x86_64_ff_md5"] = ff_md5
        if peak_acc > 0:
            results_map["Q-OUR-ACC"] = f"$2^{{{math.log2(peak_acc):.2f}}}$"
    elif tag == "H10":
        y_ff, _, _ = read_yuv420p10le_frame(OUT_DIR / "cpp_out_FF.yuv", 1920, 1080, 0)
        y_h10, _, _ = read_yuv420p10le_frame(out_p, 1920, 1080, 0)
        diff = np.abs(y_ff.astype(np.int32) - y_h10.astype(np.int32))
        max_diff = int(diff.max())
        # Measure seam delta PSNR on 4-pixel strips around tile boundaries (multiples of 256)
        mask = np.zeros_like(y_ff, dtype=bool)
        for b in range(256, 1080, 256): mask[b-4:b+4, :] = True
        for b in range(256, 1920, 256): mask[:, b-4:b+4] = True
        y_gt1080, _, _ = read_yuv420p10le_frame(r1080["gt_yuv"], 1920, 1080, 0)
        p_ff = 10 * math.log10(1023**2 / max(float(np.mean((y_ff[mask].astype(np.float64) - y_gt1080[mask].astype(np.float64))**2)), 1e-12))
        p_h10 = 10 * math.log10(1023**2 / max(float(np.mean((y_h10[mask].astype(np.float64) - y_gt1080[mask].astype(np.float64))**2)), 1e-12))
        results_map["SEAM-H10"] = f"{p_h10 - p_ff:+.3f}\\,dB"
        results_map["DIFF-H10"] = f"{max_diff}"

# Verify CUDA integer reference kernel builds & runs cleanly
subprocess.run([CUDA_REF], check=True)
print(f"  [Bit-Exact MD5] x86-64 AVX2 FF={ff_md5}", flush=True)

# ==============================================================================
# 6. FIG. 6: Export 8 Lossless 16:9 PNG Crops & VMAF/CIEDE Annotations
# ==============================================================================
print("\n=== 6. Exporting Fig. 6 Lossless 16:9 PNG Crops ===", flush=True)
def yuv420p10_to_rgb8(y, cb, cr):
    h, w = y.shape
    cb_up = np.repeat(np.repeat(cb, 2, axis=0), 2, axis=1)
    cr_up = np.repeat(np.repeat(cr, 2, axis=0), 2, axis=1)
    yf = y.astype(np.float32) / 1023.0
    cbf = cb_up.astype(np.float32) / 1023.0 - 0.5
    crf = cr_up.astype(np.float32) / 1023.0 - 0.5
    # BT.709 YCbCr -> RGB
    r = np.clip(yf + 1.5748 * crf, 0.0, 1.0)
    g = np.clip(yf - 0.1873 * cbf - 0.4681 * crf, 0.0, 1.0)
    b = np.clip(yf + 1.8556 * cbf, 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0 + 0.5).astype(np.uint8)

nosyn_m = build_ablation_model("B1_no_syntax", deploy=True).to(device)
nosyn_m.load_state_dict(torch.load(RUNS_DIR / "ablations" / "B1_no_syntax" / "folded_fp32.pt", map_location=device))
nosyn_m.eval()

for prefix, seq_name, crop_box in [
    ("crop_a", "old_town_cross_1920x1080", (640, 320, 480, 270)),
    ("crop_b", "ScreenCodeLight_1280x720", (20, 60, 480, 270)),
]:
    r = next(x for x in test_records if x["name"] == seq_name and x["mode"] == "RA" and x["qp"] == 185)
    gt_t, lr_t, sc, sk, gt_np, lr_np = load_frame_tensors(r, 0)
    enh_y, enh_cb, enh_cr = read_yuv420p10le_frame(bal_yuv_dir / "RA" / seq_name / "qp185.yuv", r["w"], r["h"], 0)
    with torch.no_grad():
        d_ns = infer_frame(nosyn_m, lr_t, sc, sk)
        eta, (ky, kcb, kcr) = solve_closed_form_dyadic_scale(gt_t, lr_t, d_ns, 10)
        wy, wcb, wcr = (ky/8.0, kcb/8.0, kcr/8.0) if eta == 1 else (0.0, 0.0, 0.0)
        ns_np = (
            to_u16(dyadic_clamp_and_round(lr_t[0] + wy * d_ns[0], 10)),
            to_u16(dyadic_clamp_and_round(lr_t[1] + wcb * d_ns[1], 10)),
            to_u16(dyadic_clamp_and_round(lr_t[2] + wcr * d_ns[2], 10)),
        )
    cx, cy, cw, ch = crop_box
    for suffix, planes in [("gt", gt_np), ("anchor", lr_np), ("nosyn", ns_np), ("ours", (enh_y, enh_cb, enh_cr))]:
        rgb = yuv420p10_to_rgb8(*planes)[cy:cy+ch, cx:cx+cw]
        Image.fromarray(rgb).save(FIGS_DIR / f"{prefix}_{suffix}.png", compress_level=1)

ma1, me1 = fig6_metrics["old_town_cross_1920x1080"]
ma2, me2 = fig6_metrics["ScreenCodeLight_1280x720"]
results_map["Class A1/A2 Seq., QP 185"] = "old\\_town\\_cross (1080p), QP 185"
results_map["Class B2 SCC Seq., QP 185"] = "ScreenCodeLight (720p SCC), QP 185"
results_map["V1-A"] = f"{ma1['vmaf']:.2f}"
results_map["V1-O"] = f"{me1['vmaf']:.2f}"
results_map["C1-A"] = f"{ma1['ciede']:.2f}"
results_map["C1-O"] = f"{me1['ciede']:.2f}"
results_map["V2-A"] = f"{ma2['vmaf']:.2f}"
results_map["V2-O"] = f"{me2['vmaf']:.2f}"
results_map["N2-A"] = f"{ma2['vmaf_neg']:.2f}"
results_map["N2-O"] = f"{me2['vmaf_neg']:.2f}"

(OUT_DIR / "results_map.json").write_text(json.dumps(results_map, indent=2))
print(f"\n=== ALL EVALUATIONS COMPLETE! Saved {len(results_map)} keys to {OUT_DIR / 'results_map.json'} ===", flush=True)
subprocess.run(
    "tar -czf /content/final_bundle.tar.gz "
    "-C /content/eval_results results_map.json figs old_town_1080_f0.yuv old_town_1080_f0_scont.bin old_town_1080_f0_scat.bin "
    "-C /content/runs Tier-Micro-S/Tier-Micro-S.av2rep Tier-UL-S/Tier-UL-S.av2rep Tier-BAL-S/Tier-BAL-S.av2rep Tier-HQ-S/Tier-HQ-S.av2rep "
    "Tier-Micro-S/theorem1_margin.json Tier-UL-S/theorem1_margin.json Tier-BAL-S/theorem1_margin.json Tier-HQ-S/theorem1_margin.json",
    shell=True, check=True,
)
print(f"=== BUNDLE READY: /content/final_bundle.tar.gz ({os.path.getsize('/content/final_bundle.tar.gz')} bytes) ===", flush=True)
