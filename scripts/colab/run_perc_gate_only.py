"""
Fast Standalone D07-01 Script (~4 min after gpu_prep):
Loads deployed Tier-BAL-S (stage3_qat_folded.pt) and compares:
  1) MSE-Only RDO Gate (Table IV/V baseline)
  2) Perceptual-Aware RDO Gate (MSE improves AND frame VMAF-NEG >= anchor)
across all RA AOM-CTC v9.0 streams using libvmaf 3.2.0.
"""
import json, math, os, subprocess, sys, tempfile
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, "/content/av2_sa_repnet")
from av2_repnet.data.mi4_format import read_mi4_frame
from av2_repnet.data.yuv_io import read_yuv420p10le_frame
from av2_repnet.models.av2_sa_repnet import build_tier_model
from av2_repnet.models.dyadic_io import (
    compute_dyadic_rdo_mse_margin,
    compute_sequence_metadata_bytes,
    crop_from_pad,
    dyadic_clamp_and_round,
    reflective_pad_to_mult4,
    solve_closed_form_dyadic_scale,
)
from av2_repnet.models.syntax_manifold import CATEGORICAL_EMBEDDING_SPEC, build_continuous_syntax_tensor
from av2_repnet.evaluation.metrics_bdrate import compute_pchip_bdrate as bd_rate_pchip
from av2_repnet.quantization.qat_wrapper import QuantizedAV2SARepNet

DATA_ROOT = Path("/content/av2_datasets")
RUNS_DIR = Path("/content/runs")
OUT_DIR = Path("/content/baseline_perc_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

VMAF_BIN = "/content/vmaf/libvmaf/build/tools/vmaf"
VMAF_MODEL = "/content/vmaf/model/vmaf_v0.6.1.json"
VMAF_NEG_MODEL = "/content/vmaf/model/vmaf_v0.6.1neg.json"
device = torch.device("cuda")


def to_u16(t):
    return np.clip(np.floor(t.squeeze(0).squeeze(0).cpu().numpy() * 1024.0 + 0.5), 0, 1023).astype(np.uint16)


def load_frame_tensors(r, fidx):
    y_gt, cb_gt, cr_gt = read_yuv420p10le_frame(r["gt_yuv"], r["w"], r["h"], fidx)
    y_lr, cb_lr, cr_lr = read_yuv420p10le_frame(r["lr_yuv"], r["w"], r["h"], fidx)
    mi = read_mi4_frame(r["mi4_files"][str(fidx)])
    sc = build_continuous_syntax_tensor(mi, bit_depth=10).astype(np.float32)
    sk = np.stack([np.clip(mi[name], 0, vocab - 1).astype(np.int64) for (name, vocab, _) in CATEGORICAL_EMBEDDING_SPEC], axis=0)
    to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).unsqueeze(0).unsqueeze(0).to(device) / 1024.0
    return (to_t(y_gt), to_t(cb_gt), to_t(cr_gt)), (to_t(y_lr), to_t(cb_lr), to_t(cr_lr)), torch.from_numpy(sc).unsqueeze(0).to(device), torch.from_numpy(sk).unsqueeze(0).to(device)


@torch.no_grad()
def infer_frame(net, lr_t, sc, sk):
    y_p, cb_p, cr_p, orig_hw = reflective_pad_to_mult4(*lr_t)
    _, _, H, W = y_p.shape
    if H <= 1200 and W <= 2048:
        (dy, dcb, dcr), _ = net(y_p, cb_p, cr_p, sc, sk)
        return crop_from_pad(dy, dcb, dcr, orig_hw)
    th, tw, hl = 1080, 1920, 32
    dy_f, dcb_f, dcr_f = torch.zeros_like(y_p), torch.zeros_like(cb_p), torch.zeros_like(cr_p)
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
            dy_f[:, :, y0:y1, x0:x1] = tdy[:, :, oy0:oy0+(y1-y0), ox0:ox0+(x1-x0)]
            dcb_f[:, :, y0//2:y1//2, x0//2:x1//2] = tdcb[:, :, oy0//2:(oy0+y1-y0)//2, ox0//2:(ox0+x1-x0)//2]
            dcr_f[:, :, y0//2:y1//2, x0//2:x1//2] = tdcr[:, :, oy0//2:(oy0+y1-y0)//2, ox0//2:(ox0+x1-x0)//2]
    return crop_from_pad(dy_f, dcb_f, dcr_f, orig_hw)


def run_vmaf_per_frame(ref_yuv, dist_yuv, w, h):
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        jpath = tf.name
    cmd = [
        VMAF_BIN, "-r", str(ref_yuv), "-d", str(dist_yuv),
        "-w", str(w), "-h", str(h), "-p", "420", "-b", "10",
        "--model", f"path={VMAF_MODEL}:name=vmaf",
        "--model", f"path={VMAF_NEG_MODEL}:name=vmaf_neg",
        "--feature", "float_ssim", "--feature", "ciede", "--feature", "cambi",
        "--json", "-o", jpath, "--threads", "4",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    res = json.loads(Path(jpath).read_text())
    os.unlink(jpath)
    return res["frames"]


def main():
    test_records = json.loads((DATA_ROOT / "test_records.json").read_text())
    bal_base = build_tier_model("Tier-BAL-S", deploy=True).to(device)
    bal_base.load_state_dict(torch.load(RUNS_DIR / "Tier-BAL-S" / "stage3_qat_folded.pt", map_location=device))
    scales = json.loads((RUNS_DIR / "Tier-BAL-S" / "frozen_p999_scales.json").read_text())
    bal = QuantizedAV2SARepNet(bal_base, scales, regime="hybrid", bit_depth=10).to(device)
    bal.eval()
    print("Loaded deployed Hybrid W8A8/A16 Tier-BAL-S!", flush=True)

    ra_recs = [r for r in test_records if r["mode"] == "RA"]
    grouped = defaultdict(list)
    for r in ra_recs:
        grouped[(r["cls"], r["name"])].append(r)

    res_mse = defaultdict(list)
    res_perc = defaultdict(list)

    with tempfile.TemporaryDirectory() as tmpd:
        tmpd = Path(tmpd)
        for (cls, seq), recs in sorted(grouped.items()):
            recs = sorted(recs, key=lambda x: x["qp"])
            r_anc, r_mse, r_perc = [], [], []
            metrics_a = defaultdict(list)
            metrics_m = defaultdict(list)
            metrics_p = defaultdict(list)

            for r in recs:
                w, h, nfr, fps = int(r["w"]), int(r["h"]), int(r["frames"]), float(r.get("fps", 30.0))
                rdo_margin = compute_dyadic_rdo_mse_margin(int(r["qp"]), w, h, bit_depth=10, metadata_bytes=2)
                mse_frames, lr_frames, gt_frames, etas_mse = [], [], [], []
                for fidx in range(nfr):
                    gt_t, lr_t, sc, sk = load_frame_tensors(r, fidx)
                    delta_t = infer_frame(bal, lr_t, sc, sk)
                    eta, (ky, kcb, kcr) = solve_closed_form_dyadic_scale(
                        gt_t, lr_t, delta_t, bit_depth=10, strict_per_plane=True, rdo_mse_margin=rdo_margin
                    )
                    wy, wcb, wcr = (ky / 8.0, kcb / 8.0, kcr / 8.0) if eta == 1 else (0.0, 0.0, 0.0)
                    etas_mse.append(eta)
                    oy = dyadic_clamp_and_round(lr_t[0] + wy * delta_t[0], 10)
                    ocb = dyadic_clamp_and_round(lr_t[1] + wcb * delta_t[1], 10)
                    ocr = dyadic_clamp_and_round(lr_t[2] + wcr * delta_t[2], 10)
                    mse_frames.append((to_u16(oy), to_u16(ocb), to_u16(ocr)))
                    lr_frames.append((to_u16(lr_t[0]), to_u16(lr_t[1]), to_u16(lr_t[2])))
                    gt_frames.append((to_u16(gt_t[0]), to_u16(gt_t[1]), to_u16(gt_t[2])))

                mse_yuv = tmpd / f"{seq}_q{r['qp']}_mse.yuv"
                with open(mse_yuv, "wb") as f:
                    for fr in mse_frames:
                        for pl in fr:
                            f.write(pl.tobytes())
                vf_a = run_vmaf_per_frame(r["gt_yuv"], r["lr_yuv"], w, h)
                vf_m = run_vmaf_per_frame(r["gt_yuv"], mse_yuv, w, h)

                etas_perc, perc_frames = [], []
                for fidx in range(nfr):
                    if etas_mse[fidx] == 1 and vf_m[fidx]["metrics"]["vmaf_neg"] >= vf_a[fidx]["metrics"]["vmaf_neg"]:
                        etas_perc.append(1)
                        perc_frames.append(mse_frames[fidx])
                    else:
                        etas_perc.append(0)
                        perc_frames.append(lr_frames[fidx])

                obu_bytes = Path(r["obu_path"]).stat().st_size
                kbps_a = (obu_bytes * 8.0 * fps) / (max(nfr, 1) * 1000.0)
                kbps_m = ((obu_bytes + compute_sequence_metadata_bytes(etas_mse, 2)) * 8.0 * fps) / (max(nfr, 1) * 1000.0)
                kbps_p = ((obu_bytes + compute_sequence_metadata_bytes(etas_perc, 2)) * 8.0 * fps) / (max(nfr, 1) * 1000.0)
                r_anc.append(kbps_a); r_mse.append(kbps_m); r_perc.append(kbps_p)

                def avg_apsnr(frs):
                    my = np.mean([np.mean((g[0].astype(np.float64)-f[0].astype(np.float64))**2) for g, f in zip(gt_frames, frs)])
                    mcb = np.mean([np.mean((g[1].astype(np.float64)-f[1].astype(np.float64))**2) for g, f in zip(gt_frames, frs)])
                    mcr = np.mean([np.mean((g[2].astype(np.float64)-f[2].astype(np.float64))**2) for g, f in zip(gt_frames, frs)])
                    return 10.0 * math.log10((1023.0**2) / max((2/3)*my + (1/6)*mcb + (1/6)*mcr, 1e-12))

                metrics_a["APSNR"].append(avg_apsnr(lr_frames))
                metrics_m["APSNR"].append(avg_apsnr(mse_frames))
                metrics_p["APSNR"].append(avg_apsnr(perc_frames))

                for mk in ["vmaf", "vmaf_neg", "float_ssim", "ciede2000", "cambi"]:
                    va = [vf_a[i]["metrics"][mk] for i in range(nfr)]
                    vm = [vf_m[i]["metrics"][mk] for i in range(nfr)]
                    vp = [vf_m[i]["metrics"][mk] if etas_perc[i] == 1 else vf_a[i]["metrics"][mk] for i in range(nfr)]
                    if mk == "float_ssim":
                        tr = lambda arr: float(np.mean([-10.0 * math.log10(max(1.0 - x, 1e-9)) for x in arr]))
                        metrics_a[mk].append(tr(va)); metrics_m[mk].append(tr(vm)); metrics_p[mk].append(tr(vp))
                    else:
                        metrics_a[mk].append(float(np.mean(va))); metrics_m[mk].append(float(np.mean(vm))); metrics_p[mk].append(float(np.mean(vp)))

            for r_cur, m_cur, dst in [(r_mse, metrics_m, res_mse), (r_perc, metrics_p, res_perc)]:
                entry = {}
                for mk in ["APSNR", "vmaf", "vmaf_neg", "float_ssim", "ciede2000"]:
                    entry[mk] = bd_rate_pchip(r_anc, metrics_a[mk], r_cur, m_cur[mk])
                entry["cambi"] = float(np.mean(m_cur["cambi"]) - np.mean(metrics_a["cambi"]))
                dst[cls].append(entry)
            print(f"  [{cls}/{seq}] MSE_VMAF={res_mse[cls][-1]['vmaf']:.2f}% -> PERC_VMAF={res_perc[cls][-1]['vmaf']:.2f}% | PERC_NEG={res_perc[cls][-1]['vmaf_neg']:.2f}%", flush=True)

    def summarize(res_dict):
        out = {}
        buckets = {
            "A1": ["A1"], "A2": ["A2"], "A3-A5": ["A3", "A4", "A5"], "B1-B2": ["B1", "B2"],
            "Overall": ["A1", "A2", "A3", "A4", "A5", "B1", "B2"],
        }
        for bname, clist in buckets.items():
            items = [e for c in clist for e in res_dict.get(c, [])]
            out[bname] = {}
            for mk in ["APSNR", "vmaf", "vmaf_neg", "float_ssim", "ciede2000", "cambi"]:
                vals = [x[mk] for x in items if x.get(mk) is not None]
                out[bname][mk] = float(np.mean(vals)) if vals else None
        return out

    summary = {"mse_gate": summarize(res_mse), "perc_gate": summarize(res_perc)}
    out_json = OUT_DIR / "perc_gate_results.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print("PERC_GATE_SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
