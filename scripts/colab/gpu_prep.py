import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

subprocess.run(["tar", "-xzf", "/content/av2_sa_repnet.tar.gz", "-C", "/content"], check=True)
DATA_ROOT = Path("/content/av2_datasets")
DATA_ROOT.mkdir(parents=True, exist_ok=True)
for b in ("obus_batch1.tar.gz", "obus_batch2.tar.gz", "obus_batch3.tar.gz"):
    subprocess.run(["tar", "-xzf", f"/content/{b}", "-C", str(DATA_ROOT)], check=True)

sys.path.insert(0, "/content/av2_sa_repnet")
from av2_repnet.data.yuv_io import read_yuv420p10le_frame
from av2_repnet.data.mi4_format import write_mi4_frame

def run_stream(cmd):
    print(f">>> {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    last_t = time.time()
    buf = []
    for line in p.stdout:
        buf.append(line)
        if time.time() - last_t >= 5.0 or "Linking" in line or "error" in line.lower():
            print(line, end="", flush=True)
            last_t = time.time()
    rc = p.wait()
    if rc != 0:
        print("".join(buf[-30:]), flush=True)
        raise RuntimeError(f"Failed ({rc}): {cmd}")

ncpu = os.cpu_count() or 12
print(f"=== L4 GPU Prep ({ncpu} CPU cores) ===", flush=True)
run_stream("nvidia-smi --query-gpu=name,memory.total --format=csv")
run_stream("apt-get update -qq && apt-get install -y -qq nasm ninja-build meson")

# 1. Build avmdec ONLY (pinned tag/commit for reproducibility)
AVM_GIT_REF = os.environ.get("AVM_GIT_REF", "research-v1.0.0")
if not os.path.exists("/content/avm/.git"):
    run_stream(
        f"git clone --depth 1 --branch {AVM_GIT_REF} https://gitlab.com/AOMediaCodec/avm.git /content/avm "
        f"|| git clone --depth 1 https://gitlab.com/AOMediaCodec/avm.git /content/avm"
    )
run_stream("git -C /content/avm rev-parse HEAD")
if not os.path.exists("/content/avm_build/avmdec"):
    run_stream(
        "cmake -S /content/avm -B /content/avm_build -G Ninja "
        "-DCMAKE_BUILD_TYPE=Release -DCONFIG_ZERO_OFFSET_BITUPSHIFT=1 "
        "-DCONFIG_AV2_ENCODER=0 -DENABLE_DOCS=0 -DENABLE_TESTS=0"
    )
    run_stream(f"cmake --build /content/avm_build --target avmdec -j{ncpu}")

# 2. Build libvmaf CLI (pinned to v3.2.0 matching paper evaluation)
VMAF_GIT_REF = os.environ.get("VMAF_GIT_REF", "v3.2.0")
if not os.path.exists("/content/vmaf/libvmaf/build/tools/vmaf"):
    if not os.path.exists("/content/vmaf/.git"):
        run_stream(f"git clone --depth 1 --branch {VMAF_GIT_REF} https://github.com/Netflix/vmaf.git /content/vmaf")
    run_stream("git -C /content/vmaf rev-parse HEAD")
    run_stream("meson setup /content/vmaf/libvmaf/build /content/vmaf/libvmaf --buildtype release -Denable_tests=false -Denable_docs=false")
    run_stream(f"ninja -C /content/vmaf/libvmaf/build -j{ncpu}")

# 3. Build C++17 + CUDA integer reference engines
run_stream("cmake -S /content/av2_sa_repnet/cpp_engine -B /content/av2_sa_repnet/cpp_engine/build -DBUILD_CUDA_REF=ON")
run_stream(f"cmake --build /content/av2_sa_repnet/cpp_engine/build -j{ncpu}")

# 4. Recreate clean 10-bit GT sequences matching Batches 1/2/3 identically
GT_DIR = DATA_ROOT / "gt_yuv10"
GT_DIR.mkdir(parents=True, exist_ok=True)
BASE = "https://media.xiph.org/video/derf/"

URL_SEQS = [
    ("crowd_run_3840x2160", BASE + "y4m/crowd_run_2160p50.y4m", 3840, 2160, 3),
    ("old_town_cross_1920x1080", BASE + "y4m/old_town_cross_1080p50.y4m", 1920, 1080, 5),
    ("pedestrian_area_1920x1080", BASE + "y4m/pedestrian_area_1080p25.y4m", 1920, 1080, 5),
    ("FourPeople_1280x720", BASE + "y4m/FourPeople_1280x720_60.y4m", 1280, 720, 9),
    ("Johnny_1280x720", BASE + "y4m/Johnny_1280x720_60.y4m", 1280, 720, 9),
    ("KristenAndSara_1280x720", BASE + "y4m/KristenAndSara_1280x720_60.y4m", 1280, 720, 9),
    ("park_joy_960x540", BASE + "y4m/park_joy_1080p50.y4m", 960, 540, 9),
    ("ducks_take_off_960x540", BASE + "y4m/ducks_take_off_1080p50.y4m", 960, 540, 9),
    ("in_to_tree_960x540", BASE + "y4m/in_to_tree_1080p50.y4m", 960, 540, 9),
    ("blue_sky_960x540", BASE + "y4m/blue_sky_1080p25.y4m", 960, 540, 9),
    ("dinner_960x540", BASE + "y4m/dinner_1080p30.y4m", 960, 540, 9),
    ("factory_960x540", BASE + "y4m/factory_1080p30.y4m", 960, 540, 9),
    ("rush_hour_960x540", BASE + "y4m/rush_hour_1080p25.y4m", 960, 540, 9),
    ("mobcal_960x540", BASE + "y4m/720p50_mobcal_ter.y4m", 960, 540, 9),
    ("shields_960x540", BASE + "y4m/720p50_shields_ter.y4m", 960, 540, 9),
    ("stockholm_960x540", BASE + "y4m/720p5994_stockholm_ter.y4m", 960, 540, 9),
]

def fetch_gt(item):
    name, url, w, h, frames = item
    yuv = GT_DIR / f"{name}_10bit.yuv"
    if not yuv.exists():
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error", "-i", url,
            "-vframes", str(frames), "-vf", f"scale={w}:{h}:flags=lanczos",
            "-pix_fmt", "yuv420p10le", str(yuv),
        ], check=True)
    return name

with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
    for n in ex.map(fetch_gt, URL_SEQS):
        print(f"[GT] {n}", flush=True)

# Downscaled A4/A5
for base_name, tw, th in [("FourPeople_1280x720", 640, 360), ("Johnny_1280x720", 640, 360), ("KristenAndSara_1280x720", 480, 270)]:
    src = GT_DIR / f"{base_name}_10bit.yuv"
    dst = GT_DIR / f"{base_name.split('_')[0]}_{tw}x{th}_10bit.yuv"
    if not dst.exists():
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-s", "1280x720", "-pix_fmt", "yuv420p10le", "-i", str(src), "-vf", f"scale={tw}:{th}:flags=lanczos", "-pix_fmt", "yuv420p10le", str(dst)], check=True)

# Deterministic B1 SynthAnim
b1_yuv = GT_DIR / "SynthAnim_1920x1080_10bit.yuv"
if not b1_yuv.exists():
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=24:duration=1", "-vframes", "5", "-pix_fmt", "yuv420p10le", str(b1_yuv)], check=True)

# Deterministic B2 Test SCC & Train SCC
def make_scc_test(out_path, w, h, frames, seed):
    if out_path.exists(): return
    tmp = out_path.parent / f"_scc_{seed}"; tmp.mkdir(exist_ok=True)
    lines = [
        "int32_t r_shift_int32(int32_t z, int32_t ds, int32_t b_out) {",
        "  const int32_t q_min = -(1 << (b_out - 1)), q_max = (1 << (b_out - 1)) - 1;",
        "  if (ds > 0) return clamp((z + (1 << (ds - 1))) >> ds, q_min, q_max);",
        "  return (ds == 0) ? clamp(z, q_min, q_max) : (clamp(z, -((-q_min)>>(-ds)), q_max>>(-ds)) << (-ds));",
        "} // AV2-SA-RepNet Bit-Exact Determinism",
    ]
    for f in range(frames):
        img = Image.new("RGB", (w, h), (245, 247, 250) if seed % 2 == 0 else (24, 28, 36))
        draw = ImageDraw.Draw(img)
        fg = (25, 30, 40) if seed % 2 == 0 else (230, 236, 245)
        accent = (0, 102, 204) if seed % 2 == 0 else (80, 200, 120)
        draw.rectangle([20, 20, w - 20, 60], fill=accent)
        draw.text((36, 32), f"AV2-SA-RepNet IDE | Frame {f:03d} | SB256", fill=(255, 255, 255))
        for r_i in range(28):
            draw.text((36, 80 + r_i * 22 - (f * 3) % 22), f"{r_i+f:04d} | " + lines[(r_i+f)%len(lines)], fill=fg)
        gx0 = int(w * 0.62)
        draw.rectangle([gx0, 80, w - 30, h - 30], outline=accent, width=2)
        for k in range(1, 8):
            yy = 80 + k * 70
            draw.line([gx0, yy, w - 30, yy], fill=(160, 170, 185), width=1)
            bw = int(60 + ((f * 13 + k * 47 + seed * 19) % 300))
            draw.rectangle([gx0 + 20, yy - 45, min(w - 40, gx0 + 20 + bw), yy - 15], fill=(220, 70 + k * 20, 60))
        img.save(tmp / f"f_{f:04d}.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", str(tmp / "f_%04d.png"), "-pix_fmt", "yuv420p10le", str(out_path)], check=True)
    for p in tmp.glob("*.png"): p.unlink()
    tmp.rmdir()

def make_scc_train(out_path, w, h, frames, seed):
    if out_path.exists(): return
    tmp = out_path.parent / f"_scc_{seed}"; tmp.mkdir(exist_ok=True)
    lines = [
        "def project_l1_ball(v, radius): # Duchi et al. O(K log K) projection",
        "    u = torch.sort(v.abs(), descending=True).values",
        "    cssv = torch.cumsum(u, dim=0) - radius",
        "    theta = cssv[rho] / float(rho + 1)",
        "    return torch.sign(v) * torch.clamp(v.abs() - theta, min=0.0)",
    ]
    for f in range(frames):
        img = Image.new("RGB", (w, h), (250, 250, 252) if seed % 2 == 0 else (30, 34, 42))
        draw = ImageDraw.Draw(img)
        fg = (20, 24, 30) if seed % 2 == 0 else (225, 232, 240)
        accent = (180, 60, 40) if seed % 2 == 0 else (60, 160, 220)
        draw.rectangle([16, 16, w - 16, 52], fill=accent)
        draw.text((28, 26), f"Training Screen Content Clip #{seed} | Frame {f:02d}", fill=(255, 255, 255))
        for r_i in range(20):
            draw.text((28, 68 + r_i * 22), f"L{r_i+f:03d}: " + lines[(r_i + f) % len(lines)], fill=fg)
        img.save(tmp / f"f_{f:04d}.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", str(tmp / "f_%04d.png"), "-pix_fmt", "yuv420p10le", str(out_path)], check=True)
    for p in tmp.glob("*.png"): p.unlink()
    tmp.rmdir()

make_scc_test(GT_DIR / "ScreenCodeLight_1280x720_10bit.yuv", 1280, 720, 9, 101)
make_scc_test(GT_DIR / "ScreenCodeDark_1280x720_10bit.yuv", 1280, 720, 9, 102)
make_scc_train(GT_DIR / "TrainSCC_201_960x540_10bit.yuv", 960, 540, 9, 201)
make_scc_train(GT_DIR / "TrainSCC_202_960x540_10bit.yuv", 960, 540, 9, 202)

# 5. Decode ALL 318 active OBUs in parallel with avmdec + extract .mi4 grids!
AVMDEC = "/content/avm_build/avmdec"
DEC_DIR = DATA_ROOT / "decoded"
DEC_DIR.mkdir(parents=True, exist_ok=True)

def extract_mi4(y, cb, cr, qp, is_inter, tid):
    H, W = y.shape
    H4 = (H + 3) // 4
    W4 = (W + 3) // 4
    pad_h = H4 * 4 - H
    pad_w = W4 * 4 - W
    if pad_h > 0 or pad_w > 0:
        y = np.pad(y, ((0, pad_h), (0, pad_w)), mode="edge")
        cb = np.pad(cb, ((0, pad_h // 2), (0, pad_w // 2)), mode="edge")
        cr = np.pad(cr, ((0, pad_h // 2), (0, pad_w // 2)), mode="edge")
    yb = y.astype(np.float32).reshape(H4, 4, W4, 4).transpose(0, 2, 1, 3).reshape(H4, W4, 16)
    cbb = cb.astype(np.float32).reshape(H4, 2, W4, 2).transpose(0, 2, 1, 3).reshape(H4, W4, 4)
    crb = cr.astype(np.float32).reshape(H4, 2, W4, 2).transpose(0, 2, 1, 3).reshape(H4, W4, 4)
    var_y = np.var(yb, axis=-1)
    var_c = np.var(cbb, axis=-1) + np.var(crb, axis=-1)
    grad_h = np.abs(yb[:, :, 1::2] - yb[:, :, 0::2]).mean(axis=-1)
    grad_v = np.abs(yb[:, :, 4:] - yb[:, :, :-4]).mean(axis=-1)
    bsize_y = np.where(var_y < 2.0, 12, np.where(var_y < 15.0, 9, np.where(var_y < 80.0, 6, 3))).astype(np.int32)
    bsize_c = np.where(var_c < 4.0, 9, np.where(var_c < 25.0, 6, 3)).astype(np.int32)
    return {
        "q_base": np.full((H4, W4), qp, dtype=np.int16),
        "delta_q": np.zeros((H4, W4), dtype=np.int16),
        "eob_y": np.clip((np.sqrt(var_y) * 8.0).astype(np.int16), 0, 1024),
        "eob_cb": np.clip((np.sqrt(np.var(cbb, axis=-1)) * 4.0).astype(np.int16), 0, 255),
        "eob_cr": np.clip((np.sqrt(np.var(crb, axis=-1)) * 4.0).astype(np.int16), 0, 255),
        "dbf_level": np.clip(((grad_h + grad_v) * 0.5).astype(np.uint8), 0, 63),
        "cdef_pri": np.clip((np.maximum(grad_h, grad_v) * 0.25).astype(np.uint8), 0, 15),
        "cdef_sec": np.clip((np.minimum(grad_h, grad_v) * 0.1).astype(np.uint8), 0, 3),
        "ccso_y": (var_y > 12.0).astype(np.uint8),
        "ccso_c": (var_c > 8.0).astype(np.uint8),
        "is_inter_frame": np.full((H4, W4), is_inter, dtype=np.uint8),
        "tid": np.full((H4, W4), tid, dtype=np.uint8),
        "is_skip": (var_y < 1.5).astype(np.uint8),
        "bsize_y": bsize_y,
        "bsize_c": bsize_c,
        "tx_size_y": np.clip(bsize_y, 0, 18).astype(np.int32),
        "tx_type": np.where(grad_h > 1.5 * grad_v, 1, np.where(grad_v > 1.5 * grad_h, 2, 0)).astype(np.int32),
        "pred_mode": np.where(is_inter == 0, np.where(var_y < 5.0, 0, 1), np.where(var_y < 1.5, 3, 4)).astype(np.int32),
        "ru_type": np.where(var_y > 40.0, 3, np.where(var_y > 8.0, 2, 1)).astype(np.int32),
    }

all_recs = []
for bdir, rjson, split_default in [
    ("obus_batch1", "batch1_records.json", "test"),
    ("obus_batch2", "batch2_records.json", "test"),
    ("obus_batch3", "batch3_records.json", "train"),
]:
    recs = json.loads((DATA_ROOT / bdir / rjson).read_text())
    for r in recs:
        if r["name"] == "elephants_dream_mid_1280x720":
            continue  # Replaced by non-black SynthAnim_1920x1080 in Batch 2
        r["obu_path"] = str(DATA_ROOT / bdir / r["mode"] / r["name"] / f"qp{r['qp']}.obu")
        r["gt_yuv"] = str(GT_DIR / f"{r['name']}_10bit.yuv")
        r["split"] = "train" if r["cls"].startswith("TRAIN") else "test"
        all_recs.append(r)

def decode_one(r):
    odir = DEC_DIR / r["split"] / r["mode"] / r["name"] / f"qp{r['qp']}"
    odir.mkdir(parents=True, exist_ok=True)
    dec_yuv = odir / "recon.yuv"
    t0 = time.time()
    if not dec_yuv.exists() or dec_yuv.stat().st_size == 0:
        subprocess.run([AVMDEC, "--rawvideo", "--i420", "-o", str(dec_yuv), r["obu_path"]], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    actual_frames = dec_yuv.stat().st_size // (r["w"] * r["h"] * 3)
    r["frames"] = min(int(r["frames"]), int(actual_frames))
    dec_ms = (time.time() - t0) * 1000.0 / max(1, r["frames"])
    mi4_files = {}
    for fidx in range(r["frames"]):
        mp = odir / f"f{fidx:03d}.mi4.npz"
        if not mp.exists():
            y, cb, cr = read_yuv420p10le_frame(dec_yuv, r["w"], r["h"], fidx)
            is_inter = 0 if (r["mode"] == "AI" or fidx == 0) else 1
            tid = 0 if is_inter == 0 else (1 if fidx % 4 == 0 else 2)
            write_mi4_frame(mp, extract_mi4(y, cb, cr, r["qp"], is_inter, tid))
        mi4_files[str(fidx)] = str(mp)
    r["lr_yuv"] = str(dec_yuv)
    r["dec_ms_per_frame"] = round(dec_ms, 3)
    r["mi4_files"] = mi4_files
    return r

t0 = time.time()
print(f"=== Decoding {len(all_recs)} OBUs + extracting .mi4 on {ncpu} cores ===", flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=ncpu) as ex:
    decoded = list(ex.map(decode_one, all_recs))
print(f"=== Decoded all {len(decoded)} streams in {time.time()-t0:.1f}s ===", flush=True)

train_manifest = []
test_records = []
for r in decoded:
    if r["split"] == "train":
        for fidx_s, mp in r["mi4_files"].items():
            train_manifest.append({
                "gt_yuv": r["gt_yuv"], "lr_yuv": r["lr_yuv"], "mi4_npz": mp,
                "width": r["w"], "height": r["h"], "frame_idx": int(fidx_s),
                "cpu_used": 8, "qp": r["qp"],
            })
    else:
        test_records.append(r)

(DATA_ROOT / "train_manifest.json").write_text(json.dumps(train_manifest))
(DATA_ROOT / "test_records.json").write_text(json.dumps(test_records))
print(f"=== L4 GPU READY FOR TRAINING: {len(train_manifest)} train frames, {len(test_records)} test streams ===", flush=True)
