#!/usr/bin/env python3
"""
Prepare full-scale BVI-DVC (200 natural 10-bit 4:2:0) + ScreenContent-20 training corpus
with AVM v1.0.0 encoding (AI + RA, 6 QPs, cpu-used=4 + cpu-used=0 mix) and 4x4 MI syntax extraction.

Enforces strict zero-overlap verification against AOM-CTC v9.0 test sequence names.

Usage:
    python3 av2_sa_repnet/scripts/prepare_bvidvc_corpus.py \
        --bvidvc-dir /path/to/BVI-DVC_yuv10 \
        --scc-dir /path/to/ScreenContent20_yuv10 \
        --avmenc /path/to/avmenc \
        --avmdec /path/to/avmdec \
        --out-dir ./datasets_tcsvt_full \
        --workers 12
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Official AOM-CTC v9.0 + local benchmark sequence stems that MUST NEVER enter training
FORBIDDEN_TEST_STEMS = {
    "crowd_run", "old_town_cross", "park_joy", "ducks_take_off", "fourpeople",
    "johnny", "kristenandsara", "akiyo", "coastguard", "container", "hall_monitor",
    "news", "foreman", "mobile", "screencodelight", "syntheticchecker",
    "tango2", "foodmarket4", "campfires", "daylightroad2", "marketplaced",
    "ritualdance", "cactus", "basketballdrive", "bqterrace", "slideediting",
    "slideshows", "chinaspeed", "desktop", "console", "flyinggraphics",
}

AI_QPS = [85, 110, 135, 160, 185, 210]
RA_QPS = [110, 135, 160, 185, 210, 235]


def parse_yuv_geometry(path: Path) -> Tuple[int, int, int]:
    """Infer (width, height, fps) from standard BVI-DVC / Xiph filename conventions."""
    name = path.stem
    m = re.search(r"(\d{3,4})x(\d{3,4})", name)
    if not m:
        raise ValueError(f"Cannot infer WxH from filename: {path.name} (expected ..._WxH_...yuv)")
    w, h = int(m.group(1)), int(m.group(2))
    mf = re.search(r"_(\d{2,3})fps", name, re.IGNORECASE)
    fps = int(mf.group(1)) if mf else 30
    return w, h, fps


def is_forbidden_test_clip(path: Path) -> bool:
    low = path.stem.lower()
    return any(stem in low for stem in FORBIDDEN_TEST_STEMS)


def encode_and_extract_job(job: Dict) -> List[Dict]:
    """Encode one clip with AVM v1.0.0 and decode + extract .mi4 syntax files."""
    gt_yuv = Path(job["gt_yuv"])
    out_root = Path(job["out_root"])
    mode = job["mode"]
    qp = int(job["qp"])
    cpu_used = int(job["cpu_used"])
    w, h, fps = int(job["w"]), int(job["h"]), int(job["fps"])
    n_frames = int(job["frames"])
    clip_id = f"{gt_yuv.stem}_{mode}_qp{qp}_cpu{cpu_used}"

    obu_path = out_root / "obus" / f"{clip_id}.obu"
    lr_yuv = out_root / "decoded" / f"{clip_id}.yuv"
    mi4_dir = out_root / "mi4" / clip_id
    obu_path.parent.mkdir(parents=True, exist_ok=True)
    lr_yuv.parent.mkdir(parents=True, exist_ok=True)
    mi4_dir.mkdir(parents=True, exist_ok=True)

    if not obu_path.exists():
        cmd = [
            job["avmenc"],
            f"--width={w}", f"--height={h}",
            f"--fps={fps}/1",
            "--input-bit-depth=10", "--bit-depth=10",
            "--i420", "--passes=1", "--end-usage=q",
            f"--qp={qp}", f"--cpu-used={cpu_used}",
            f"--limit={n_frames}",
            "--use-fixed-qp-offsets=1", "--deltaq-mode=0",
            "--obu", "--threads=2", "--row-mt=0",
        ]
        if mode == "AI":
            cmd += ["--kf-min-dist=0", "--kf-max-dist=0"]
        else:
            cmd += [
                "--lag-in-frames=19", "--auto-alt-ref=1",
                "--min-gf-interval=16", "--max-gf-interval=16",
                "--gf-min-pyr-height=4", "--kf-min-dist=33",
            ]
        if job["is_scc"]:
            cmd += ["--tune-content=screen", "--enable-intrabc-ext=1"]
        cmd += ["-o", str(obu_path), str(gt_yuv)]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if not lr_yuv.exists():
        env = dict(**{"AV2_MI4_DUMP_DIR": str(mi4_dir)})
        import os
        full_env = os.environ.copy()
        full_env.update(env)
        subprocess.run(
            [job["avmdec"], "--rawvideo", "-o", str(lr_yuv), str(obu_path)],
            check=True, env=full_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    entries = []
    for fidx in range(n_frames):
        mi4_npz = mi4_dir / f"frame_{fidx:04d}.npz"
        if mi4_npz.exists():
            entries.append({
                "gt_yuv": str(gt_yuv),
                "lr_yuv": str(lr_yuv),
                "mi4_npz": str(mi4_npz),
                "width": w,
                "height": h,
                "frame_idx": fidx,
                "mode": mode,
                "qp": qp,
                "cpu_used": cpu_used,
                "is_scc": bool(job["is_scc"]),
            })
    return entries


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bvidvc-dir", type=Path, required=True, help="Directory of 10-bit 4:2:0 natural YUV clips (BVI-DVC)")
    ap.add_argument("--scc-dir", type=Path, default=None, help="Optional directory of 10-bit 4:2:0 screen-content YUV clips")
    ap.add_argument("--avmenc", type=str, required=True)
    ap.add_argument("--avmdec", type=str, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--frames-per-clip", type=int, default=16)
    ap.add_argument("--cpu0-fraction", type=float, default=0.15, help="Fraction of clips also encoded at cpu-used=0")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    clips: List[Tuple[Path, bool]] = []
    for p in sorted(args.bvidvc_dir.rglob("*.yuv")):
        if is_forbidden_test_clip(p):
            print(f"[SKIP-OVERLAP] Excluded AOM-CTC test clip: {p.name}")
            continue
        clips.append((p, False))
    if args.scc_dir and args.scc_dir.exists():
        for p in sorted(args.scc_dir.rglob("*.yuv")):
            if is_forbidden_test_clip(p):
                print(f"[SKIP-OVERLAP] Excluded AOM-CTC SCC test clip: {p.name}")
                continue
            clips.append((p, True))

    print(f"[Corpus] Found {len(clips)} clean training clips (zero overlap with AOM-CTC v9.0)")
    if not clips:
        sys.exit("No valid .yuv clips found.")

    jobs = []
    n_cpu0 = max(1, int(len(clips) * args.cpu0_fraction))
    for idx, (clip_path, is_scc) in enumerate(clips):
        w, h, fps = parse_yuv_geometry(clip_path)
        for mode, qps in [("RA", RA_QPS), ("AI", AI_QPS)]:
            for qp in qps:
                jobs.append({
                    "gt_yuv": str(clip_path), "out_root": str(args.out_dir),
                    "avmenc": args.avmenc, "avmdec": args.avmdec,
                    "mode": mode, "qp": qp, "cpu_used": 4,
                    "w": w, "h": h, "fps": fps,
                    "frames": args.frames_per_clip, "is_scc": is_scc,
                })
                if idx < n_cpu0:
                    jobs.append({
                        "gt_yuv": str(clip_path), "out_root": str(args.out_dir),
                        "avmenc": args.avmenc, "avmdec": args.avmdec,
                        "mode": mode, "qp": qp, "cpu_used": 0,
                        "w": w, "h": h, "fps": fps,
                        "frames": min(8, args.frames_per_clip), "is_scc": is_scc,
                    })

    print(f"[Corpus] Dispatching {len(jobs)} AVM v1.0.0 encode+decode jobs across {args.workers} workers...")
    manifest: List[Dict] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(encode_and_extract_job, jobs), 1):
            manifest.extend(res)
            if i % 50 == 0 or i == len(jobs):
                print(f"  Progress: {i}/{len(jobs)} jobs -> {len(manifest)} training frames", flush=True)

    out_json = args.out_dir / "train_manifest_full.json"
    out_json.write_text(json.dumps(manifest, indent=2))
    print(f"[Corpus] Saved {len(manifest)} frames -> {out_json}")


if __name__ == "__main__":
    main()
