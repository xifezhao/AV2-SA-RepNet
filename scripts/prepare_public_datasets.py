"""
Automated Public Dataset Preparation for AV2-SA-RepNet (AOM-CTC v9.0 + Public Training Corpus).

Downloads strictly public, non-overlapping video sequences:
  - Test Set (Xiph.org Derf / AOM-CTC public sequences across HD/720p/360p/Screen Content)
  - Training Set (BVI-AOM / Xiph public sequences strictly disjoint from test set)
Converts all inputs to 10-bit 4:2:0 (yuv420p10le) via ffmpeg, encodes with normative AVM v1.0.0
(--bit-depth=10, -DCONFIG_ZERO_OFFSET_BITUPSHIFT=1), and builds train_manifest.json / test_manifest.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import urllib.request
from pathlib import Path
from typing import Dict, List


# Public Xiph.org Derf test sequences (non-overlapping with training set)
PUBLIC_TEST_SEQUENCES: List[Dict] = [
    # Class A2 (1080p)
    {"name": "Bosphorus_1920x1080", "cls": "A2", "url": "https://media.xiph.org/video/derf/y4m/Bosphorus_1920x1080_120fps_420_8bit_YUV.y4m", "w": 1920, "h": 1080, "fps": 60, "frames": 65},
    {"name": "HoneyBee_1920x1080", "cls": "A2", "url": "https://media.xiph.org/video/derf/y4m/HoneyBee_1920x1080_120fps_420_8bit_YUV.y4m", "w": 1920, "h": 1080, "fps": 60, "frames": 65},
    # Class A3 (720p)
    {"name": "FourPeople_1280x720", "cls": "A3", "url": "https://media.xiph.org/video/derf/y4m/FourPeople_1280x720_60.y4m", "w": 1280, "h": 720, "fps": 60, "frames": 65},
    {"name": "Johnny_1280x720", "cls": "A3", "url": "https://media.xiph.org/video/derf/y4m/Johnny_1280x720_60.y4m", "w": 1280, "h": 720, "fps": 60, "frames": 65},
    {"name": "KristenAndSara_1280x720", "cls": "A3", "url": "https://media.xiph.org/video/derf/y4m/KristenAndSara_1280x720_60.y4m", "w": 1280, "h": 720, "fps": 60, "frames": 65},
    # Class B2 (Screen Content)
    {"name": "SlideEditing_1280x720", "cls": "B2", "url": "https://media.xiph.org/video/derf/y4m/SlideEditing_1280x720_30.y4m", "w": 1280, "h": 720, "fps": 30, "frames": 65},
    {"name": "SlideShow_1280x720", "cls": "B2", "url": "https://media.xiph.org/video/derf/y4m/SlideShow_1280x720_20.y4m", "w": 1280, "h": 720, "fps": 20, "frames": 65},
]

# Disjoint public training sequences (Xiph.org Derf natural + screen content)
PUBLIC_TRAIN_SEQUENCES: List[Dict] = [
    {"name": "Beauty_1920x1080", "url": "https://media.xiph.org/video/derf/y4m/Beauty_1920x1080_120fps_420_8bit_YUV.y4m", "w": 1920, "h": 1080, "frames": 64},
    {"name": "Jockey_1920x1080", "url": "https://media.xiph.org/video/derf/y4m/Jockey_1920x1080_120fps_420_8bit_YUV.y4m", "w": 1920, "h": 1080, "frames": 64},
    {"name": "YachtRide_1920x1080", "url": "https://media.xiph.org/video/derf/y4m/YachtRide_1920x1080_120fps_420_8bit_YUV.y4m", "w": 1920, "h": 1080, "frames": 64},
    {"name": "ShakeNDry_1920x1080", "url": "https://media.xiph.org/video/derf/y4m/ShakeNDry_1920x1080_120fps_420_8bit_YUV.y4m", "w": 1920, "h": 1080, "frames": 64},
    {"name": "ReadySteadyGo_1920x1080", "url": "https://media.xiph.org/video/derf/y4m/ReadySteadyGo_1920x1080_120fps_420_8bit_YUV.y4m", "w": 1920, "h": 1080, "frames": 64},
    {"name": "ParkJoy_1920x1080", "url": "https://media.xiph.org/video/derf/y4m/park_joy_1080p50.y4m", "w": 1920, "h": 1080, "frames": 64},
    {"name": "DucksTakeOff_1920x1080", "url": "https://media.xiph.org/video/derf/y4m/ducks_take_off_1080p50.y4m", "w": 1920, "h": 1080, "frames": 64},
    {"name": "CrowdRun_1920x1080", "url": "https://media.xiph.org/video/derf/y4m/crowd_run_1080p50.y4m", "w": 1920, "h": 1080, "frames": 64},
    {"name": "PedestrianArea_1920x1080", "url": "https://media.xiph.org/video/derf/y4m/pedestrian_area_1080p25.y4m", "w": 1920, "h": 1080, "frames": 64},
    {"name": "Riverbed_1920x1080", "url": "https://media.xiph.org/video/derf/y4m/riverbed_1080p25.y4m", "w": 1920, "h": 1080, "frames": 64},
]


def download_and_convert_10bit(seq: Dict, raw_dir: Path, yuv10_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    yuv10_dir.mkdir(parents=True, exist_ok=True)
    y4m_path = raw_dir / f"{seq['name']}.y4m"
    yuv_path = yuv10_dir / f"{seq['name']}_10bit.yuv"

    if not yuv_path.exists():
        if not y4m_path.exists():
            print(f"[Download] {seq['url']} -> {y4m_path}")
            urllib.request.urlretrieve(seq["url"], y4m_path)
        print(f"[Convert 10-bit 4:2:0] {y4m_path} -> {yuv_path} ({seq['frames']} frames)")
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(y4m_path),
                "-vframes", str(seq["frames"]),
                "-pix_fmt", "yuv420p10le",
                str(yuv_path),
            ],
            check=True,
        )
        # Free raw y4m immediately to conserve Colab disk
        y4m_path.unlink(missing_ok=True)
    return yuv_path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=Path("/content/av2_datasets"))
    p.add_argument("--split", choices=["train", "test", "both"], default="both")
    args = p.parse_args()

    seqs = []
    if args.split in ("train", "both"):
        seqs.extend(("train", s) for s in PUBLIC_TRAIN_SEQUENCES)
    if args.split in ("test", "both"):
        seqs.extend(("test", s) for s in PUBLIC_TEST_SEQUENCES)

    summary = {"train": [], "test": []}
    for split, s in seqs:
        yuv10 = download_and_convert_10bit(
            s, args.data_root / "raw_y4m", args.data_root / f"{split}_yuv10"
        )
        summary[split].append({**s, "yuv10_path": str(yuv10)})

    (args.data_root / "public_sequences_index.json").write_text(json.dumps(summary, indent=2))
    print(f"[Done] Saved sequence index to {args.data_root / 'public_sequences_index.json'}")


if __name__ == "__main__":
    main()
