"""
Normative AOM-CTC v9.0 Anchor Encoding & OBU_METADATA Bitrate Accounting (Table V).
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Dict, List
import yaml


def build_avmenc_command(
    avmenc_bin: str,
    cfg: Dict,
    mode: str,
    ctc_class: str,
    qp: int,
    input_y4m_or_yuv: str,
    output_obu: str,
    width: int = 0,
    height: int = 0,
    fps_num: int = 0,
    fps_den: int = 1,
    frames: int = 0,
) -> List[str]:
    cmd = [avmenc_bin]
    cmd.extend(cfg["common_flags"])
    cmd.extend(cfg["configurations"][mode]["flags"])
    cmd.extend(cfg["class_specific_flags"][ctc_class])
    cmd.extend([f"--qp={qp}", "-o", str(output_obu)])
    if width > 0 and height > 0:
        cmd.extend([f"--width={width}", f"--height={height}"])
    if fps_num > 0:
        cmd.extend([f"--fps={fps_num}/{fps_den}"])
    if frames > 0:
        cmd.extend([f"--limit={frames}"])
    cmd.append(str(input_y4m_or_yuv))
    return cmd


def compute_total_bitrate_kbps(
    obu_path: str | Path,
    num_frames: int,
    fps: float,
    include_obu_metadata: bool = True,
    metadata_bytes_per_frame: int = 2,
) -> float:
    """Total bitrate in kbps including 2-byte/frame OBU_METADATA overhead (Section V-A2)."""
    total_bytes = Path(obu_path).stat().st_size
    if include_obu_metadata:
        total_bytes += num_frames * metadata_bytes_per_frame
    duration_sec = float(num_frames) / float(fps)
    return (total_bytes * 8.0) / (duration_sec * 1000.0)


def run_avmenc_anchor(cmd: List[str], dry_run: bool = False) -> None:
    if dry_run:
        print("[DRY-RUN]", " ".join(cmd))
        return
    subprocess.run(cmd, check=True)
