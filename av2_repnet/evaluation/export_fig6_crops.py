"""
Fig. 6 Lossless 16:9 PNG Crop & 10x Amplified Residual + Syntax Overlay Exporter.
"""

from __future__ import annotations

import os
import numpy as np
from PIL import Image
import matplotlib.cm as cm

from ..data.yuv_io import read_yuv420p10le_frame, yuv420_to_rgb_bt709


def save_fig6_row_crops(
    out_dir: str,
    prefix: str,
    gt_yuv: str,
    avm_yuv: str,
    ours_yuv: str,
    w: int,
    h: int,
    frame_idx: int,
    crop_xywh=(640, 360, 256, 144),
    syntax_mask_4x4: np.ndarray | None = None,
    mask_rgb=(0, 235, 255),
    suffix_d: str = "sdp",
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    x0, y0, cw, ch = crop_xywh
    assert x0 % 4 == 0 and y0 % 4 == 0 and cw % 4 == 0 and ch % 4 == 0

    scale = 1.0 / 1024.0
    y_gt, cb_gt, cr_gt = [a.astype(np.float32) * scale for a in read_yuv420p10le_frame(gt_yuv, w, h, frame_idx)]
    y_av, cb_av, cr_av = [a.astype(np.float32) * scale for a in read_yuv420p10le_frame(avm_yuv, w, h, frame_idx)]
    y_ou, cb_ou, cr_ou = [a.astype(np.float32) * scale for a in read_yuv420p10le_frame(ours_yuv, w, h, frame_idx)]

    for name, (yy, uu, vv) in [
        ("gt", (y_gt, cb_gt, cr_gt)),
        ("avm", (y_av, cb_av, cr_av)),
        ("ours", (y_ou, cb_ou, cr_ou)),
    ]:
        rgb = yuv420_to_rgb_bt709(yy, uu, vv)[y0 : y0 + ch, x0 : x0 + cw]
        Image.fromarray(rgb).save(os.path.join(out_dir, f"crop_{prefix}_{name}.png"), compress_level=1)

    diff_10bit = np.abs(y_ou - y_av)[y0 : y0 + ch, x0 : x0 + cw] * 1024.0
    norm_heat = np.clip(diff_10bit / 25.0, 0.0, 1.0)
    heat_rgb = (cm.magma(norm_heat)[..., :3] * 255.0).astype(np.uint8)

    if syntax_mask_4x4 is not None:
        sub_m = syntax_mask_4x4[y0 // 4 : (y0 + ch) // 4, x0 // 4 : (x0 + cw) // 4]
        full_m = np.repeat(np.repeat(sub_m, 4, axis=0), 4, axis=1).astype(bool)
        edge = full_m & ~(
            np.roll(full_m, 1, 0) & np.roll(full_m, -1, 0)
            & np.roll(full_m, 1, 1) & np.roll(full_m, -1, 1)
        )
        heat_rgb[edge] = np.array(mask_rgb, dtype=np.uint8)

    Image.fromarray(heat_rgb).save(os.path.join(out_dir, f"crop_{prefix}_res_{suffix_d}.png"), compress_level=1)
