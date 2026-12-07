"""
Pre-Grain Training Dataset (Section V-A1):
  - Loads clean 10-bit 4:2:0 GT (pre-grain), post-LR (§7.20) AVM v1.0.0 recon, and 4x4 MI syntax.
  - Samples 256x256 luma patches strictly aligned to 4x4 MI coordinates.
  - Supports random horizontal/vertical flips and 90-degree rotations with consistent
    directional block-size transposition (swapping WxH non-square AV2 block enums on 90° rot).
  - Supports Stage-2/3 15% --cpu-used=0 anchor mixing.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset

from .yuv_io import read_yuv420p10le_frame
from .mi4_format import read_mi4_frame
from ..models.syntax_manifold import (
    AV2_BSIZE_DIMS,
    CATEGORICAL_EMBEDDING_SPEC,
    build_continuous_syntax_tensor,
)


def _build_bsize_transpose_lut() -> np.ndarray:
    """Map each AV2 block size enum (w, h) -> enum for (h, w) upon 90-degree rotation."""
    dim_to_idx = {d: i for i, d in enumerate(AV2_BSIZE_DIMS)}
    lut = np.arange(len(AV2_BSIZE_DIMS), dtype=np.int32)
    for i, (w, h) in enumerate(AV2_BSIZE_DIMS):
        if (h, w) in dim_to_idx:
            lut[i] = dim_to_idx[(h, w)]
    return lut


_BSIZE_TRANSPOSE_LUT = _build_bsize_transpose_lut()


class AV2PreFGSDataset(Dataset):
    """
    Manifest JSON format: list of dicts with keys:
      {"gt_yuv", "lr_yuv", "mi4_npz", "width", "height", "frame_idx", "cpu_used", "qp"}
    """

    def __init__(
        self,
        manifest_path: str | Path,
        patch_size: int = 256,
        bit_depth: int = 10,
        augment: bool = True,
        cpu0_mix_ratio: float = 0.0,
        use_raw_sdp_ablation: bool = False,
        mask_upstream_filters: bool = False,
    ):
        super().__init__()
        assert patch_size % 4 == 0, "patch_size must be a multiple of 4 for 4x4 MI alignment"
        self.patch_size = patch_size
        self.bit_depth = bit_depth
        self.augment = augment
        self.cpu0_mix_ratio = cpu0_mix_ratio
        self.use_raw_sdp_ablation = use_raw_sdp_ablation
        self.mask_upstream_filters = mask_upstream_filters

        with open(manifest_path, "r", encoding="utf-8") as f:
            entries: List[Dict] = json.load(f)

        self.entries_all = entries
        self.entries_cpu0 = [e for e in entries if int(e.get("cpu_used", 4)) == 0]
        self.entries_cpu4 = [e for e in entries if int(e.get("cpu_used", 4)) != 0]

    def __len__(self) -> int:
        return len(self.entries_all)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, ...]:
        if (
            self.cpu0_mix_ratio > 0.0
            and len(self.entries_cpu0) > 0
            and random.random() < self.cpu0_mix_ratio
        ):
            entry = random.choice(self.entries_cpu0)
        else:
            entry = self.entries_all[index]

        w, h = int(entry["width"]), int(entry["height"])
        fidx = int(entry.get("frame_idx", 0))
        y_gt, cb_gt, cr_gt = read_yuv420p10le_frame(entry["gt_yuv"], w, h, fidx)
        y_lr, cb_lr, cr_lr = read_yuv420p10le_frame(entry["lr_yuv"], w, h, fidx)
        mi = read_mi4_frame(entry["mi4_npz"])

        # 4x4 MI-aligned random crop
        ps = self.patch_size
        if h > ps and w > ps:
            my_max = (h - ps) // 4
            mx_max = (w - ps) // 4
            my = random.randint(0, my_max) if self.augment else my_max // 2
            mx = random.randint(0, mx_max) if self.augment else mx_max // 2
            y0, x0 = my * 4, mx * 4
            y_gt = y_gt[y0 : y0 + ps, x0 : x0 + ps]
            y_lr = y_lr[y0 : y0 + ps, x0 : x0 + ps]
            cb_gt = cb_gt[y0 // 2 : (y0 + ps) // 2, x0 // 2 : (x0 + ps) // 2]
            cr_gt = cr_gt[y0 // 2 : (y0 + ps) // 2, x0 // 2 : (x0 + ps) // 2]
            cb_lr = cb_lr[y0 // 2 : (y0 + ps) // 2, x0 // 2 : (x0 + ps) // 2]
            cr_lr = cr_lr[y0 // 2 : (y0 + ps) // 2, x0 // 2 : (x0 + ps) // 2]
            ps4 = ps // 4
            mi = {k: v[my : my + ps4, mx : mx + ps4] for k, v in mi.items()}

        # Build 8-ch continuous & 6-ch categorical syntax
        s_cont = build_continuous_syntax_tensor(
            mi,
            bit_depth=self.bit_depth,
            use_raw_sdp_ablation=self.use_raw_sdp_ablation,
            mask_upstream_filters=self.mask_upstream_filters,
        )
        s_cat = np.stack(
            [np.clip(mi[name], 0, vocab - 1).astype(np.int64) for (name, vocab, _) in CATEGORICAL_EMBEDDING_SPEC],
            axis=0,
        )

        # Geometric augmentation with consistent directional block-size transposition
        if self.augment:
            if random.random() < 0.5:
                y_gt, y_lr = np.flip(y_gt, axis=1), np.flip(y_lr, axis=1)
                cb_gt, cb_lr = np.flip(cb_gt, axis=1), np.flip(cb_lr, axis=1)
                cr_gt, cr_lr = np.flip(cr_gt, axis=1), np.flip(cr_lr, axis=1)
                s_cont = np.flip(s_cont, axis=2)
                s_cat = np.flip(s_cat, axis=2)
            if random.random() < 0.5:
                y_gt, y_lr = np.flip(y_gt, axis=0), np.flip(y_lr, axis=0)
                cb_gt, cb_lr = np.flip(cb_gt, axis=0), np.flip(cb_lr, axis=0)
                cr_gt, cr_lr = np.flip(cr_gt, axis=0), np.flip(cr_lr, axis=0)
                s_cont = np.flip(s_cont, axis=1)
                s_cat = np.flip(s_cat, axis=1)
            if random.random() < 0.5:
                y_gt, y_lr = np.rot90(y_gt, k=1), np.rot90(y_lr, k=1)
                cb_gt, cb_lr = np.rot90(cb_gt, k=1), np.rot90(cb_lr, k=1)
                cr_gt, cr_lr = np.rot90(cr_gt, k=1), np.rot90(cr_lr, k=1)
                s_cont = np.rot90(s_cont, k=1, axes=(1, 2))
                s_cat = np.rot90(s_cat, k=1, axes=(1, 2)).copy()
                # Transpose directional bsize_y (idx 0) and bsize_c (idx 1)
                s_cat[0] = _BSIZE_TRANSPOSE_LUT[s_cat[0]]
                s_cat[1] = _BSIZE_TRANSPOSE_LUT[s_cat[1]]

        scale = 2.0 ** (-self.bit_depth)
        to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).unsqueeze(0) * scale

        return (
            to_t(y_lr),
            to_t(cb_lr),
            to_t(cr_lr),
            torch.from_numpy(np.ascontiguousarray(s_cont, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(s_cat, dtype=np.int64)),
            to_t(y_gt),
            to_t(cb_gt),
            to_t(cr_gt),
        )
