"""
Dimension-Closed 16-Channel 4x4 AV2 Spatial Syntax Manifold and Quarter-Resolution Encoder.

Implements Eqs. (8)-(13) and Table I of the AV2-SA-RepNet manuscript:
  - Physical-footprint 4:2:0 SDP divergence indicator I_SDP (Eq. 8)
  - Pre-computed 256-entry LUT_logQ (Eq. 9) and 1025-entry LUT_logEOB (Eq. 10)
  - 8-channel dyadic continuous syntax tensor S_t^cont (Eq. 11)
  - 6 categorical embedding tables S_t^emb summing to 8 channels, 119 params, 0 MACs (Table I, Eq. 12)
  - 2-layer 3x3 quarter-resolution syntax encoder (16 -> C_s -> C_s, Eq. 13)
"""

from __future__ import annotations

import math
from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# Normative AV2 / AVM 10-bit AC quantizer step table (256 entries, q_index in 0..255).
# Matches AVM v1.0.0 ac_qlookup_10bit[] monotonic progression from 4 to 7296.
_AV2_QSTEP_10BIT: np.ndarray = np.array(
    [
        4, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
        23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38,
        39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54,
        55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 66, 68, 70, 72, 74, 76,
        78, 80, 82, 84, 86, 88, 90, 92, 94, 96, 98, 100, 102, 104, 106, 108,
        110, 112, 114, 116, 118, 120, 122, 124, 126, 128, 131, 134, 137, 140, 143, 146,
        149, 152, 155, 158, 161, 164, 167, 170, 173, 176, 179, 182, 185, 188, 191, 194,
        198, 202, 206, 210, 214, 218, 222, 226, 230, 234, 238, 242, 246, 250, 255, 260,
        265, 270, 275, 280, 285, 290, 296, 302, 308, 314, 320, 326, 332, 339, 346, 353,
        360, 367, 374, 382, 390, 398, 406, 414, 422, 431, 440, 449, 458, 467, 477, 487,
        497, 507, 518, 529, 540, 551, 563, 575, 587, 600, 613, 626, 640, 654, 668, 683,
        698, 713, 729, 745, 762, 779, 796, 814, 832, 851, 870, 890, 910, 931, 952, 974,
        997, 1020, 1044, 1069, 1094, 1120, 1147, 1175, 1203, 1232, 1262, 1293, 1325, 1358, 1392, 1427,
        1463, 1500, 1538, 1577, 1618, 1660, 1703, 1748, 1794, 1842, 1891, 1942, 1995, 2049, 2106, 2164,
        2225, 2288, 2353, 2421, 2491, 2564, 2640, 2719, 2801, 2886, 2975, 3067, 3163, 3263, 3367, 3476,
        3589, 3707, 3830, 3959, 4094, 4235, 4383, 4538, 4701, 4872, 5052, 5242, 5443, 5655, 5880, 7296,
    ],
    dtype=np.float64,
)

# AV2 block size enumeration (22 entries: 4x4 up to 256x256, including 1:2, 2:1, 1:4, 4:1).
AV2_BSIZE_DIMS: Tuple[Tuple[int, int], ...] = (
    (4, 4), (4, 8), (8, 4), (8, 8), (8, 16), (16, 8), (16, 16),
    (16, 32), (32, 16), (32, 32), (32, 64), (64, 32), (64, 64),
    (64, 128), (128, 64), (128, 128), (128, 256), (256, 128), (256, 256),
    (4, 16), (16, 4), (8, 32),
)

# Table I: Six Categorical Syntax Embedding Tables (sum d_j = 8, total params = 119)
CATEGORICAL_EMBEDDING_SPEC: Tuple[Tuple[str, int, int], ...] = (
    ("bsize_y", 22, 2),    # c1: 44 params
    ("bsize_c", 22, 1),    # c2: 22 params
    ("tx_size_y", 19, 1),  # c3: 19 params
    ("tx_type", 16, 1),    # c4: 16 params
    ("pred_mode", 7, 2),   # c5: 14 params
    ("ru_type", 4, 1),     # c6: 4 params
)


def build_av2_logq_lut(bit_depth: int = 10) -> np.ndarray:
    """Eq. (9): Pre-computed 256-entry 8-bit integer LUT_logQ(q, B) in [0, 255]."""
    qsteps = _AV2_QSTEP_10BIT.copy()
    if bit_depth == 8:
        qsteps = np.maximum(qsteps / 4.0, 1.0)
    elif bit_depth == 12:
        qsteps = qsteps * 4.0
    q_max = float(qsteps[-1])
    vals = np.floor(255.0 * (np.log2(qsteps) / math.log2(q_max)) + 0.5)
    return np.clip(vals, 0, 255).astype(np.uint8)


def build_logeob_lut() -> np.ndarray:
    """Eq. (10): Pre-computed 1025-entry 8-bit integer LUT_logEOB(e) for e in [0, 1024]."""
    e = np.arange(0, 1025, dtype=np.float64)
    vals = np.floor(25.5 * np.log2(1.0 + e) + 0.5)
    return np.clip(vals, 0, 255).astype(np.uint8)


def compute_true_sdp_flag(
    bsize_y: np.ndarray, bsize_c: np.ndarray, subsampling: Tuple[int, int] = (2, 2)
) -> np.ndarray:
    """
    Eq. (8): Physical-footprint 4:2:0 Semi-Decoupled Partitioning divergence indicator:
      I_SDP(m, n) = I( dim(bsize^Y) != s_sub * dim(bsize^C) ).
    """
    dims_w = np.array([d[0] for d in AV2_BSIZE_DIMS], dtype=np.int32)
    dims_h = np.array([d[1] for d in AV2_BSIZE_DIMS], dtype=np.int32)
    by = np.clip(bsize_y, 0, len(AV2_BSIZE_DIMS) - 1)
    bc = np.clip(bsize_c, 0, len(AV2_BSIZE_DIMS) - 1)

    wy, hy = dims_w[by], dims_h[by]
    wc, hc = dims_w[bc] * subsampling[0], dims_h[bc] * subsampling[1]
    return ((wy != wc) | (hy != hc)).astype(np.uint8)


def build_continuous_syntax_tensor(
    mi_dict: Dict[str, np.ndarray],
    bit_depth: int = 10,
    use_raw_sdp_ablation: bool = False,
    mask_upstream_filters: bool = False,
) -> np.ndarray:
    """
    Eq. (11): Construct 8-channel dyadic continuous syntax tensor S_t^cont in [0, 1)^{8 x H/4 x W/4}.
    Strictly uses integer LUT lookups and exact power-of-two bit shifts (zero division).
    """
    lut_q = build_av2_logq_lut(bit_depth=bit_depth)
    lut_eob = build_logeob_lut()

    q_idx = np.clip(mi_dict["q_base"] + mi_dict["delta_q"], 0, 255).astype(np.int32)
    ch0 = lut_q[q_idx].astype(np.float32) * (2.0 ** -8)

    eob_y = np.clip(mi_dict["eob_y"], 0, 1024).astype(np.int32)
    ch1 = lut_eob[eob_y].astype(np.float32) * (2.0 ** -8)

    eob_c = np.clip(mi_dict["eob_cb"] + mi_dict["eob_cr"], 0, 1024).astype(np.int32)
    ch2 = lut_eob[eob_c].astype(np.float32) * (2.0 ** -8)

    if mask_upstream_filters:
        ch3 = np.zeros_like(ch0)
        ch4 = np.zeros_like(ch0)
        ch5 = np.zeros_like(ch0)
    else:
        dbf = np.clip(mi_dict["dbf_level"], 0, 63).astype(np.float32)
        ch3 = dbf * (2.0 ** -6)

        cdef_pri = np.clip(mi_dict["cdef_pri"], 0, 15).astype(np.float32)
        cdef_sec = np.clip(mi_dict["cdef_sec"], 0, 3).astype(np.float32)
        ch4 = (4.0 * cdef_pri + cdef_sec) * (2.0 ** -6)

        ccso_y = (mi_dict["ccso_y"] > 0).astype(np.float32)
        ccso_c = (mi_dict["ccso_c"] > 0).astype(np.float32)
        ch5 = (2.0 * ccso_y + ccso_c) * (2.0 ** -2)

    is_inter = (mi_dict["is_inter_frame"] > 0).astype(np.float32)
    tid = np.clip(mi_dict["tid"], 0, 7).astype(np.float32)
    ch6 = (8.0 * is_inter + tid) * (2.0 ** -4)

    is_skip = (mi_dict["is_skip"] > 0).astype(np.float32)
    if use_raw_sdp_ablation:
        sdp = (mi_dict["bsize_y"] != mi_dict["bsize_c"]).astype(np.float32)
    else:
        sdp = compute_true_sdp_flag(mi_dict["bsize_y"], mi_dict["bsize_c"]).astype(np.float32)
    ch7 = is_skip * (2.0 ** -1) + sdp * (2.0 ** -2)

    return np.stack([ch0, ch1, ch2, ch3, ch4, ch5, ch6, ch7], axis=0)


class AV2SyntaxManifold(nn.Module):
    """
    Combines 6 categorical embedding tables (Table I, 119 params, 8 channels) with
    8-channel continuous syntax S_t^cont and encodes the 16-channel tensor at 1/16 pixel rate.
    """

    def __init__(self, c_s: int = 16, mask_ru_type: bool = False):
        super().__init__()
        self.c_s = c_s
        self.mask_ru_type = mask_ru_type

        self.embeddings = nn.ModuleList(
            [nn.Embedding(vocab, dim) for (_, vocab, dim) in CATEGORICAL_EMBEDDING_SPEC]
        )
        for emb in self.embeddings:
            nn.init.normal_(emb.weight, mean=0.0, std=0.05)

        # Eq. (13): Two-layer 3x3 quarter-resolution syntax encoder with reflective padding
        self.conv1 = nn.Conv2d(16, c_s, kernel_size=3, padding=1, padding_mode="reflect", bias=True)
        self.conv2 = nn.Conv2d(c_s, c_s, kernel_size=3, padding=1, padding_mode="reflect", bias=True)

    def embed_categorical(self, s_cat: torch.Tensor) -> torch.Tensor:
        """
        Eq. (12): Query 6 embedding tables.
        s_cat: LongTensor of shape (B, 6, H/4, W/4)
        Returns: FloatTensor of shape (B, 8, H/4, W/4)
        """
        parts = []
        for idx, emb in enumerate(self.embeddings):
            c_idx = s_cat[:, idx, :, :]
            if self.mask_ru_type and idx == 5:
                c_idx = torch.zeros_like(c_idx)
            # emb(c_idx): (B, H/4, W/4, d_j) -> permute to (B, d_j, H/4, W/4)
            e = emb(c_idx).permute(0, 3, 1, 2).contiguous()
            parts.append(e)
        return torch.cat(parts, dim=1)

    def forward(self, s_cont: torch.Tensor, s_cat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            s_cont: (B, 8, H/4, W/4)
            s_cat:  (B, 6, H/4, W/4) LongTensor
        Returns:
            E_s:    (B, C_s, H/4, W/4)
        """
        s_emb = self.embed_categorical(s_cat)
        s_t = torch.cat([s_cont, s_emb], dim=1)  # (B, 16, H/4, W/4)
        h = F.relu(self.conv1(s_t), inplace=False)
        e_s = F.relu(self.conv2(h), inplace=False)
        return e_s
