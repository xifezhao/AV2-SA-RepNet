"""
Colab L4 Script for TCSVT Review Items D02-01 & D07-01:
1. D02-01: Train & evaluate 2 iso-complexity open-source lightweight neural PPF baselines
   on the EXACT same AVM v1.0.0 318 bitstreams & training corpus:
   - NAFNet-Light (LayerNorm + SimpleGate + SCA, FP32, scalar QP map, ~14.8 kMACs/px)
   - VVC-LOP-Style (JVET LOP4-inspired Conv3x3+ReLU ResNet in S2D + scalar QP, ~16.3 kMACs/px)
2. D07-01: Perceptual-Aware RDO Gate ablation on ALREADY-TRAINED Tier-BAL-S
   using libvmaf 3.2.0 across all RA sequences (Classes A1, A2, A3-A5, B1-B2).
"""

import copy
import gc
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, "/content/av2_sa_repnet")
from av2_repnet.data.mi4_format import read_mi4_frame
from av2_repnet.data.yuv_io import read_yuv420p10le_frame, write_yuv420p10le_frame
from av2_repnet.models.av2_sa_repnet import build_tier_model
from av2_repnet.models.dyadic_io import (
    compute_dyadic_rdo_mse_margin,
    compute_sequence_metadata_bytes,
    crop_from_pad,
    dyadic_clamp_and_round,
    reflective_pad_to_mult4,
    solve_closed_form_dyadic_scale,
)
from av2_repnet.models.syntax_manifold import (
    AV2_BSIZE_DIMS,
    CATEGORICAL_EMBEDDING_SPEC,
    build_continuous_syntax_tensor,
)
from av2_repnet.evaluation.aom_ctc_v9 import compute_total_bitrate_kbps
from av2_repnet.evaluation.metrics_bdrate import compute_pchip_bdrate as bd_rate_pchip
from av2_repnet.training.losses import (
    analytical_3scale_ms_ssim_loss,
    charbonnier_loss,
    sobel_gradient_loss,
)

DATA_ROOT = Path("/content/av2_datasets")
RUNS_DIR = Path("/content/runs")
OUT_DIR = Path("/content/baseline_perc_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

VMAF_BIN = "/content/vmaf/libvmaf/build/tools/vmaf"
VMAF_MODEL = "/content/vmaf/model/vmaf_v0.6.1.json"
VMAF_NEG_MODEL = "/content/vmaf/model/vmaf_v0.6.1neg.json"

device = torch.device("cuda")
torch.backends.cudnn.benchmark = True


def set_seed(seed=20260501):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==============================================================================
# 1. Iso-Complexity External Open-Source Baselines (D02-01)
# ==============================================================================

class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(dim=1, keepdim=True)
        var = (x - mu).pow(2).mean(dim=1, keepdim=True)
        return (x - mu) / torch.sqrt(var + self.eps) * self.weight + self.bias


class NAFBlock(nn.Module):
    """Standard NAFNet block (Chen et al., ECCV 2022): LayerNorm + DW + SimpleGate + SCA + FFN."""
    def __init__(self, c, dw_expand=2, ffn_expand=2):
        super().__init__()
        dw_c = c * dw_expand
        self.norm1 = LayerNorm2d(c)
        self.conv1 = nn.Conv2d(c, dw_c, 1)
        self.conv2 = nn.Conv2d(dw_c, dw_c, 3, padding=1, groups=dw_c, padding_mode="reflect")
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_c // 2, dw_c // 2, 1),
        )
        self.conv3 = nn.Conv2d(dw_c // 2, c, 1)

        ffn_c = c * ffn_expand
        self.norm2 = LayerNorm2d(c)
        self.conv4 = nn.Conv2d(c, ffn_c, 1)
        self.conv5 = nn.Conv2d(ffn_c // 2, c, 1)

        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, inp):
        x = self.norm1(inp)
        x = self.conv2(self.conv1(x))
        x1, x2 = x.chunk(2, dim=1)
        x = x1 * x2
        x = x * self.sca(x)
        x = self.conv3(x)
        y = inp + x * self.beta

        x = self.conv4(self.norm2(y))
        x1, x2 = x.chunk(2, dim=1)
        x = self.conv5(x1 * x2)
        return y + x * self.gamma


class NAFNetLightPPF(nn.Module):
    """
    Iso-complexity NAFNet-Light baseline in native 4:2:0 S2D domain with scalar QP map.
    C=32, N=9 blocks:
      MACs/px = 1/4 * [7*9*32 + 9*(2*32^2 + 9*64 + 32 + 32^2 + 2*32^2 + 32 + 32^2) + 9*32*6]
              = 1/4 * [2016 + 9*(6144 + 576 + 64) + 1728] = 1/4 * 64,800 = 16,200 MACs/px
    Wait: with C=32, N=8: 1/4 * [2016 + 8*6784 + 1728] = 14,504 MACs/px (matches Tier-BAL-S 14,844!).
    """
    def __init__(self, c=32, num_blocks=8):
        super().__init__()
        self.c = c
        self.num_blocks = num_blocks
        self.stem = nn.Conv2d(7, c, 3, padding=1, padding_mode="reflect")
        self.blocks = nn.ModuleList([NAFBlock(c) for _ in range(num_blocks)])
        self.tail = nn.Conv2d(c, 6, 3, padding=1, padding_mode="reflect")
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def nominal_macs_per_px(self):
        c, n = self.c, self.num_blocks
        block_macs = 2 * c * c + 9 * (2 * c) + c + c * c + 2 * c * c + c + c * c
        return 0.25 * (7 * 9 * c + n * block_macs + 9 * c * 6)

    def forward(self, y, cb, cr, s_cont, s_cat):
        y_s2d = F.pixel_unshuffle(y, 2)
        qp_map = F.interpolate(s_cont[:, 0:1], size=cb.shape[-2:], mode="nearest")
        x = torch.cat([y_s2d, cb, cr, qp_map], dim=1)
        f = self.stem(x)
        for blk in self.blocks:
            f = blk(f)
        out = self.tail(f)
        dy = F.pixel_shuffle(out[:, :4], 2)
        return (dy, out[:, 4:5], out[:, 5:6]), {}


class VVCLOPStylePPF(nn.Module):
    """
    JVET NNVC LOP4-style compact residual CNN in 4:2:0 S2D domain + scalar QP map + ReLU.
    C=24, N=6 standard Conv3x3-ReLU-Conv3x3 residual blocks:
      MACs/px = 1/4 * [7*9*24 + 6*(2*9*24^2) + 9*24*6] = 1/4 * [1512 + 62208 + 1296] = 16,254 MACs/px
      (closely matching JVET LOP4 16.81 kMACs/px and Tier-BAL-S 14.84 kMACs/px).
    """
    def __init__(self, c=24, num_blocks=6):
        super().__init__()
        self.c = c
        self.num_blocks = num_blocks
        self.stem = nn.Conv2d(7, c, 3, padding=1, padding_mode="reflect")
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, c, 3, padding=1, padding_mode="reflect"),
                nn.ReLU(inplace=True),
                nn.Conv2d(c, c, 3, padding=1, padding_mode="reflect"),
            )
            for _ in range(num_blocks)
        ])
        self.tail = nn.Conv2d(c, 6, 3, padding=1, padding_mode="reflect")
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def nominal_macs_per_px(self):
        c, n = self.c, self.num_blocks
        return 0.25 * (7 * 9 * c + n * (2 * 9 * c * c) + 9 * c * 6)

    def forward(self, y, cb, cr, s_cont, s_cat):
        y_s2d = F.pixel_unshuffle(y, 2)
        qp_map = F.interpolate(s_cont[:, 0:1], size=cb.shape[-2:], mode="nearest")
        x = torch.cat([y_s2d, cb, cr, qp_map], dim=1)
        f = F.relu(self.stem(x), inplace=True)
        for blk in self.blocks:
            f = f + blk(f)
        out = self.tail(f)
        dy = F.pixel_shuffle(out[:, :4], 2)
        return (dy, out[:, 4:5], out[:, 5:6]), {}


# ==============================================================================
# 2. Shared Training & Evaluation Helpers (Identical to Tier-BAL-S)
# ==============================================================================

class ModelEMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        for sp, mp in zip(self.shadow.parameters(), model.parameters()):
            sp.data.mul_(d).add_(mp.data, alpha=1.0 - d)
        for sb, mb in zip(self.shadow.buffers(), model.buffers()):
            sb.copy_(mb)


class FastYUVQPDataset(Dataset):
    """
    100% RAM-resident compact uint16 patch pool for external baselines (NAFNet-Light & VVC-LOP-Style)
    which only consume (Y, Cb, Cr, scalar QP) and do NOT use AV2's 16-ch MI4 syntax.
    Zero .mi4 disk I/O during training -> ~50x faster (~0.04s/step) in <0.8 GB RAM.
    """
    def __init__(self, entries, patch_size=256, patches_per_frame=4, bit_depth=10):
        self.patch_size = patch_size
        self.bit_depth = bit_depth
        self.patches = []
        self.weights = []
        t0 = time.time()
        rng = random.Random(20260501)
        for e in entries:
            w, h, fidx = int(e["width"]), int(e["height"]), int(e["frame_idx"])
            qp = float(e.get("qp", 160))
            qp_norm = float(min(max(qp, 0.0), 255.0)) / 255.0
            mode_w = 0.65 if e.get("mode") == "RA" else 0.35
            y_gt, cb_gt, cr_gt = read_yuv420p10le_frame(e["gt_yuv"], w, h, fidx)
            y_lr, cb_lr, cr_lr = read_yuv420p10le_frame(e["lr_yuv"], w, h, fidx)
            max_my = max(0, (h - patch_size) // 4)
            max_mx = max(0, (w - patch_size) // 4)
            for _ in range(patches_per_frame):
                y0 = rng.randint(0, max_my) * 4
                x0 = rng.randint(0, max_mx) * 4
                self.patches.append((
                    np.ascontiguousarray(y_gt[y0:y0+patch_size, x0:x0+patch_size]),
                    np.ascontiguousarray(cb_gt[y0//2:(y0+patch_size)//2, x0//2:(x0+patch_size)//2]),
                    np.ascontiguousarray(cr_gt[y0//2:(y0+patch_size)//2, x0//2:(x0+patch_size)//2]),
                    np.ascontiguousarray(y_lr[y0:y0+patch_size, x0:x0+patch_size]),
                    np.ascontiguousarray(cb_lr[y0//2:(y0+patch_size)//2, x0//2:(x0+patch_size)//2]),
                    np.ascontiguousarray(cr_lr[y0//2:(y0+patch_size)//2, x0//2:(x0+patch_size)//2]),
                    qp_norm,
                ))
                self.weights.append(mode_w)
        print(f"Pre-loaded {len(self.patches)} uint16 YUV+QP patches into RAM in {time.time()-t0:.1f}s", flush=True)

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, index):
        y_gt, cb_gt, cr_gt, y_lr, cb_lr, cr_lr, qp_norm = self.patches[index]
        if random.random() < 0.5:
            y_gt, y_lr = np.flip(y_gt, 1), np.flip(y_lr, 1)
            cb_gt, cb_lr = np.flip(cb_gt, 1), np.flip(cb_lr, 1)
            cr_gt, cr_lr = np.flip(cr_gt, 1), np.flip(cr_lr, 1)
        if random.random() < 0.5:
            y_gt, y_lr = np.flip(y_gt, 0), np.flip(y_lr, 0)
            cb_gt, cb_lr = np.flip(cb_gt, 0), np.flip(cb_lr, 0)
            cr_gt, cr_lr = np.flip(cr_gt, 0), np.flip(cr_lr, 0)
        scale = 1.0 / float(1 << self.bit_depth)
        f32 = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).unsqueeze(0) * scale
        ps4 = self.patch_size // 4
        sc = torch.full((1, ps4, ps4), qp_norm, dtype=torch.float32)
        sk = torch.zeros((1,), dtype=torch.int64)
        return f32(y_gt), f32(cb_gt), f32(cr_gt), f32(y_lr), f32(cb_lr), f32(cr_lr), sc, sk


def train_baseline(name, model, ds, steps_s1=5500, steps_s2=8000, batch_size=32, lr1=8e-4, lr2=1.5e-4):
    t0 = time.time()
    set_seed(20260501)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== Training {name} | params={n_params:,} | MACs/px={model.nominal_macs_per_px():.1f} | steps={steps_s2} ===", flush=True)

    sampler = WeightedRandomSampler(ds.weights, num_samples=steps_s2 * batch_size, replacement=True)
    loader = DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=0, pin_memory=True, drop_last=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr1, weight_decay=1e-4)
    use_bf16 = torch.cuda.is_bf16_supported() and ("L4" in torch.cuda.get_device_name(0) or "A100" in torch.cuda.get_device_name(0))
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))
    ema = ModelEMA(model, decay=0.999)
    it = iter(loader)

    for step in range(1, steps_s2 + 1):
        if step <= steps_s1:
            p = min(1.0, max(0.0, (step - 400) / max(1, steps_s1 - 400))) if step > 400 else 0.0
            lr = lr1 * (step / 400.0) if step <= 400 else (lr1 * 0.1 + 0.5 * (lr1 * 0.9) * (1.0 + math.cos(math.pi * p)))
        else:
            p = (step - steps_s1) / max(1, steps_s2 - steps_s1)
            lr = lr2 * 0.1 + 0.5 * (lr2 * 0.9) * (1.0 + math.cos(math.pi * p))
        for pg in opt.param_groups:
            pg["lr"] = lr

        y_gt, cb_gt, cr_gt, y_lr, cb_lr, cr_lr, sc, sk = [x.to(device, non_blocking=True) for x in next(it)]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            (dy, dcb, dcr), _ = model(y_lr, cb_lr, cr_lr, sc, sk)
            y_p, cb_p, cr_p = y_lr + dy, cb_lr + dcb, cr_lr + dcr
            loss = (
                (2.0 / 3.0) * charbonnier_loss(y_p, y_gt)
                + (1.0 / 6.0) * charbonnier_loss(cb_p, cb_gt)
                + (1.0 / 6.0) * charbonnier_loss(cr_p, cr_gt)
                + 0.05 * sobel_gradient_loss(y_p, y_gt)
            )
            if step > steps_s1:
                loss = loss + 0.02 * analytical_3scale_ms_ssim_loss(y_p, y_gt)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        ema.update(model)

        if step % 1000 == 0 or step == steps_s2:
            print(f"  [{name}] step {step}/{steps_s2} | loss={loss.item():.5f} | lr={lr:.2e} | {time.time()-t0:.1f}s", flush=True)

    out_path = OUT_DIR / f"{name}_ema.pt"
    torch.save(ema.shadow.state_dict(), out_path)
    return ema.shadow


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
def eval_bdrate_all(net, records):
    net.eval()
    grouped = defaultdict(list)
    for r in records:
        grouped[(r["mode"], r["cls"], r["name"])].append(r)

    per_mode_cls = defaultdict(lambda: defaultdict(list))
    for (mode, cls, seq), recs in sorted(grouped.items()):
        recs = sorted(recs, key=lambda x: x["qp"])
        r_anc, r_enh, y_a, y_e, ap_a, ap_e = [], [], [], [], [], []
        for r in recs:
            fps, nfr = float(r.get("fps", 30.0)), int(r["frames"])
            kbps_anc = compute_total_bitrate_kbps(r["obu_path"], nfr, fps, include_obu_metadata=False)
            rdo_margin = compute_dyadic_rdo_mse_margin(int(r["qp"]), int(r["w"]), int(r["h"]), bit_depth=10, metadata_bytes=2)
            my_a, mcb_a, mcr_a, my_e, mcb_e, mcr_e, etas = [], [], [], [], [], [], []
            for fidx in range(nfr):
                gt_t, lr_t, sc, sk = load_frame_tensors(r, fidx)
                delta_t = infer_frame(net, lr_t, sc, sk)
                eta, (ky, kcb, kcr) = solve_closed_form_dyadic_scale(
                    gt_t, lr_t, delta_t, bit_depth=10, strict_per_plane=True, rdo_mse_margin=rdo_margin
                )
                wy, wcb, wcr = (ky / 8.0, kcb / 8.0, kcr / 8.0) if eta == 1 else (0.0, 0.0, 0.0)
                etas.append(eta)
                out_y = dyadic_clamp_and_round(lr_t[0] + wy * delta_t[0], 10)
                out_cb = dyadic_clamp_and_round(lr_t[1] + wcb * delta_t[1], 10)
                out_cr = dyadic_clamp_and_round(lr_t[2] + wcr * delta_t[2], 10)
                gu = (to_u16(gt_t[0]), to_u16(gt_t[1]), to_u16(gt_t[2]))
                lu = (to_u16(lr_t[0]), to_u16(lr_t[1]), to_u16(lr_t[2]))
                eu = (to_u16(out_y), to_u16(out_cb), to_u16(out_cr))
                my_a.append(np.mean((gu[0].astype(np.float64) - lu[0].astype(np.float64)) ** 2))
                mcb_a.append(np.mean((gu[1].astype(np.float64) - lu[1].astype(np.float64)) ** 2))
                mcr_a.append(np.mean((gu[2].astype(np.float64) - lu[2].astype(np.float64)) ** 2))
                my_e.append(np.mean((gu[0].astype(np.float64) - eu[0].astype(np.float64)) ** 2))
                mcb_e.append(np.mean((gu[1].astype(np.float64) - eu[1].astype(np.float64)) ** 2))
                mcr_e.append(np.mean((gu[2].astype(np.float64) - eu[2].astype(np.float64)) ** 2))
            meta_bytes = compute_sequence_metadata_bytes(etas, active_frame_bytes=2)
            obu_bytes = Path(r["obu_path"]).stat().st_size
            kbps_enh = ((obu_bytes + meta_bytes) * 8.0 * fps) / (max(nfr, 1) * 1000.0)
            psnr = lambda m: 10.0 * math.log10((1023.0 ** 2) / max(m, 1e-12))
            r_anc.append(kbps_anc); r_enh.append(kbps_enh)
            y_a.append(psnr(np.mean(my_a))); y_e.append(psnr(np.mean(my_e)))
            ap_a.append(psnr((2/3)*np.mean(my_a) + (1/6)*np.mean(mcb_a) + (1/6)*np.mean(mcr_a)))
            ap_e.append(psnr((2/3)*np.mean(my_e) + (1/6)*np.mean(mcb_e) + (1/6)*np.mean(mcr_e)))
        bdy = bd_rate_pchip(r_anc, y_a, r_enh, y_e)
        bdap = bd_rate_pchip(r_anc, ap_a, r_enh, ap_e)
        if bdy is not None and bdap is not None:
            per_mode_cls[mode][cls].append((bdy, bdap))

    summary = {}
    for mode, cmap in per_mode_cls.items():
        all_y, all_ap = [], []
        summary[mode] = {}
        for cls, vals in sorted(cmap.items()):
            summary[mode][cls] = {"Y": float(np.mean([v[0] for v in vals])), "APSNR": float(np.mean([v[1] for v in vals]))}
            all_y.extend([v[0] for v in vals])
            all_ap.extend([v[1] for v in vals])
        summary[mode]["Overall"] = {"Y": float(np.mean(all_y)), "APSNR": float(np.mean(all_ap))}
    return summary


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


@torch.no_grad()
def eval_perceptual_gate_ablation(bal_net, test_records):
    """D07-01: Compare MSE-only gate vs Perceptual-Aware (MSE + VMAF-NEG >= 0) gate on Tier-BAL-S across all RA streams."""
    print("\n=== D07-01: Perceptual-Aware RDO Gate Ablation on Tier-BAL-S (RA, libvmaf 3.2.0) ===", flush=True)
    bal_net.eval()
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
                    delta_t = infer_frame(bal_net, lr_t, sc, sk)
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

                # Write MSE-gated YUV and run libvmaf on anchor & MSE-gated
                mse_yuv = tmpd / f"{seq}_q{r['qp']}_mse.yuv"
                with open(mse_yuv, "wb") as f:
                    for fr in mse_frames:
                        for pl in fr:
                            f.write(pl.tobytes())
                vf_a = run_vmaf_per_frame(r["gt_yuv"], r["lr_yuv"], w, h)
                vf_m = run_vmaf_per_frame(r["gt_yuv"], mse_yuv, w, h)

                # Perceptual-Aware RDO Gate: enable frame iff MSE-gate==1 AND VMAF-NEG_enh >= VMAF-NEG_anc
                etas_perc = []
                perc_frames = []
                for fidx in range(nfr):
                    vneg_a = vf_a[fidx]["metrics"]["vmaf_neg"]
                    vneg_m = vf_m[fidx]["metrics"]["vmaf_neg"]
                    if etas_mse[fidx] == 1 and vneg_m >= vneg_a:
                        etas_perc.append(1)
                        perc_frames.append(mse_frames[fidx])
                    else:
                        etas_perc.append(0)
                        perc_frames.append(lr_frames[fidx])

                # Compute exact aggregated metrics for anchor, mse-gate, perc-gate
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

            for tag, r_cur, m_cur, dst in [("MSE", r_mse, metrics_m, res_mse), ("PERC", r_perc, metrics_p, res_perc)]:
                entry = {}
                for mk in ["APSNR", "vmaf", "vmaf_neg", "float_ssim", "ciede2000"]:
                    bd = bd_rate_pchip(r_anc, metrics_a[mk], r_cur, m_cur[mk])
                    entry[mk] = bd
                entry["cambi"] = float(np.mean(m_cur["cambi"]) - np.mean(metrics_a["cambi"]))
                dst[cls].append(entry)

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

    return {"mse_gate": summarize(res_mse), "perc_gate": summarize(res_perc)}


def main():
    train_entries = json.loads((DATA_ROOT / "train_manifest.json").read_text())
    test_records = json.loads((DATA_ROOT / "test_records.json").read_text())
    print(f"Loaded {len(train_entries)} train entries, {len(test_records)} test streams.", flush=True)

    results = {}

    ds = FastYUVQPDataset(train_entries, patch_size=256, patches_per_frame=4, bit_depth=10)
    s1, s2 = (5500, 8000)

    # 1. Baseline A: NAFNet-Light (~14.5 kMACs/px)
    naf = NAFNetLightPPF(c=32, num_blocks=8)
    naf_ema = train_baseline("NAFNet-Light", naf, ds, steps_s1=s1, steps_s2=s2)
    results["NAFNet-Light"] = {
        "params": sum(p.numel() for p in naf_ema.parameters()),
        "macs_per_px": naf_ema.nominal_macs_per_px(),
        "bdrate": eval_bdrate_all(naf_ema, test_records),
    }
    print("NAFNet-Light Overall:", {m: v["Overall"] for m, v in results["NAFNet-Light"]["bdrate"].items()}, flush=True)
    del naf, naf_ema; gc.collect(); torch.cuda.empty_cache()

    # 2. Baseline B: VVC-LOP-Style (~16.3 kMACs/px)
    lop = VVCLOPStylePPF(c=24, num_blocks=6)
    lop_ema = train_baseline("VVC-LOP-Style", lop, ds, steps_s1=s1, steps_s2=s2)
    results["VVC-LOP-Style"] = {
        "params": sum(p.numel() for p in lop_ema.parameters()),
        "macs_per_px": lop_ema.nominal_macs_per_px(),
        "bdrate": eval_bdrate_all(lop_ema, test_records),
    }
    print("VVC-LOP-Style Overall:", {m: v["Overall"] for m, v in results["VVC-LOP-Style"]["bdrate"].items()}, flush=True)
    del lop, lop_ema, ds; gc.collect(); torch.cuda.empty_cache()

    # 3. D07-01: Perceptual-Aware RDO Gate Ablation on ALREADY-TRAINED Tier-BAL-S
    bal = build_tier_model("Tier-BAL-S", deploy=True).to(device)
    bal.load_state_dict(torch.load(RUNS_DIR / "Tier-BAL-S" / "folded_fp32.pt", map_location=device))
    results["perc_gate_ablation"] = eval_perceptual_gate_ablation(bal, test_records)
    print("D07-01 Perceptual Gate Summary:", json.dumps(results["perc_gate_ablation"], indent=2), flush=True)

    out_json = OUT_DIR / "baselines_and_perc_results.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"SAVED {out_json}", flush=True)


if __name__ == "__main__":
    main()
