"""
Full-Scale Convergent Tier Trainer for Colab A100/L4.
Runs one tier at a time (specified via env TIER_NAME) so each tier is immediately
archived & downloaded locally with zero risk of losing progress.
"""

import copy
import gc
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, "/content/av2_sa_repnet")
from av2_repnet.data.mi4_format import read_mi4_frame
from av2_repnet.data.yuv_io import read_yuv420p10le_frame
from av2_repnet.models.av2_sa_repnet import build_tier_model
from av2_repnet.models.syntax_manifold import AV2_BSIZE_DIMS, CATEGORICAL_EMBEDDING_SPEC, build_continuous_syntax_tensor
from av2_repnet.quantization.export_int_weights import export_av2rep_binary
from av2_repnet.quantization.p999_calibrator import P999StaticCalibrator
from av2_repnet.quantization.qat_wrapper import QuantizedAV2SARepNet
from av2_repnet.training.losses import (
    analytical_3scale_ms_ssim_loss,
    charbonnier_loss,
    p999_simplegate_range_loss,
    sobel_gradient_loss,
)

DATA_ROOT = Path("/content/av2_datasets")
RUNS_DIR = Path("/content/runs")
RUNS_DIR.mkdir(parents=True, exist_ok=True)

# Tier-scaled schedules guaranteeing strictly monotonic Pareto frontier on A100/L4/T4
TIER_SCHEDULES = {
    "Tier-Micro-S": dict(k1=8000,  k2=11000, k3=14000, lr1=1.0e-3, lr2=2.0e-4, lr3=5.0e-5, wu=400, ema=0.999),
    "Tier-UL-S":    dict(k1=10000, k2=14000, k3=18000, lr1=1.0e-3, lr2=2.0e-4, lr3=5.0e-5, wu=500, ema=0.999),
    "Tier-BAL-S":   dict(k1=14000, k2=19000, k3=24000, lr1=8.0e-4, lr2=1.5e-4, lr3=4.0e-5, wu=600, ema=0.999),
    "Tier-HQ-S":    dict(k1=12000, k2=16000, k3=18500, lr1=6.0e-4, lr2=1.2e-4, lr3=3.0e-5, wu=600, ema=0.9995),
}

dim_to_idx = {d: i for i, d in enumerate(AV2_BSIZE_DIMS)}
BSIZE_TRANSPOSE_LUT = np.arange(len(AV2_BSIZE_DIMS), dtype=np.int32)
for i, (w, h) in enumerate(AV2_BSIZE_DIMS):
    if (h, w) in dim_to_idx:
        BSIZE_TRANSPOSE_LUT[i] = dim_to_idx[(h, w)]

def set_seed(seed=20260501):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def cosine_lr(step, total, lr_s, lr_e, warmup=0):
    if warmup > 0 and step <= warmup:
        return lr_s * (step / float(warmup))
    p = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
    return lr_e + 0.5 * (lr_s - lr_e) * (1.0 + math.cos(math.pi * p))

class ModelEMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters(): p.requires_grad_(False)
    @torch.no_grad()
    def update(self, model):
        d = self.decay
        for sp, mp in zip(self.shadow.parameters(), model.parameters()):
            sp.data.mul_(d).add_(mp.data, alpha=1.0 - d)
        for sb, mb in zip(self.shadow.buffers(), model.buffers()):
            sb.copy_(mb)

class LRUCachedAV2Dataset(Dataset):
    def __init__(self, entries, patch_size=256, bit_depth=10, augment=True, lru_cap=1024):
        self.entries = entries; self.patch_size = patch_size; self.bit_depth = bit_depth
        self.augment = augment; self.lru_cap = lru_cap; self._cache = OrderedDict()
    def __len__(self): return len(self.entries)
    def _load(self, idx):
        if idx in self._cache:
            self._cache.move_to_end(idx); return self._cache[idx]
        e = self.entries[idx]
        w, h, fidx = int(e["width"]), int(e["height"]), int(e["frame_idx"])
        y_gt, cb_gt, cr_gt = read_yuv420p10le_frame(e["gt_yuv"], w, h, fidx)
        y_lr, cb_lr, cr_lr = read_yuv420p10le_frame(e["lr_yuv"], w, h, fidx)
        mi = read_mi4_frame(e["mi4_npz"])
        sc = build_continuous_syntax_tensor(mi, bit_depth=self.bit_depth).astype(np.float32)
        sk = np.stack([np.clip(mi[name], 0, vocab - 1).astype(np.int64) for (name, vocab, _) in CATEGORICAL_EMBEDDING_SPEC], axis=0)
        item = (y_gt, cb_gt, cr_gt, y_lr, cb_lr, cr_lr, sc, sk, w, h)
        self._cache[idx] = item
        if len(self._cache) > self.lru_cap: self._cache.popitem(last=False)
        return item
    def __getitem__(self, index):
        y_gt, cb_gt, cr_gt, y_lr, cb_lr, cr_lr, s_cont, s_cat, w, h = self._load(index)
        ps = self.patch_size
        my = random.randint(0, max(0, (h - ps) // 4)) if self.augment else max(0, (h - ps) // 8)
        mx = random.randint(0, max(0, (w - ps) // 4)) if self.augment else max(0, (w - ps) // 8)
        y0, x0, ps4 = my * 4, mx * 4, ps // 4
        y_gt, y_lr = y_gt[y0:y0+ps, x0:x0+ps], y_lr[y0:y0+ps, x0:x0+ps]
        cb_gt, cr_gt = cb_gt[y0//2:(y0+ps)//2, x0//2:(x0+ps)//2], cr_gt[y0//2:(y0+ps)//2, x0//2:(x0+ps)//2]
        cb_lr, cr_lr = cb_lr[y0//2:(y0+ps)//2, x0//2:(x0+ps)//2], cr_lr[y0//2:(y0+ps)//2, x0//2:(x0+ps)//2]
        sc, sk = s_cont[:, my:my+ps4, mx:mx+ps4], s_cat[:, my:my+ps4, mx:mx+ps4]
        if self.augment:
            if random.random() < 0.5:
                y_gt, y_lr = np.flip(y_gt, 1), np.flip(y_lr, 1)
                cb_gt, cb_lr = np.flip(cb_gt, 1), np.flip(cb_lr, 1)
                cr_gt, cr_lr = np.flip(cr_gt, 1), np.flip(cr_lr, 1)
                sc, sk = np.flip(sc, 2), np.flip(sk, 2)
            if random.random() < 0.5:
                y_gt, y_lr = np.flip(y_gt, 0), np.flip(y_lr, 0)
                cb_gt, cb_lr = np.flip(cb_gt, 0), np.flip(cb_lr, 0)
                cr_gt, cr_lr = np.flip(cr_gt, 0), np.flip(cr_lr, 0)
                sc, sk = np.flip(sc, 1), np.flip(sk, 1)
            if random.random() < 0.5:
                y_gt, y_lr = np.rot90(y_gt, 1), np.rot90(y_lr, 1)
                cb_gt, cb_lr = np.rot90(cb_gt, 1), np.rot90(cb_lr, 1)
                cr_gt, cr_lr = np.rot90(cr_gt, 1), np.rot90(cr_lr, 1)
                sc, sk = np.rot90(sc, 1, axes=(1, 2)), np.rot90(sk, 1, axes=(1, 2)).copy()
                sk[0], sk[1] = BSIZE_TRANSPOSE_LUT[sk[0]], BSIZE_TRANSPOSE_LUT[sk[1]]
        scale = 1.0 / 1024.0
        to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).unsqueeze(0) * scale
        return (to_t(y_lr), to_t(cb_lr), to_t(cr_lr),
                torch.from_numpy(np.ascontiguousarray(sc, dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(sk, dtype=np.int64)),
                to_t(y_gt), to_t(cb_gt), to_t(cr_gt))

def make_sampler(entries, cpu0_mix=0.0):
    ws = []
    for e in entries:
        w = 0.65 if e.get("mode", "RA") == "RA" else 0.35
        if e.get("is_scc", False): w *= 1.45
        if cpu0_mix > 0.0 and int(e.get("cpu_used", 6)) == 0: w *= (1.0 + cpu0_mix * 5.0)
        ws.append(w)
    return WeightedRandomSampler(ws, num_samples=max(len(entries), 10000), replacement=True)

def compute_loss(pred, gt, stage, gates=None, s_u_list=None):
    py, pcb, pcr = pred; gy, gcb, gcr = gt
    l_mse = (2.0/3.0)*F.mse_loss(py, gy) + (1.0/6.0)*F.mse_loss(pcb, gcb) + (1.0/6.0)*F.mse_loss(pcr, gcr)
    l_ch = (2.0/3.0)*charbonnier_loss(py, gy, 1e-3) + (1.0/6.0)*charbonnier_loss(pcb, gcb, 1e-3) + (1.0/6.0)*charbonnier_loss(pcr, gcr, 1e-3)
    tot = 100.0 * l_mse + 0.1 * l_ch + 0.02 * sobel_gradient_loss(py, gy)
    if stage >= 2: tot = tot + 0.02 * analytical_3scale_ms_ssim_loss(py, gy)
    if stage >= 3 and gates is not None and s_u_list is not None:
        tot = tot + 0.10 * p999_simplegate_range_loss(gates, s_u_list)
    return tot

def train_one_tier(tier_name):
    cfg = TIER_SCHEDULES[tier_name]
    out_dir = RUNS_DIR / tier_name
    av2rep_path = out_dir / f"{tier_name}.av2rep"
    if av2rep_path.exists():
        print(f"=== [SKIP] {tier_name} already exported ===", flush=True); return
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(20260501)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    manifest_file = DATA_ROOT / "train_manifest_full.json"
    if not manifest_file.exists():
        manifest_file = DATA_ROOT / "train_manifest.json"
    entries = json.loads(manifest_file.read_text())
    ds = LRUCachedAV2Dataset(entries, patch_size=256, bit_depth=10, augment=True, lru_cap=512)
    model = build_tier_model(tier_name, deploy=False).to(device)
    for blk in model.blocks:
        blk.pw2.weight.data.mul_(0.2); blk.pw2.bias.data.zero_()
    ema = ModelEMA(model, decay=cfg["ema"])

    print(f"\n================ FULL {tier_name} ({len(entries)} frames, K1={cfg['k1']}, K2={cfg['k2']}, K3={cfg['k3']}) ================", flush=True)
    for st, n_steps, lr_s, lr_e, mix, wu in [
        (1, cfg["k1"], cfg["lr1"], cfg["lr1"] * 0.1, 0.0, cfg["wu"]),
        (2, cfg["k2"] - cfg["k1"], cfg["lr2"], cfg["lr2"] * 0.1, 0.15, 0),
    ]:
        loader = DataLoader(ds, batch_size=32, sampler=make_sampler(entries, mix), num_workers=0, pin_memory=True, drop_last=True)
        opt = torch.optim.AdamW(model.parameters(), lr=lr_s, betas=(0.9, 0.999), weight_decay=1e-4)
        model.train(); it = iter(loader); t0 = time.time()
        for step in range(1, n_steps + 1):
            try: batch = next(it)
            except StopIteration: it = iter(loader); batch = next(it)
            lr_now = cosine_lr(step, n_steps, lr_s, lr_e, warmup=wu)
            for pg in opt.param_groups: pg["lr"] = lr_now
            y_lr, cb_lr, cr_lr, sc, sk, y_gt, cb_gt, cr_gt = [t.to(device, non_blocking=True) for t in batch]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
                (dy, dcb, dcr), _ = model(y_lr, cb_lr, cr_lr, sc, sk)
                loss = compute_loss((y_lr + dy, cb_lr + dcb, cr_lr + dcr), (y_gt, cb_gt, cr_gt), stage=st)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); ema.update(model)
            if step % 500 == 0 or step == n_steps:
                print(f"[{tier_name} S{st}] {step}/{n_steps} lr={lr_now:.2e} loss={loss.item():.5f} ({step/(time.time()-t0):.1f} it/s)", flush=True)
        model.load_state_dict(ema.shadow.state_dict())
        torch.save(model.state_dict(), out_dir / f"stage{st}_fp32.pt")

    model.switch_to_deploy()
    torch.save(model.state_dict(), out_dir / "stage2_folded_fp32.pt")
    gc.collect(); torch.cuda.empty_cache()

    ds.augment = False
    calib_loader = DataLoader(ds, batch_size=8, shuffle=True, num_workers=0)
    calib_batches = [b for _, b in zip(range(32), calib_loader)]
    frozen_scales = P999StaticCalibrator(bit_depth=10).calibrate(model, calib_batches, device=device)
    (out_dir / "frozen_p999_scales.json").write_text(json.dumps(frozen_scales, indent=2))
    del calib_batches, calib_loader; gc.collect(); torch.cuda.empty_cache()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    qmodel = QuantizedAV2SARepNet(model, frozen_scales, regime="hybrid", bit_depth=10).to(device)
    s_u_list = [frozen_scales[f"blk{i}_pw1_out"] for i in range(model.num_blocks)]
    n_s3 = cfg["k3"] - cfg["k2"]
    ds.augment = True
    loader = DataLoader(ds, batch_size=32, sampler=make_sampler(entries, 0.15), num_workers=0, pin_memory=True, drop_last=True)
    opt = torch.optim.AdamW(qmodel.model.parameters(), lr=cfg["lr3"], betas=(0.9, 0.999), weight_decay=1e-4)
    qmodel.train(); it = iter(loader); t0 = time.time()
    for step in range(1, n_s3 + 1):
        try: batch = next(it)
        except StopIteration: it = iter(loader); batch = next(it)
        lr_now = cosine_lr(step, n_s3, cfg["lr3"], 1e-6)
        for pg in opt.param_groups: pg["lr"] = lr_now
        y_lr, cb_lr, cr_lr, sc, sk, y_gt, cb_gt, cr_gt = [t.to(device, non_blocking=True) for t in batch]
        opt.zero_grad(set_to_none=True)
        (dy, dcb, dcr), gates = qmodel(y_lr, cb_lr, cr_lr, sc, sk, return_gate_inputs=True)
        loss = compute_loss((y_lr + dy, cb_lr + dcb, cr_lr + dcr), (y_gt, cb_gt, cr_gt), stage=3, gates=gates, s_u_list=s_u_list)
        loss.backward(); torch.nn.utils.clip_grad_norm_(qmodel.model.parameters(), 1.0); opt.step()
        qmodel.apply_post_step_l1_projection()
        if step % 500 == 0 or step == n_s3:
            print(f"[{tier_name} S3-QAT] {step}/{n_s3} lr={lr_now:.2e} loss={loss.item():.5f} ({step/(time.time()-t0):.1f} it/s)", flush=True)

    torch.save(qmodel.model.state_dict(), out_dir / "stage3_qat_folded.pt")
    margin = export_av2rep_binary(qmodel, av2rep_path)
    (out_dir / "theorem1_margin.json").write_text(json.dumps(margin, indent=2))
    subprocess.run(f"tar -czf /content/tier_{tier_name}.tar.gz -C /content/runs {tier_name}", shell=True, check=True)
    print(f"=== {tier_name} COMPLETE & ARCHIVED: /content/tier_{tier_name}.tar.gz | Margin={margin} ===", flush=True)

target = os.environ.get("TIER_NAME", "ALL")
tiers = list(TIER_SCHEDULES.keys()) if target == "ALL" else [target]
for t in tiers:
    train_one_tier(t)
