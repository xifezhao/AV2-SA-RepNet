#!/usr/bin/env python3
"""
Production IEEE TCSVT Full-Scale Trainer for AV2-SA-RepNet.

Features:
  1. Reads configs/tcsvt_full_training.yaml (full convergence K1/K2/K3 per tier).
  2. Bounded LRU-cached on-disk Dataset (supports 200+ BVI-DVC + SCC clips without RAM OOM).
  3. RA/AI/SCC balanced sampling + Stage 2/3 15% cpu-used=0 mixing.
  4. Exponential Moving Average (EMA) weights + NF-Init + cosine warmup.
  5. Resume-safe periodic checkpointing every 5,000 steps.
  6. 64-batch P99.9 static activation calibration + Stage 3 strict FP32 QAT
     with post-step L1 Theorem 1 projection + .av2rep binary export.

Usage:
    python3 av2_sa_repnet/scripts/train_full_tcsvt.py \
        --config av2_sa_repnet/configs/tcsvt_full_training.yaml \
        --tier Tier-BAL-S \
        --manifest ./datasets_tcsvt_full/train_manifest_full.json \
        --out-dir ./runs_tcsvt_full
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from av2_repnet.data.mi4_format import read_mi4_frame
from av2_repnet.data.yuv_io import read_yuv420p10le_frame
from av2_repnet.models.av2_sa_repnet import build_tier_model
from av2_repnet.models.syntax_manifold import (
    AV2_BSIZE_DIMS,
    CATEGORICAL_EMBEDDING_SPEC,
    build_continuous_syntax_tensor,
)
from av2_repnet.quantization.export_int_weights import export_av2rep_binary
from av2_repnet.quantization.p999_calibrator import P999StaticCalibrator
from av2_repnet.quantization.qat_wrapper import QuantizedAV2SARepNet
from av2_repnet.training.losses import (
    analytical_3scale_ms_ssim_loss,
    charbonnier_loss,
    p999_simplegate_range_loss,
    sobel_gradient_loss,
)

DIM_TO_IDX = {d: i for i, d in enumerate(AV2_BSIZE_DIMS)}
BSIZE_TRANSPOSE_LUT = np.arange(len(AV2_BSIZE_DIMS), dtype=np.int32)
for _i, (_w, _h) in enumerate(AV2_BSIZE_DIMS):
    if (_h, _w) in DIM_TO_IDX:
        BSIZE_TRANSPOSE_LUT[_i] = DIM_TO_IDX[(_h, _w)]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_lr(step: int, total: int, lr_s: float, lr_e: float, warmup: int = 0) -> float:
    if warmup > 0 and step <= warmup:
        return lr_s * (step / float(warmup))
    p = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
    return lr_e + 0.5 * (lr_s - lr_e) * (1.0 + math.cos(math.pi * p))


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for sp, mp in zip(self.shadow.parameters(), model.parameters()):
            sp.data.mul_(d).add_(mp.data, alpha=1.0 - d)
        for sb, mb in zip(self.shadow.buffers(), model.buffers()):
            sb.copy_(mb)


class LRUCachedAV2Dataset(Dataset):
    """Memory-bounded on-disk dataset for 200+ BVI-DVC + SCC sequences."""

    def __init__(
        self,
        entries: List[Dict],
        patch_size: int = 256,
        bit_depth: int = 10,
        augment: bool = True,
        lru_capacity: int = 512,
    ) -> None:
        self.entries = entries
        self.patch_size = patch_size
        self.bit_depth = bit_depth
        self.augment = augment
        self.lru_capacity = lru_capacity
        self._cache: OrderedDict[int, Tuple] = OrderedDict()

    def __len__(self) -> int:
        return len(self.entries)

    def _load_item(self, idx: int) -> Tuple:
        if idx in self._cache:
            self._cache.move_to_end(idx)
            return self._cache[idx]
        e = self.entries[idx]
        w, h, fidx = int(e["width"]), int(e["height"]), int(e["frame_idx"])
        y_gt, cb_gt, cr_gt = read_yuv420p10le_frame(e["gt_yuv"], w, h, fidx)
        y_lr, cb_lr, cr_lr = read_yuv420p10le_frame(e["lr_yuv"], w, h, fidx)
        mi = read_mi4_frame(e["mi4_npz"])
        s_cont = build_continuous_syntax_tensor(mi, bit_depth=self.bit_depth).astype(np.float32)
        s_cat = np.stack(
            [np.clip(mi[name], 0, vocab - 1).astype(np.int64) for (name, vocab, _) in CATEGORICAL_EMBEDDING_SPEC],
            axis=0,
        )
        item = (y_gt, cb_gt, cr_gt, y_lr, cb_lr, cr_lr, s_cont, s_cat, w, h)
        self._cache[idx] = item
        if len(self._cache) > self.lru_capacity:
            self._cache.popitem(last=False)
        return item

    def __getitem__(self, index: int):
        y_gt, cb_gt, cr_gt, y_lr, cb_lr, cr_lr, s_cont, s_cat, w, h = self._load_item(index)
        ps = self.patch_size
        my_max = max(0, (h - ps) // 4)
        mx_max = max(0, (w - ps) // 4)
        my = random.randint(0, my_max) if self.augment else my_max // 2
        mx = random.randint(0, mx_max) if self.augment else mx_max // 2
        y0, x0, ps4 = my * 4, mx * 4, ps // 4

        y_gt = y_gt[y0 : y0 + ps, x0 : x0 + ps]
        y_lr = y_lr[y0 : y0 + ps, x0 : x0 + ps]
        cb_gt = cb_gt[y0 // 2 : (y0 + ps) // 2, x0 // 2 : (x0 + ps) // 2]
        cr_gt = cr_gt[y0 // 2 : (y0 + ps) // 2, x0 // 2 : (x0 + ps) // 2]
        cb_lr = cb_lr[y0 // 2 : (y0 + ps) // 2, x0 // 2 : (x0 + ps) // 2]
        cr_lr = cr_lr[y0 // 2 : (y0 + ps) // 2, x0 // 2 : (x0 + ps) // 2]
        sc = s_cont[:, my : my + ps4, mx : mx + ps4]
        sk = s_cat[:, my : my + ps4, mx : mx + ps4]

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
                sc = np.rot90(sc, 1, axes=(1, 2))
                sk = np.rot90(sk, 1, axes=(1, 2)).copy()
                sk[0] = BSIZE_TRANSPOSE_LUT[sk[0]]
                sk[1] = BSIZE_TRANSPOSE_LUT[sk[1]]

        scale = 1.0 / float(1 << self.bit_depth)
        to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).unsqueeze(0) * scale
        return (
            to_t(y_lr), to_t(cb_lr), to_t(cr_lr),
            torch.from_numpy(np.ascontiguousarray(sc, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(sk, dtype=np.int64)),
            to_t(y_gt), to_t(cb_gt), to_t(cr_gt),
        )


def build_balanced_sampler(entries: List[Dict], ra_weight: float, scc_weight: float, cpu0_mix: float) -> WeightedRandomSampler:
    weights = []
    for e in entries:
        w = ra_weight if e.get("mode", "RA") == "RA" else (1.0 - ra_weight)
        if e.get("is_scc", False):
            w *= 1.0 + scc_weight * 3.0
        if cpu0_mix > 0.0 and int(e.get("cpu_used", 4)) == 0:
            w *= 1.0 + cpu0_mix * 5.0
        weights.append(max(w, 1e-4))
    return WeightedRandomSampler(weights=weights, num_samples=max(len(entries), 10000), replacement=True)


def compute_loss(pred, gt, stage: int, cfg_loss: Dict, gates=None, s_u_list=None) -> torch.Tensor:
    py, pcb, pcr = pred
    gy, gcb, gcr = gt
    l_mse = (2.0 / 3.0) * F.mse_loss(py, gy) + (1.0 / 6.0) * F.mse_loss(pcb, gcb) + (1.0 / 6.0) * F.mse_loss(pcr, gcr)
    eps = float(cfg_loss["charbonnier_eps"])
    l_ch = (2.0 / 3.0) * charbonnier_loss(py, gy, eps) + (1.0 / 6.0) * charbonnier_loss(pcb, gcb, eps) + (1.0 / 6.0) * charbonnier_loss(pcr, gcr, eps)
    l_grad = sobel_gradient_loss(py, gy)
    total = float(cfg_loss["w_mse"]) * l_mse + float(cfg_loss["w_charbonnier"]) * l_ch + float(cfg_loss["w_sobel_norm"]) * l_grad
    if stage >= 2:
        total = total + float(cfg_loss["w_ms_ssim_stage2"]) * analytical_3scale_ms_ssim_loss(py, gy)
    if stage >= 3 and gates is not None and s_u_list is not None:
        total = total + float(cfg_loss["w_p999_gate_stage3"]) * p999_simplegate_range_loss(gates, s_u_list)
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--tier", type=str, required=True, choices=["Tier-Micro-S", "Tier-UL-S", "Tier-BAL-S", "Tier-HQ-S"])
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    tcfg = cfg["tiers"][args.tier]
    dl_cfg = cfg["data_loader"]
    enc_cfg = cfg["corpus"]["encoding"]
    loss_cfg = cfg["loss"]
    q_cfg = cfg["quantization"]

    set_seed(int(cfg["experiment"]["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.out_dir / args.tier
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = json.loads(args.manifest.read_text())
    ds = LRUCachedAV2Dataset(
        entries,
        patch_size=int(dl_cfg["patch_size"]),
        bit_depth=int(cfg["experiment"]["bit_depth"]),
        augment=True,
        lru_capacity=int(dl_cfg["lru_frame_cache_size"]),
    )

    model = build_tier_model(args.tier, deploy=False).to(device)
    for blk in model.blocks:
        blk.pw2.weight.data.mul_(0.2)
        blk.pw2.bias.data.zero_()
    ema = ModelEMA(model, decay=float(tcfg["ema_decay"]))

    folded_ckpt = out_dir / "stage2_folded_fp32.pt"
    if folded_ckpt.exists():
        print(f"[RESUME] Loading folded Stage-2 checkpoint: {folded_ckpt}")
        model.switch_to_deploy()
        model.load_state_dict(torch.load(folded_ckpt, map_location=device))
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        k1, k2 = int(tcfg["k1_steps"]), int(tcfg["k2_steps"])
        stages = [
            (1, k1, float(tcfg["lr_s1_start"]), float(tcfg["lr_s1_end"]), 0.0, int(tcfg["warmup_steps"])),
            (2, k2 - k1, float(tcfg["lr_s2_start"]), float(tcfg["lr_s2_end"]), float(enc_cfg["stage23_cpu0_mix_ratio"]), 0),
        ]
        accum = int(dl_cfg["grad_accum_steps"])
        bs = int(dl_cfg["batch_size"])
        ckpt_every = int(cfg["experiment"]["checkpoint_every_steps"])

        for st, n_steps, lr_s, lr_e, mix, wu in stages:
            st_ckpt = out_dir / f"stage{st}_fp32.pt"
            if st_ckpt.exists():
                print(f"[SKIP] Stage {st} already completed: {st_ckpt}")
                model.load_state_dict(torch.load(st_ckpt, map_location=device))
                ema = ModelEMA(model, decay=float(tcfg["ema_decay"]))
                continue

            sampler = build_balanced_sampler(entries, float(enc_cfg["ra_sampling_weight"]), float(enc_cfg["scc_sampling_weight"]), mix)
            loader = DataLoader(ds, batch_size=bs, sampler=sampler, num_workers=int(dl_cfg["num_workers"]), pin_memory=True, drop_last=True)
            opt = torch.optim.AdamW(model.parameters(), lr=lr_s, betas=(0.9, 0.999), weight_decay=1e-4)

            start_step = 0
            res_ckpt = out_dir / f"stage{st}_resume.pt"
            if res_ckpt.exists():
                state = torch.load(res_ckpt, map_location=device)
                model.load_state_dict(state["model"])
                ema.shadow.load_state_dict(state["ema"])
                opt.load_state_dict(state["opt"])
                start_step = int(state["step"])
                print(f"[RESUME] Stage {st} from step {start_step}/{n_steps}")

            model.train()
            it = iter(loader)
            t0 = time.time()
            for step in range(start_step + 1, n_steps + 1):
                lr_now = cosine_lr(step, n_steps, lr_s, lr_e, warmup=wu)
                for pg in opt.param_groups:
                    pg["lr"] = lr_now
                opt.zero_grad(set_to_none=True)
                loss_val = 0.0
                for _ in range(accum):
                    try:
                        batch = next(it)
                    except StopIteration:
                        it = iter(loader)
                        batch = next(it)
                    y_lr, cb_lr, cr_lr, sc, sk, y_gt, cb_gt, cr_gt = [t.to(device, non_blocking=True) for t in batch]
                    (dy, dcb, dcr), _ = model(y_lr, cb_lr, cr_lr, sc, sk)
                    loss = compute_loss((y_lr + dy, cb_lr + dcb, cr_lr + dcr), (y_gt, cb_gt, cr_gt), stage=st, cfg_loss=loss_cfg) / accum
                    loss.backward()
                    loss_val += loss.item()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ema.update(model)

                if step % 500 == 0 or step == n_steps:
                    dt = max(time.time() - t0, 1e-6)
                    print(f"[{args.tier} S{st}] {step}/{n_steps} lr={lr_now:.2e} loss={loss_val:.5f} ({(step - start_step)/dt:.1f} it/s)", flush=True)
                if step % ckpt_every == 0:
                    torch.save({"step": step, "model": model.state_dict(), "ema": ema.shadow.state_dict(), "opt": opt.state_dict()}, res_ckpt)

            model.load_state_dict(ema.shadow.state_dict())
            torch.save(model.state_dict(), st_ckpt)

        model.switch_to_deploy()
        torch.save(model.state_dict(), folded_ckpt)

    # P99.9 Calibration (64 batches)
    gc.collect()
    torch.cuda.empty_cache()
    ds.augment = False
    calib_loader = DataLoader(ds, batch_size=8, shuffle=True, num_workers=0)
    calib_batches = []
    for i, b in enumerate(calib_loader):
        calib_batches.append(b)
        if i + 1 >= int(q_cfg["p999_calib_batches"]):
            break
    calibrator = P999StaticCalibrator(bit_depth=int(cfg["experiment"]["bit_depth"]))
    frozen_scales = calibrator.calibrate(model, calib_batches, device=device)
    (out_dir / "frozen_p999_scales.json").write_text(json.dumps(frozen_scales, indent=2))
    del calib_batches, calib_loader, calibrator
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 3: Strict FP32 QAT + Post-Step L1 Theorem 1 Projection
    if bool(q_cfg["stage3_disable_tf32"]):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    qmodel = QuantizedAV2SARepNet(model, frozen_scales, regime=str(q_cfg["regime"]), bit_depth=int(cfg["experiment"]["bit_depth"])).to(device)
    s_u_list = [frozen_scales[f"blk{i}_pw1_out"] for i in range(model.num_blocks)]
    n_s3 = int(tcfg["k3_steps"]) - int(tcfg["k2_steps"])
    ds.augment = True
    sampler = build_balanced_sampler(entries, float(enc_cfg["ra_sampling_weight"]), float(enc_cfg["scc_sampling_weight"]), float(enc_cfg["stage23_cpu0_mix_ratio"]))
    loader = DataLoader(ds, batch_size=int(dl_cfg["batch_size"]), sampler=sampler, num_workers=int(dl_cfg["num_workers"]), pin_memory=True, drop_last=True)
    opt = torch.optim.AdamW(qmodel.model.parameters(), lr=float(tcfg["lr_s3_start"]), betas=(0.9, 0.999), weight_decay=1e-4)

    qmodel.train()
    it = iter(loader)
    t0 = time.time()
    for step in range(1, n_s3 + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        lr_now = cosine_lr(step, n_s3, float(tcfg["lr_s3_start"]), float(tcfg["lr_s3_end"]))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        y_lr, cb_lr, cr_lr, sc, sk, y_gt, cb_gt, cr_gt = [t.to(device, non_blocking=True) for t in batch]
        opt.zero_grad(set_to_none=True)
        (dy, dcb, dcr), gates = qmodel(y_lr, cb_lr, cr_lr, sc, sk, return_gate_inputs=True)
        loss = compute_loss((y_lr + dy, cb_lr + dcb, cr_lr + dcr), (y_gt, cb_gt, cr_gt), stage=3, cfg_loss=loss_cfg, gates=gates, s_u_list=s_u_list)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(qmodel.model.parameters(), 1.0)
        opt.step()
        if bool(q_cfg["enforce_theorem1_l1_projection"]):
            qmodel.apply_post_step_l1_projection()
        if step % 500 == 0 or step == n_s3:
            dt = max(time.time() - t0, 1e-6)
            print(f"[{args.tier} S3-QAT] {step}/{n_s3} lr={lr_now:.2e} loss={loss.item():.5f} ({step/dt:.1f} it/s)", flush=True)

    torch.save(qmodel.model.state_dict(), out_dir / "stage3_qat_folded.pt")
    av2rep_path = out_dir / f"{args.tier}.av2rep"
    margin = export_av2rep_binary(qmodel, av2rep_path)
    (out_dir / "theorem1_margin.json").write_text(json.dumps(margin, indent=2))
    print(f"[{args.tier} DONE] Exported {av2rep_path} | Theorem 1 Margin: {margin}", flush=True)


if __name__ == "__main__":
    main()
