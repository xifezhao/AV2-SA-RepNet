"""
End-to-End Three-Stage Trainer for AV2-SA-RepNet (Section IV-E).

Handles:
  - Stage 1 (1..K1):     5-branch over-parameterized training (AdamW, cosine 1e-3 -> 1e-4)
  - Stage 2 (K1+1..K2):  Constrained MS-SSIM refinement (cosine 2e-4 -> 2e-5, 15% cpu0 mix)
  - Boundary k = K2:     Exact linear 5-branch folding -> one-shot P99.9 static calibration
  - Stage 3 (K2+1..K3):  Post-folding Hybrid W8A8/A16 QAT (cosine 5e-5 -> 1e-6) +
                         non-circular L_range + post-step L1 projection on K_fan > 256 layers
  - Final export:        Saves checkpoint, frozen scales JSON, and C++17 .av2rep binary.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from ..models.av2_sa_repnet import build_tier_model
from ..models.ablation_variants import build_ablation_model
from ..data.dataset import AV2PreFGSDataset
from ..quantization.p999_calibrator import P999StaticCalibrator
from ..quantization.qat_wrapper import QuantizedAV2SARepNet
from ..quantization.export_int_weights import export_av2rep_binary
from .losses import AV2ThreeStageLoss


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def cosine_lr(step: int, total_steps: int, lr_start: float, lr_end: float) -> float:
    progress = min(1.0, max(0.0, step / max(1, total_steps)))
    return lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * progress))


def run_training(args: argparse.Namespace) -> None:
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_deterministic_seed(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.ablation:
        model = build_ablation_model(args.ablation, deploy=False).to(device)
    else:
        model = build_tier_model(args.tier, deploy=False).to(device)

    loss_fn = AV2ThreeStageLoss(
        lambda_grad=cfg["losses"]["lambda_grad"],
        alpha_perc=cfg["losses"]["alpha_perc"],
        gamma_qat=cfg["losses"]["gamma_qat"],
        charb_eps=cfg["losses"]["charbonnier_eps"],
    )

    k1 = args.k1 if args.k1 is not None else cfg["stages"]["stage1"]["end_iter"]
    k2 = args.k2 if args.k2 is not None else cfg["stages"]["stage2"]["end_iter"]
    k3 = args.k3 if args.k3 is not None else cfg["stages"]["stage3"]["end_iter"]

    def _make_loader(mix_ratio: float) -> DataLoader:
        ds = AV2PreFGSDataset(
            args.train_manifest,
            patch_size=cfg["patch_size_luma"],
            bit_depth=cfg["bit_depth"],
            augment=True,
            cpu0_mix_ratio=mix_ratio,
        )
        return DataLoader(
            ds,
            batch_size=args.batch_size or cfg["batch_size"],
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True,
        )

    # --- Stage 1 & Stage 2: Floating-Point Over-Parameterized Training ---
    for stage_idx, (n_steps, lr_s, lr_e, mix) in [
        (1, (k1, cfg["stages"]["stage1"]["lr_start"], cfg["stages"]["stage1"]["lr_end"], 0.0)),
        (2, (k2 - k1, cfg["stages"]["stage2"]["lr_start"], cfg["stages"]["stage2"]["lr_end"], 0.15)),
    ]:
        if n_steps <= 0:
            continue
        loader = _make_loader(mix)
        opt = torch.optim.AdamW(
            model.parameters(), lr=lr_s, betas=tuple(cfg["optimizer"]["betas"]),
            weight_decay=cfg["optimizer"]["weight_decay"],
        )
        model.train()
        it = iter(loader)
        for step in range(1, n_steps + 1):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)

            lr_now = cosine_lr(step, n_steps, lr_s, lr_e)
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            y_lr, cb_lr, cr_lr, s_cont, s_cat, y_gt, cb_gt, cr_gt = [t.to(device) for t in batch]
            opt.zero_grad(set_to_none=True)
            (dy, dcb, dcr), _ = model(y_lr, cb_lr, cr_lr, s_cont, s_cat)
            # Unit residual scaling (omega=1, eta=1) & unclipped fidelity gradients
            pred = (y_lr + dy, cb_lr + dcb, cr_lr + dcr)
            loss = loss_fn(pred, (y_gt, cb_gt, cr_gt), stage=stage_idx)
            loss.backward()
            opt.step()

            if step % max(1, args.log_every) == 0 or step == n_steps:
                print(f"[Stage {stage_idx}] step={step}/{n_steps} lr={lr_now:.2e} loss={loss.item():.6f}")

        torch.save(model.state_dict(), out_dir / f"stage{stage_idx}_fp32.pt")

    # --- Transition k = K2: Exact 5-Branch Folding + One-Shot P99.9 Calibration ---
    model.switch_to_deploy()
    torch.save(model.state_dict(), out_dir / "stage2_folded_fp32.pt")

    calib_ds = AV2PreFGSDataset(args.val_manifest or args.train_manifest, augment=False)
    calib_loader = DataLoader(calib_ds, batch_size=8, shuffle=False, num_workers=0)
    calib_batches = []
    for i, b in enumerate(calib_loader):
        calib_batches.append(b)
        if i >= 15:
            break

    calibrator = P999StaticCalibrator(bit_depth=cfg["bit_depth"])
    frozen_scales = calibrator.calibrate(model, calib_batches, device=device)
    with open(out_dir / "frozen_p999_scales.json", "w", encoding="utf-8") as f:
        json.dump(frozen_scales, f, indent=2)

    # --- Stage 3: Post-Folding Hybrid W8A8/A16 QAT + L1 Projection ---
    qmodel = QuantizedAV2SARepNet(model, frozen_scales, regime=args.regime, bit_depth=cfg["bit_depth"]).to(device)
    s_u_list = [frozen_scales[f"blk{i}_pw1_out"] for i in range(model.num_blocks)]
    n_s3 = k3 - k2
    if n_s3 > 0:
        loader = _make_loader(0.15)
        lr_s, lr_e = cfg["stages"]["stage3"]["lr_start"], cfg["stages"]["stage3"]["lr_end"]
        opt = torch.optim.AdamW(
            qmodel.model.parameters(), lr=lr_s, betas=tuple(cfg["optimizer"]["betas"]),
            weight_decay=cfg["optimizer"]["weight_decay"],
        )
        qmodel.train()
        it = iter(loader)
        for step in range(1, n_s3 + 1):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)

            lr_now = cosine_lr(step, n_s3, lr_s, lr_e)
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            y_lr, cb_lr, cr_lr, s_cont, s_cat, y_gt, cb_gt, cr_gt = [t.to(device) for t in batch]
            opt.zero_grad(set_to_none=True)
            (dy, dcb, dcr), gates = qmodel(y_lr, cb_lr, cr_lr, s_cont, s_cat, return_gate_inputs=True)
            pred = (y_lr + dy, cb_lr + dcb, cr_lr + dcr)
            loss = loss_fn(pred, (y_gt, cb_gt, cr_gt), stage=3, gate_inputs=gates, s_u_list=s_u_list)
            loss.backward()
            opt.step()
            # Mandatory post-step floating-point L1 projection for Theorem 1
            qmodel.apply_post_step_l1_projection()

            if step % max(1, args.log_every) == 0 or step == n_s3:
                print(f"[Stage 3 QAT] step={step}/{n_s3} lr={lr_now:.2e} loss={loss.item():.6f}")

    torch.save(qmodel.model.state_dict(), out_dir / "stage3_qat_folded.pt")
    if args.regime == "hybrid":
        margin = export_av2rep_binary(qmodel, out_dir / f"{args.tier or args.ablation}.av2rep")
        with open(out_dir / "theorem1_margin.json", "w", encoding="utf-8") as f:
            json.dump(margin, f, indent=2)
        print(f"[Export] Verified Theorem 1 & exported .av2rep: {margin}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Three-stage trainer for AV2-SA-RepNet (tau=0)")
    p.add_argument("--config", type=str, default="configs/training_3stage.yaml")
    p.add_argument("--tier", type=str, default="Tier-BAL-S")
    p.add_argument("--ablation", type=str, default=None)
    p.add_argument("--regime", type=str, default="hybrid", choices=["hybrid", "w8a8", "full_int16"])
    p.add_argument("--train-manifest", type=str, required=True)
    p.add_argument("--val-manifest", type=str, default=None)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--k1", type=int, default=None)
    p.add_argument("--k2", type=int, default=None)
    p.add_argument("--k3", type=int, default=None)
    return p.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
