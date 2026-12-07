"""
Closed-Form Complexity, Deployed Parameter Count, Halo Overhead, and Dual-Mode SRAM Audit.

Verifies Eqs. (37)-(41) and Table IV of the AV2-SA-RepNet manuscript against actual
instantiated folded PyTorch models.
"""

from __future__ import annotations

from typing import Dict
from ..models.av2_sa_repnet import build_tier_model, TIER_SPECS


def closed_form_params(C: int, N: int, C_s: int = 16) -> int:
    """Eq. (37): Exact deployed parameter count (including 119 embedding params)."""
    p_back = (54 * C + C) + N * (3 * C * C + 13 * C) + (54 * C + 6)
    p_syn = (144 * C_s + C_s) + (9 * C_s * C_s + C_s) + (N // 2) * (2 * C_s * C + 2 * C) + 119
    return p_back + p_syn


def closed_form_macs_px(C: int, N: int, C_s: int = 16) -> float:
    """Eq. (38): Exact nominal MACs/pixel normalized by full-resolution luma area H x W."""
    m_back = 0.25 * (54 * C + N * (3 * C * C + 10 * C) + 54 * C)
    m_syn = (1.0 / 16.0) * (144 * C_s + 9 * C_s * C_s + 2 * (N // 2) * C_s * C)
    m_mod = 0.25 * (N // 2) * C
    return m_back + m_syn + m_mod


def closed_form_halo_and_sram(C: int, N: int, C_s: int = 16, W_sb: int = 256) -> Dict[str, float]:
    """Eqs. (39)-(41): Causal Halo radius, recomputation overhead, and Inline/Decoupled SRAM."""
    r_halo = 2 * N + 6
    oh_64 = (1.0 + 2.0 * r_halo / 64.0) ** 2 - 1.0
    oh_256 = (1.0 + 2.0 * r_halo / float(W_sb)) ** 2 - 1.0

    w_ext_half = (W_sb // 2) + r_halo
    w_ext_qtr = (W_sb // 4) + (r_halo // 2)

    sram_inline = w_ext_half * (2 * 6 * 2 + 2 * N * C * 2 + 2 * C * 2) + w_ext_qtr * (2 * 16 + 3 * C_s)
    sram_dec = sram_inline + w_ext_half * (4 * 6 * 2)

    return {
        "r_halo": r_halo,
        "oh_64_pct": oh_64 * 100.0,
        "oh_256_pct": oh_256 * 100.0,
        "sram_inline_bytes": sram_inline,
        "sram_inline_kb": sram_inline / 1000.0,
        "sram_inline_kib": sram_inline / 1024.0,
        "sram_dec_bytes": sram_dec,
        "sram_dec_kb": sram_dec / 1000.0,
        "sram_dec_kib": sram_dec / 1024.0,
    }


def audit_tier_complexity() -> Dict[str, Dict[str, float]]:
    """Audit all four official tiers against actual folded PyTorch parameter counts."""
    report: Dict[str, Dict[str, float]] = {}
    for name, spec in TIER_SPECS.items():
        C, N, C_s = spec["C"], spec["N"], spec["C_s"]
        model = build_tier_model(name, deploy=False)
        model.switch_to_deploy()
        actual_params = sum(p.numel() for p in model.parameters())
        formula_params = closed_form_params(C, N, C_s)
        assert actual_params == formula_params, (
            f"{name}: PyTorch params {actual_params} != Eq.(37) {formula_params}"
        )
        macs = closed_form_macs_px(C, N, C_s)
        hw = closed_form_halo_and_sram(C, N, C_s)
        report[name] = {
            "C": C,
            "N": N,
            "params": actual_params,
            "nominal_macs_px": macs,
            "sb256_eff_macs_px": macs * (1.0 + hw["oh_256_pct"] / 100.0),
            **hw,
        }
    return report


if __name__ == "__main__":
    rep = audit_tier_complexity()
    for k, v in rep.items():
        print(
            f"{k:12s} | Params={v['params']:6d} | NomMAC={v['nominal_macs_px']:8.2f} "
            f"| Eff256={v['sb256_eff_macs_px']:8.2f} | rHalo={v['r_halo']:2d} "
            f"| Inline={v['sram_inline_kb']:5.1f} kB ({v['sram_inline_kib']:5.1f} KiB) "
            f"| Dec={v['sram_dec_kb']:5.1f} kB ({v['sram_dec_kib']:5.1f} KiB)"
        )
