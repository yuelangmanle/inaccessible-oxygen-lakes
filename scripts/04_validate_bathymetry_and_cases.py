#!/usr/bin/env python3
"""
04_validate_bathymetry_and_cases.py
Real-World Empirical Anchor Validation for the Dual-Conservation Cold-Water Refuge Bound:
  - Measured Bathymetry Validation: Measured A(z) vs. Power-Law Hypsography (p in {0.0, 0.5, 1.0, 2.0})
    across 15 U.S. lakes & reservoirs (WI, VA, NH, AK; p_eff in [0.37, 2.69]),
    including direct cross-checks on 2 matched EPA NLA profiles and 4 ecological guilds.
  - Historical Field Cases: Retrospective Pre-Intervention & Active-Management Screening across 5 documented
    historical lake mixing / hypolimnetic oxygenation (HOx) field cases (Falling Creek Reservoir,
    Crystal Lake, Carvins Cove Reservoir, Lake Hallwil, Greifensee).

Exports:
  - results/real_anchors_validation.json
  - results/real_anchors_tables.md
  - figures/fig7_real_bathymetry_and_cases.png & .pdf (300 DPI)
"""

import importlib.util
import json
import os
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
PROC_DIR = DATA_DIR / "processed"
RESULTS_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "figures"
SCRIPTS_DIR = BASE_DIR / "scripts"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# Import exact LP, convex-hull, and classification routines from 02_compute_mixing_bounds.py
_spec = importlib.util.spec_from_file_location("feas", SCRIPTS_DIR / "02_compute_mixing_bounds.py")
feas = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(feas)

# Unified figure typography and color palette
C_INK      = "#1F2D3A"
C_MUTED    = "#5A6B7C"
C_GRID     = "#DCE3E9"
C_MIST     = "#F4F6F8"
C_BORDER   = "#C3CDD7"
C_R1       = "#3B7A9E"
C_R1_LT    = "#DCEBF3"
C_R1_DK    = "#24536E"
C_R2       = "#C85A32"
C_R2_LT    = "#F8E1D7"
C_R2_DK    = "#933A1A"
C_R3       = "#6E456E"
C_R3_LT    = "#EAE0EA"
C_R3_DK    = "#4B2B4B"
C_ADEQ     = "#2A8C7C"
C_ADEQ_LT  = "#D7EFEA"
C_ADEQ_DK  = "#1B5E53"
C_GOLD     = "#C4913B"
C_DARK     = C_INK
C_GRAY     = C_MUTED

CMAP_PEFF = LinearSegmentedColormap.from_list(
    "editorial_peff",
    ["#247E73", "#4A819E", "#C99E52", "#B84F2D"],
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.8,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.titlecolor": C_INK,
    "axes.labelsize": 8.8,
    "axes.labelweight": "bold",
    "axes.labelcolor": C_INK,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "xtick.color": C_INK,
    "ytick.color": C_INK,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "legend.fontsize": 7.4,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": C_INK,
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "path",
    "mathtext.default": "regular",
})

GUILDS = [
    ("Cold Salmonids (18C, 5 mg/L)", 18.0, 5.0),
    ("Lake Trout (15C, 6 mg/L)", 15.0, 6.0),
    ("Cool-Water Fish (22C, 5 mg/L)", 22.0, 5.0),
    ("Cisco/Tullibee (20C, 3 mg/L)", 20.0, 3.0),
]

P_LIST = [0.0, 0.5, 1.0, 2.0]


# ==============================================================================
# 1. PHYSICAL PROFILE QC & EXACT MEASURED-BATHYMETRY VOLUME COORDINATE
# ==============================================================================

def qc_profile(depths, temps, dos, label=""):
    """
    Apply the exact Stage-2 physical QC bounds used in 01_fetch_nla_multicycle.py:
      0 <= T <= 45 degC, 0 <= DO <= 25 mg/L, strictly increasing finite depths.
    Returns cleaned (z, T, O) arrays and list of dropped anomaly records.
    """
    z = np.asarray(depths, dtype=float)
    T = np.asarray(temps, dtype=float)
    O = np.asarray(dos, dtype=float)
    dropped = []
    keep_mask = np.ones(len(z), dtype=bool)
    for i in range(len(z)):
        if not (np.isfinite(z[i]) and np.isfinite(T[i]) and np.isfinite(O[i])):
            keep_mask[i] = False
            dropped.append({"label": label, "depth_m": float(z[i]), "reason": "non_finite"})
        elif not (0.0 <= T[i] <= 45.0 and 0.0 <= O[i] <= 25.0):
            keep_mask[i] = False
            dropped.append({
                "label": label,
                "depth_m": float(z[i]),
                "temp_c": float(T[i]),
                "do_mgl": float(O[i]),
                "reason": "outside_physical_qc_bounds_0_45C_0_25mgL",
            })
    z_c, T_c, O_c = z[keep_mask], T[keep_mask], O[keep_mask]
    # Ensure strictly increasing depth order (average duplicates if any)
    order = np.argsort(z_c)
    z_c, T_c, O_c = z_c[order], T_c[order], O_c[order]
    return z_c, T_c, O_c, dropped


def build_volume_layers_measured(depths, temps, dos, hypsography, v_B=0.20, z_cap=None):
    """
    Map a depth-ordered profile (z_0 < ... < z_{N-1}) onto exact generalized
    bottom-up cumulative volume coordinates derived from measured hypsography A(z):
      V_tot = integral_0^{z_end} A(zeta) d(zeta),   v(z) = (1/V_tot) integral_z^{z_end} A(zeta) d(zeta)
    where A(zeta) is piecewise-linear between surveyed contour depths.
    When z_cap is None (default primary matched full-basin horizon), z_end = max(z_hypso, z_prof),
    extending the bottommost CTD reading cleanly to z_end.
    When z_cap is specified (e.g., z_prof_max for the profile-capped check), integrates only over [0, z_cap].
    Splits the cell straddling v = v_B so V_cum[m_idx] == v_B identically.
    """
    z = np.asarray(depths, dtype=float)
    T = np.asarray(temps, dtype=float)
    O = np.asarray(dos, dtype=float)
    hz = np.array([h["depth_m"] for h in hypsography], dtype=float)
    hA = np.array([h["area_m2"] for h in hypsography], dtype=float)
    order_h = np.argsort(hz)
    hz, hA = hz[order_h], hA[order_h]

    z_end = float(z_cap) if z_cap is not None else max(float(hz[-1]), float(z[-1]))
    if hz[-1] < z_end - 1e-9:
        hz = np.append(hz, z_end)
        hA = np.append(hA, 0.0)

    def integrate_area(a, b):
        if b <= a:
            return 0.0
        knots = hz[(hz > a) & (hz < b)]
        pts = np.concatenate([[a], knots, [b]])
        As = np.interp(pts, hz, hA, left=hA[0], right=0.0)
        return float(np.trapezoid(As, pts)) if hasattr(np, "trapezoid") else float(np.trapz(As, pts))

    edges = np.empty(len(z) + 1, dtype=float)
    edges[0] = 0.0
    edges[1:-1] = 0.5 * (z[:-1] + z[1:])
    edges[-1] = z_end
    edges = np.clip(edges, 0.0, z_end)

    vol_surf = np.array([integrate_area(edges[i], edges[i + 1]) for i in range(len(z))], dtype=float)
    V_tot = float(vol_surf.sum())
    dv_surf = vol_surf / V_tot

    dv_bot = dv_surf[::-1].copy()
    T_bot = T[::-1].copy()
    O_bot = O[::-1].copy()

    pos = dv_bot > 1e-14
    dv_bot, T_bot, O_bot = dv_bot[pos], T_bot[pos], O_bot[pos]
    dv_bot /= dv_bot.sum()

    V_cum = np.cumsum(dv_bot)
    idx_split = int(np.searchsorted(V_cum, v_B))
    if idx_split < len(dv_bot):
        v_prev = 0.0 if idx_split == 0 else float(V_cum[idx_split - 1])
        v_curr = float(V_cum[idx_split])
        if abs(v_curr - v_B) > 1e-15 and abs(v_prev - v_B) > 1e-15:
            dv1 = v_B - v_prev
            dv2 = v_curr - v_B
            dv_bot = np.concatenate([dv_bot[:idx_split], [dv1, dv2], dv_bot[idx_split + 1:]])
            T_bot = np.concatenate([T_bot[:idx_split], [T_bot[idx_split], T_bot[idx_split]], T_bot[idx_split + 1:]])
            O_bot = np.concatenate([O_bot[:idx_split], [O_bot[idx_split], O_bot[idx_split]], O_bot[idx_split + 1:]])

    V_cum = np.cumsum(dv_bot)
    m_idx = int(np.argmin(np.abs(V_cum - v_B)))
    return dv_bot, T_bot, O_bot, V_cum, m_idx, V_tot, z_end


def build_volume_layers_powerlaw_matched(depths, temps, dos, p=1.0, v_B=0.20, z_max_override=None):
    """
    Power-law hypsographic discretization A(z) = A_0 * (1 - z / z_end)^p on the EXACT
    matched depth horizon [0, z_end], extending the bottommost CTD reading cleanly to z_end
    whenever z_end > z[-1] (matching build_volume_layers_measured with zero depth-truncation bias).
    """
    z = np.asarray(depths, dtype=float)
    T = np.asarray(temps, dtype=float)
    O = np.asarray(dos, dtype=float)
    z_end = float(z_max_override) if z_max_override is not None else float(z[-1])
    if z_end <= 0 or len(z) < 2:
        return None

    edges = np.empty(len(z) + 1, dtype=float)
    edges[0] = 0.0
    edges[1:-1] = 0.5 * (z[:-1] + z[1:])
    edges[-1] = z_end
    edges = np.clip(edges, 0.0, z_end)

    v_edges = (1.0 - np.clip(edges / z_end, 0.0, 1.0)) ** (p + 1.0)
    dv_surf = v_edges[:-1] - v_edges[1:]

    dv_bot = dv_surf[::-1].copy()
    T_bot = T[::-1].copy()
    O_bot = O[::-1].copy()

    pos = dv_bot > 1e-14
    dv_bot, T_bot, O_bot = dv_bot[pos], T_bot[pos], O_bot[pos]
    dv_bot /= dv_bot.sum()

    V_cum = np.cumsum(dv_bot)
    idx_split = int(np.searchsorted(V_cum, v_B))
    if idx_split < len(dv_bot):
        v_prev = 0.0 if idx_split == 0 else float(V_cum[idx_split - 1])
        v_curr = float(V_cum[idx_split])
        if abs(v_curr - v_B) > 1e-15 and abs(v_prev - v_B) > 1e-15:
            dv1 = v_B - v_prev
            dv2 = v_curr - v_B
            dv_bot = np.concatenate([dv_bot[:idx_split], [dv1, dv2], dv_bot[idx_split + 1:]])
            T_bot = np.concatenate([T_bot[:idx_split], [T_bot[idx_split], T_bot[idx_split]], T_bot[idx_split + 1:]])
            O_bot = np.concatenate([O_bot[:idx_split], [O_bot[idx_split], O_bot[idx_split]], O_bot[idx_split + 1:]])

    V_cum = np.cumsum(dv_bot)
    m_idx = int(np.argmin(np.abs(V_cum - v_B)))
    return dv_bot, T_bot, O_bot, V_cum, m_idx


def evaluate_column(dv, Tb, Ob, V, m_idx, v_B, T_c, O_c, V_tot_m3=None, area_ha=None):
    """Evaluate exact O_loc* (both LP and hull), O_glob*, Eq. (8) Pi_O, regime, and M_{O2,min}."""
    T_B0 = float(np.sum(dv[:m_idx + 1] * Tb[:m_idx + 1]) / v_B)
    O_B0 = float(np.sum(dv[:m_idx + 1] * Ob[:m_idx + 1]) / v_B)
    T_lake = float(np.sum(dv * Tb))
    O_lake = float(np.sum(dv * Ob))

    O_loc_lp = feas.solve_local_bound_lp(dv, Tb, Ob, v_B, T_c)
    O_loc_hull = feas.solve_local_bound_hull(dv, Tb, Ob, V, m_idx, v_B, T_c)
    O_glob = feas.solve_global_bound_lp(dv, Tb, Ob, v_B, T_c)

    lp_hull_diff = 0.0
    if np.isfinite(O_loc_lp) and np.isfinite(O_loc_hull):
        lp_hull_diff = float(abs(O_loc_lp - O_loc_hull))
    assert lp_hull_diff < 1e-9, f"LP vs Hull mismatch: {lp_hull_diff}"

    regime = feas.classify_lake_regime(T_B0, O_B0, O_loc_hull, O_glob, T_c, O_c)

    # Eq. (8): Pi_O = (O_c - O_B0) / (O_loc* - O_B0) for hypoxic cold-water candidates only
    tol = 1e-9
    if T_B0 > T_c + tol or O_B0 >= O_c - tol:
        pi_o = None
        pi_o_display = "N/A"
    else:
        denom = (O_loc_hull - O_B0) if np.isfinite(O_loc_hull) else 0.0
        if denom > 1e-9:
            pi_o = round(float((O_c - O_B0) / denom), 4)
            pi_o_display = f"{pi_o:.2f}"
        else:
            pi_o = "inf"
            pi_o_display = "> 1 (zero gain)"

    gap = float(O_glob - O_loc_hull) if (np.isfinite(O_glob) and np.isfinite(O_loc_hull)) else None
    deficit_loc = float(max(0.0, O_c - O_loc_hull)) if np.isfinite(O_loc_hull) else None

    M_O2_min_kg = None
    M_O2_min_kgha = None
    if V_tot_m3 is not None and np.isfinite(O_loc_hull) and regime in (
        "Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"
    ):
        # 1 mg/L = 1e-3 kg/m^3; refuge volume V_B = v_B * V_tot_m3
        V_B_m3 = v_B * V_tot_m3
        M_O2_min_kg = float(V_B_m3 * max(0.0, O_c - O_loc_hull) * 1e-3)
        if area_ha is not None and area_ha > 0:
            M_O2_min_kgha = float(M_O2_min_kg / area_ha)

    return {
        "T_B0": round(T_B0, 4),
        "O_B0": round(O_B0, 4),
        "T_lake": round(T_lake, 4),
        "O_lake": round(O_lake, 4),
        "O_loc": round(O_loc_hull, 4) if np.isfinite(O_loc_hull) else None,
        "O_glob": round(O_glob, 4) if np.isfinite(O_glob) else None,
        "inaccessible_gap_mgl": round(gap, 4) if gap is not None else None,
        "do_deficit_loc_mgl": round(deficit_loc, 4) if deficit_loc is not None else None,
        "Pi_O": pi_o,
        "Pi_O_display": pi_o_display,
        "regime": regime,
        "is_locally_excluded": regime in ("Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"),
        "V_tot_m3": round(V_tot_m3, 1) if V_tot_m3 is not None else None,
        "M_O2_min_kg": round(M_O2_min_kg, 2) if M_O2_min_kg is not None else None,
        "M_O2_min_kgha": round(M_O2_min_kgha, 3) if M_O2_min_kgha is not None else None,
        "lp_hull_diff": lp_hull_diff,
    }


def power_law_volume_m3(area_ha, z_max_m, p):
    if area_ha is None or z_max_m is None:
        return None
    return float((area_ha * 1e4) * z_max_m / (p + 1.0))


# ==============================================================================
# 2. MEASURED BATHYMETRY VALIDATION: 15 U.S. LAKES — MEASURED A(z) VS POWER-LAW HYPSOGRAPHY
# ==============================================================================

def run_measured_bathymetry_validation(bathy_data, nla_prof_df):
    qc_dropped_all = []
    max_lp_diff = 0.0
    lakes_out = []

    for lk in bathy_data["lakes"]:
        lid = lk["lake_id"]
        prof = lk["profile_source"]["representative_summer_profile"]
        hy = lk["bathymetry_source"]["hypsography"]
        ms = lk["morphometry_summary"]
        area_ha = float(ms["surface_area_ha"])
        z_prof_raw = float(prof["depths_m"][-1])

        z, T, O, dropped = qc_profile(prof["depths_m"], prof["temp_c"], prof["do_mgl"], label=lid)
        qc_dropped_all.extend(dropped)

        # Evaluate across all 4 guilds on the EXACT SAME matched full-basin depth horizon [0, z_max_matched]
        guild_results = {}
        z_max_matched = None
        for gname, T_c, O_c in GUILDS:
            dv_m, Tb_m, Ob_m, V_m, mi_m, V_tot_meas, z_end_m = build_volume_layers_measured(z, T, O, hy, v_B=0.20)
            z_max_matched = z_end_m
            res_meas = evaluate_column(dv_m, Tb_m, Ob_m, V_m, mi_m, 0.20, T_c, O_c, V_tot_meas, area_ha)
            max_lp_diff = max(max_lp_diff, res_meas["lp_hull_diff"])

            p_res = {}
            for p_val in P_LIST:
                dv_p, Tb_p, Ob_p, V_p, mi_p = build_volume_layers_powerlaw_matched(
                    z, T, O, p=p_val, v_B=0.20, z_max_override=z_end_m
                )
                V_tot_p = power_law_volume_m3(area_ha, z_end_m, p_val)
                rp = evaluate_column(dv_p, Tb_p, Ob_p, V_p, mi_p, 0.20, T_c, O_c, V_tot_p, area_ha)
                max_lp_diff = max(max_lp_diff, rp["lp_hull_diff"])
                p_res[f"p{p_val:.1f}"] = rp

            guild_results[gname] = {"measured": res_meas, "power_law": p_res}

        # Secondary matched profile-capped horizon check [0, z_prof_max] on primary guild (18C, 5 mg/L)
        z_cap_prof = float(z[-1])
        dv_mc, Tb_mc, Ob_mc, V_mc, mi_mc, V_tot_mc, _ = build_volume_layers_measured(
            z, T, O, hy, v_B=0.20, z_cap=z_cap_prof
        )
        res_meas_cap = evaluate_column(dv_mc, Tb_mc, Ob_mc, V_mc, mi_mc, 0.20, 18.0, 5.0, V_tot_mc, area_ha)
        cap_p_res = {}
        for p_val in P_LIST:
            dv_pc, Tb_pc, Ob_pc, V_pc, mi_pc = build_volume_layers_powerlaw_matched(
                z, T, O, p=p_val, v_B=0.20, z_max_override=z_cap_prof
            )
            V_tot_pc = power_law_volume_m3(area_ha, z_cap_prof, p_val)
            cap_p_res[f"p{p_val:.1f}"] = evaluate_column(
                dv_pc, Tb_pc, Ob_pc, V_pc, mi_pc, 0.20, 18.0, 5.0, V_tot_pc, area_ha
            )

        # Direct EPA NLA profile cross-check if matched (evaluated on matched horizon [0, z_end_nla])
        nla_vk = lk["profile_source"].get("epa_nla_matched_visit_key")
        nla_check = None
        if nla_vk:
            gn = nla_prof_df[nla_prof_df["visit_key"] == nla_vk].sort_values("depth_m")
            zn, Tn, On, dr_n = qc_profile(gn["depth_m"].values, gn["temp_c"].values, gn["do_mgl"].values, label=nla_vk)
            qc_dropped_all.extend(dr_n)
            dv_nm, Tb_nm, Ob_nm, V_nm, mi_nm, V_tot_nm, z_end_nla = build_volume_layers_measured(zn, Tn, On, hy, v_B=0.20)
            rm_nla = evaluate_column(dv_nm, Tb_nm, Ob_nm, V_nm, mi_nm, 0.20, 18.0, 5.0, V_tot_nm, area_ha)
            dv_n1, Tb_n1, Ob_n1, V_n1, mi_n1 = build_volume_layers_powerlaw_matched(
                zn, Tn, On, p=1.0, v_B=0.20, z_max_override=z_end_nla
            )
            r1_nla = evaluate_column(
                dv_n1, Tb_n1, Ob_n1, V_n1, mi_n1, 0.20, 18.0, 5.0, power_law_volume_m3(area_ha, z_end_nla, 1.0), area_ha
            )
            nla_check = {
                "visit_key": nla_vk,
                "n_depths": int(len(zn)),
                "z_max_nla_m": float(zn[-1]),
                "z_max_matched_m": float(z_end_nla),
                "measured": rm_nla,
                "p1.0": r1_nla,
                "O_loc_diff_p1_minus_meas": round(r1_nla["O_loc"] - rm_nla["O_loc"], 4) if (r1_nla["O_loc"] is not None and rm_nla["O_loc"] is not None) else None,
                "regime_match": r1_nla["regime"] == rm_nla["regime"],
            }

        lakes_out.append({
            "lake_id": lid,
            "lake_name": lk["lake_name"],
            "state": lk["state"],
            "lake_origin": lk["lake_origin"],
            "monitoring_program": lk["monitoring_program"],
            "profile_date": prof["date"],
            "n_depths_raw": int(prof["n_depths"]),
            "n_depths_qc": int(len(z)),
            "z_max_hypso_m": float(ms["z_max_hypso_m"]),
            "z_max_prof_m": float(z[-1]),
            "z_max_matched_m": float(z_max_matched),
            "surface_area_ha": area_ha,
            "volume_m3": float(ms["volume_m3"]),
            "mean_depth_m": float(ms["mean_depth_m"]),
            "effective_power_law_p": float(ms["effective_power_law_p"]),
            "guilds": guild_results,
            "profile_capped_primary_check": {"measured": res_meas_cap, "power_law": cap_p_res},
            "epa_nla_crosscheck": nla_check,
        })

    # Compute aggregate accuracy metrics across all 4 guilds and all 4 power-law exponents
    summary_by_guild = {}
    for gname, T_c, O_c in GUILDS:
        g_sum = {}
        for p_val in P_LIST:
            pkey = f"p{p_val:.1f}"
            diffs = []
            m_vals, p_vals_arr = [], []
            bin_match = 0
            full_match = 0
            hyp_n = 0
            hyp_reg_match = 0
            mismatches = []
            for lk in lakes_out:
                rm = lk["guilds"][gname]["measured"]
                rp = lk["guilds"][gname]["power_law"][pkey]
                if rm["O_loc"] is not None and rp["O_loc"] is not None:
                    diffs.append(rp["O_loc"] - rm["O_loc"])
                    m_vals.append(rm["O_loc"])
                    p_vals_arr.append(rp["O_loc"])
                if rm["is_locally_excluded"] == rp["is_locally_excluded"]:
                    bin_match += 1
                if rm["regime"] == rp["regime"]:
                    full_match += 1
                else:
                    mismatches.append({
                        "lake_id": lk["lake_id"],
                        "lake_name": lk["lake_name"],
                        "p_eff": lk["effective_power_law_p"],
                        "meas_regime": rm["regime"],
                        "meas_O_loc": rm["O_loc"],
                        "p_regime": rp["regime"],
                        "p_O_loc": rp["O_loc"],
                    })
                if rm["regime"] in ("Regime_I_Mixable", "Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"):
                    hyp_n += 1
                    if rm["regime"] == rp["regime"]:
                        hyp_reg_match += 1
            diffs_arr = np.array(diffs, dtype=float)
            m_arr = np.array(m_vals, dtype=float)
            p_arr = np.array(p_vals_arr, dtype=float)
            r_val = float(stats.pearsonr(m_arr, p_arr)[0]) if len(m_arr) >= 3 else None
            rho_val = float(stats.spearmanr(m_arr, p_arr)[0]) if len(m_arr) >= 3 else None
            g_sum[pkey] = {
                "n_lakes": len(lakes_out),
                "n_valid_O_loc": int(len(diffs_arr)),
                "mae_mgl": round(float(np.mean(np.abs(diffs_arr))), 4),
                "medae_mgl": round(float(np.median(np.abs(diffs_arr))), 4),
                "rmse_mgl": round(float(np.sqrt(np.mean(diffs_arr ** 2))), 4),
                "bias_p_minus_meas_mgl": round(float(np.mean(diffs_arr)), 4),
                "max_abs_err_mgl": round(float(np.max(np.abs(diffs_arr))), 4),
                "pearson_r": round(r_val, 4) if r_val is not None else None,
                "spearman_rho": round(rho_val, 4) if rho_val is not None else None,
                "binary_exclusion_agreement_n": int(bin_match),
                "binary_exclusion_agreement_pct": round(100.0 * bin_match / len(lakes_out), 1),
                "full_classification_agreement_n": int(full_match),
                "full_classification_agreement_pct": round(100.0 * full_match / len(lakes_out), 1),
                "hypoxic_3regime_n": int(hyp_n),
                "hypoxic_3regime_agreement_n": int(hyp_reg_match),
                "hypoxic_3regime_agreement_pct": round(100.0 * hyp_reg_match / max(hyp_n, 1), 1),
                "mismatches": mismatches,
            }
            # ±0.5 mg/L decision gray-zone band around O_c using |O_loc*_assumed - O_c| > 0.5
            gz_lakes = []
            out_n = out_bin_ok = out_full_ok = out_hyp_n = out_hyp_ok = 0
            out_mismatches = []
            for lk in lakes_out:
                rm = lk["guilds"][gname]["measured"]
                rp = lk["guilds"][gname]["power_law"][pkey]
                in_gz = (rp["O_loc"] is not None) and (abs(rp["O_loc"] - O_c) <= 0.5)
                if in_gz:
                    gz_lakes.append({
                        "lake_id": lk["lake_id"],
                        "lake_name": lk["lake_name"],
                        "meas_O_loc": rm["O_loc"],
                        "p_O_loc": rp["O_loc"],
                        "meas_regime": rm["regime"],
                        "p_regime": rp["regime"],
                    })
                else:
                    out_n += 1
                    if rm["is_locally_excluded"] == rp["is_locally_excluded"]:
                        out_bin_ok += 1
                    if rm["regime"] == rp["regime"]:
                        out_full_ok += 1
                    else:
                        out_mismatches.append({
                            "lake_id": lk["lake_id"],
                            "lake_name": lk["lake_name"],
                            "p_eff": lk["effective_power_law_p"],
                            "meas_regime": rm["regime"],
                            "meas_O_loc": rm["O_loc"],
                            "p_regime": rp["regime"],
                            "p_O_loc": rp["O_loc"],
                        })
                    if rm["regime"] in ("Regime_I_Mixable", "Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"):
                        out_hyp_n += 1
                        if rm["regime"] == rp["regime"]:
                            out_hyp_ok += 1
            g_sum[pkey]["gray_zone_pm0.5"] = {
                "buffer_half_width_mgl": 0.5,
                "criterion": f"|O_loc*_assumed - {O_c}| > 0.5",
                "in_grey_zone_n": int(len(gz_lakes)),
                "in_grey_zone_lakes": gz_lakes,
                "outside_grey_zone_n": int(out_n),
                "outside_binary_excl_match_n": int(out_bin_ok),
                "outside_binary_excl_match_pct": round(100.0 * out_bin_ok / max(out_n, 1), 1),
                "outside_full_regime_match_n": int(out_full_ok),
                "outside_full_regime_match_pct": round(100.0 * out_full_ok / max(out_n, 1), 1),
                "outside_hypoxic_3regime_n": int(out_hyp_n),
                "outside_hypoxic_3regime_match_n": int(out_hyp_ok),
                "outside_hypoxic_3regime_match_pct": round(100.0 * out_hyp_ok / max(out_hyp_n, 1), 1),
                "outside_mismatches": out_mismatches,
            }
        summary_by_guild[gname] = g_sum

    # Pooled concordance across all 4 guilds x 15 lakes (60 lake-guild pairs) for p=1.0
    pooled_p1 = {
        "n_pairs": 0, "binary_excl_match_n": 0, "full_regime_match_n": 0,
        "in_grey_zone_n": 0, "outside_grey_zone_n": 0,
        "outside_binary_excl_match_n": 0, "outside_full_regime_match_n": 0,
    }
    for gname, _, _ in GUILDS:
        s1 = summary_by_guild[gname]["p1.0"]
        gz1 = s1["gray_zone_pm0.5"]
        pooled_p1["n_pairs"] += s1["n_lakes"]
        pooled_p1["binary_excl_match_n"] += s1["binary_exclusion_agreement_n"]
        pooled_p1["full_regime_match_n"] += s1["full_classification_agreement_n"]
        pooled_p1["in_grey_zone_n"] += gz1["in_grey_zone_n"]
        pooled_p1["outside_grey_zone_n"] += gz1["outside_grey_zone_n"]
        pooled_p1["outside_binary_excl_match_n"] += gz1["outside_binary_excl_match_n"]
        pooled_p1["outside_full_regime_match_n"] += gz1["outside_full_regime_match_n"]
    pooled_p1["binary_excl_match_pct"] = round(100.0 * pooled_p1["binary_excl_match_n"] / pooled_p1["n_pairs"], 1)
    pooled_p1["full_regime_match_pct"] = round(100.0 * pooled_p1["full_regime_match_n"] / pooled_p1["n_pairs"], 1)
    pooled_p1["outside_binary_excl_match_pct"] = round(100.0 * pooled_p1["outside_binary_excl_match_n"] / pooled_p1["outside_grey_zone_n"], 1)
    pooled_p1["outside_full_regime_match_pct"] = round(100.0 * pooled_p1["outside_full_regime_match_n"] / pooled_p1["outside_grey_zone_n"], 1)

    # Also compute error metrics restricted to the 9 hypoxic cold-water lakes (primary guild)
    prim = "Cold Salmonids (18C, 5 mg/L)"
    hyp_summary = {}
    for p_val in P_LIST:
        pkey = f"p{p_val:.1f}"
        d_hyp = []
        for lk in lakes_out:
            rm = lk["guilds"][prim]["measured"]
            rp = lk["guilds"][prim]["power_law"][pkey]
            if rm["regime"] in ("Regime_I_Mixable", "Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"):
                if rm["O_loc"] is not None and rp["O_loc"] is not None:
                    d_hyp.append(rp["O_loc"] - rm["O_loc"])
        d_arr = np.array(d_hyp, dtype=float)
        hyp_summary[pkey] = {
            "n_hypoxic_lakes": int(len(d_arr)),
            "mae_mgl": round(float(np.mean(np.abs(d_arr))), 4),
            "medae_mgl": round(float(np.median(np.abs(d_arr))), 4),
            "bias_p_minus_meas_mgl": round(float(np.mean(d_arr)), 4),
            "max_abs_err_mgl": round(float(np.max(np.abs(d_arr))), 4),
        }

    # Secondary 1-line check: matched profile-capped horizon [0, z_prof_max] on primary guild
    profile_capped_check = {}
    for p_val in P_LIST:
        pkey = f"p{p_val:.1f}"
        d_c, m_c, p_c = [], [], []
        bm_c = fm_c = hn_c = hrm_c = 0
        for lk in lakes_out:
            rm = lk["profile_capped_primary_check"]["measured"]
            rp = lk["profile_capped_primary_check"]["power_law"][pkey]
            if rm["O_loc"] is not None and rp["O_loc"] is not None:
                d_c.append(rp["O_loc"] - rm["O_loc"])
                m_c.append(rm["O_loc"])
                p_c.append(rp["O_loc"])
            if rm["is_locally_excluded"] == rp["is_locally_excluded"]:
                bm_c += 1
            if rm["regime"] == rp["regime"]:
                fm_c += 1
            if rm["regime"] in ("Regime_I_Mixable", "Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"):
                hn_c += 1
                if rm["regime"] == rp["regime"]:
                    hrm_c += 1
        da = np.array(d_c, dtype=float)
        profile_capped_check[pkey] = {
            "mae_mgl": round(float(np.mean(np.abs(da))), 4),
            "medae_mgl": round(float(np.median(np.abs(da))), 4),
            "bias_p_minus_meas_mgl": round(float(np.mean(da)), 4),
            "pearson_r": round(float(stats.pearsonr(m_c, p_c)[0]), 4),
            "binary_exclusion_agreement_n": int(bm_c),
            "full_classification_agreement_n": int(fm_c),
            "hypoxic_3regime_n": int(hn_c),
            "hypoxic_3regime_agreement_n": int(hrm_c),
        }

    return {
        "n_lakes": len(lakes_out),
        "depth_horizon_protocol": (
            "Primary comparison evaluates BOTH measured A(z) and power-law p in {0.0, 0.5, 1.0, 2.0} "
            "on the exact matched full-basin depth horizon [0, z_max_matched] where z_max_matched = max(z_hypso_max, z_prof_max) "
            "with bottommost CTD reading extended cleanly to z_max_matched. "
            "Secondary profile_capped_horizon_check evaluates both on [0, z_prof_max]."
        ),
        "max_lp_vs_hull_diff_mgl": float(max_lp_diff),
        "qc_dropped_points": qc_dropped_all,
        "summary_by_guild": summary_by_guild,
        "pooled_4guild_p1_summary": pooled_p1,
        "primary_hypoxic_subset_summary": hyp_summary,
        "profile_capped_horizon_check": profile_capped_check,
        "lakes": lakes_out,
    }


# ==============================================================================
# 3. HISTORICAL FIELD CASES: 5 DOCUMENTED LAKE RESTORATION SYSTEMS
# ==============================================================================

CASE_STATE_LABELS = {
    ("GREIFENSEE_CH", "pre_intervention_or_anoxic"): "Pre-intervention anoxic",
    ("GREIFENSEE_CH", "post_intervention_or_active"): "Pelagic station (post-2009 local HOx)",
    ("FCR_VA_USA", "pre_intervention_or_anoxic"): "Brief HOx-OFF experiment",
    ("FCR_VA_USA", "post_intervention_or_active"): "Active HOx",
    ("FCR_VA_USA", "additional_active_profile"): "Active HOx (early summer)",
    ("CCR_VA_USA", "pre_intervention_or_anoxic"): "Active HOx era (since 2005)",
    ("CRYSTAL_WI_USA", "pre_intervention_or_anoxic"): "Pre-mixing adequate refuge",
    ("CRYSTAL_WI_USA", "post_intervention_or_active"): "Active mechanical destratification",
    ("CRYSTAL_WI_USA", "additional_active_profile"): "Active mechanical destratification (Year 2)",
    ("CRYSTAL_WI_USA", "post_experiment_recovery"): "Post-experiment stratification recovery",
    ("HALLWIL_CH", "post_intervention_or_active"): "Active HOx era (since 1986)",
    ("HALLWIL_CH", "additional_active_profile"): "Active HOx era (Jul 2015)",
}


def run_historical_cases_screening(cases_data):
    cases_out = []
    max_lp_diff = 0.0

    for c in cases_data["cases"]:
        cid = c["case_id"]
        morph = c["morphometry"]
        has_hy = bool(morph.get("has_measured_hypsography", False))
        hy = morph.get("hypsography") if has_hy else None
        z_max = float(morph["z_max_m"])
        area_ha = float(morph["surface_area_ha"])
        z_mean = morph.get("mean_depth_m")
        V_pub = morph.get("volume_m3")
        p_eff = round(z_max / float(z_mean) - 1.0, 3) if z_mean else None

        profiles_eval = {}
        for pname, prof in c["profiles"].items():
            z, T, O, dropped = qc_profile(prof["depths_m"], prof["temp_c"], prof["do_mgl"], label=f"{cid}:{pname}")
            assert len(dropped) == 0, f"Unexpected QC drop in {cid}:{pname}: {dropped}"

            evals_by_guild = {}
            for gname, T_c, O_c in [
                ("Cold Salmonids (18C, 5 mg/L)", 18.0, 5.0),
                ("Lake Trout (15C, 6 mg/L)", 15.0, 6.0),
            ]:
                # Best-available bathymetry (measured A(z) or volume-matched p_eff) on matched depth horizon
                if has_hy:
                    dv_m, Tb_m, Ob_m, V_m, mi_m, V_tot_m, z_end_c = build_volume_layers_measured(z, T, O, hy, v_B=0.20)
                    best_res = evaluate_column(dv_m, Tb_m, Ob_m, V_m, mi_m, 0.20, T_c, O_c, V_tot_m, area_ha)
                    best_label = "measured_A(z)"
                else:
                    # Without measured hypsography, follow the NLA profile-horizon convention [0, z_prof_max]
                    z_end_c = float(z[-1])
                    dv_m, Tb_m, Ob_m, V_m, mi_m = build_volume_layers_powerlaw_matched(
                        z, T, O, p=p_eff, v_B=0.20, z_max_override=z_end_c
                    )
                    V_tot_m = float(V_pub) if V_pub else power_law_volume_m3(area_ha, z_end_c, p_eff)
                    best_res = evaluate_column(dv_m, Tb_m, Ob_m, V_m, mi_m, 0.20, T_c, O_c, V_tot_m, area_ha)
                    best_label = f"volume_matched_p={p_eff:.3f}"

                dv_1, Tb_1, Ob_1, V_1, mi_1 = build_volume_layers_powerlaw_matched(
                    z, T, O, p=1.0, v_B=0.20, z_max_override=z_end_c
                )
                res_p1 = evaluate_column(dv_1, Tb_1, Ob_1, V_1, mi_1, 0.20, T_c, O_c, power_law_volume_m3(area_ha, z_end_c, 1.0), area_ha)

                dv_0, Tb_0, Ob_0, V_0, mi_0 = build_volume_layers_powerlaw_matched(
                    z, T, O, p=0.0, v_B=0.20, z_max_override=z_end_c
                )
                res_p0 = evaluate_column(dv_0, Tb_0, Ob_0, V_0, mi_0, 0.20, T_c, O_c, power_law_volume_m3(area_ha, z_end_c, 0.0), area_ha)

                max_lp_diff = max(max_lp_diff, best_res["lp_hull_diff"], res_p1["lp_hull_diff"], res_p0["lp_hull_diff"])
                evals_by_guild[gname] = {
                    "primary_bathymetry_type": best_label,
                    "primary_bathymetry": best_res,
                    "power_law_p1.0": res_p1,
                    "power_law_p0.0": res_p0,
                }

            display_label = CASE_STATE_LABELS.get((cid, pname), pname.replace("_", " "))
            profiles_eval[pname] = {
                "date": prof["date"],
                "n_depths": int(len(z)),
                "z_prof_max_m": float(z[-1]),
                "t_surf_c": float(T[0]),
                "t_bot_c": float(T[-1]),
                "do_surf_mgl": float(O[0]),
                "do_bot_mgl": float(O[-1]),
                "display_state_label": display_label,
                "condition_label": prof["condition_label"],
                "evaluations": evals_by_guild,
            }

        cases_out.append({
            "case_id": cid,
            "lake_name": c["lake_name"],
            "location": c["location"],
            "intervention_type": c["intervention_type"],
            "intervention_category": c["intervention_category"],
            "has_measured_hypsography": has_hy,
            "z_max_m": z_max,
            "surface_area_ha": area_ha,
            "effective_p": p_eff,
            "engineering_history_and_outcome": c["engineering_history_and_outcome"],
            "references": c["references"],
            "profiles": profiles_eval,
        })

    return {
        "n_cases": len(cases_out),
        "max_lp_vs_hull_diff_mgl": float(max_lp_diff),
        "cases": cases_out,
    }


# ==============================================================================
# 4. PUBLICATION-GRADE 300-DPI FIGURE 7 (MEASURED BATHYMETRY + HISTORICAL CASES)
# ==============================================================================

def make_fig7(opt_b, opt_a):
    fig = plt.figure(figsize=(16.0, 6.45))
    gs = GridSpec(1, 2, width_ratios=[1.02, 1.44], wspace=0.40,
                  left=0.048, right=0.975, top=0.835, bottom=0.145)

    # ------------------------------------------------------------------
    # PANEL (a): Parity Plot — Measured A(z) vs. Assumed Paraboloid p=1
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    prim = "Cold Salmonids (18C, 5 mg/L)"
    s_p1 = opt_b["summary_by_guild"][prim]["p1.0"]
    gz_p1 = s_p1["gray_zone_pm0.5"]
    pp1 = opt_b["pooled_4guild_p1_summary"]

    # Shade concordant Excluded (bottom-left) and Not-Excluded (top-right) quadrants around O_c = 5
    ax.add_patch(patches.Rectangle((0.4, 0.4), 4.6, 4.6, fc=C_R2_LT, ec="none", alpha=0.48, zorder=0))
    ax.add_patch(patches.Rectangle((5.0, 5.0), 7.6, 7.6, fc=C_R1_LT, ec="none", alpha=0.45, zorder=0))
    # Subtle pale warm-sand ±0.5 mg/L grey-zone band around assumed p=1 threshold y = 5.0
    ax.axhspan(4.5, 5.5, color="#E4DCC9", alpha=0.48, zorder=0.6)
    ax.axhline(4.5, color="#B29668", lw=0.72, ls="--", alpha=0.80, zorder=1.1)
    ax.axhline(5.5, color="#B29668", lw=0.72, ls="--", alpha=0.80, zorder=1.1)
    ax.text(11.92, 5.00, "Gray zone\n(±0.5)", fontsize=5.7, fontweight="bold",
            color="#8C631E", ha="right", va="center", zorder=1.5)
    ax.axvline(5.0, color=C_MUTED, lw=1.0, ls="--", zorder=1.2)
    ax.axhline(5.0, color=C_MUTED, lw=1.0, ls="--", zorder=1.2)

    # +-1.0 and +-0.5 mg/L parity bands flanking the 1:1 line
    ax.fill_between([0.4, 12.4], [-0.6, 11.4], [1.4, 13.4], color="#9AA8B5", alpha=0.12, edgecolor="none",
                    zorder=1, label="$\\pm 1.0$ mg L$^{-1}$ band")
    ax.fill_between([0.4, 12.4], [-0.1, 11.9], [0.9, 12.9], color="#7E8F9F", alpha=0.20, edgecolor="none",
                    zorder=1.2, label="$\\pm 0.5$ mg L$^{-1}$ band")
    ax.plot([0.4, 12.4], [0.4, 12.4], color=C_INK, lw=1.5, ls="-", zorder=2, label="1:1 agreement")

    xs, ys, cs, labels = [], [], [], []
    for lk in opt_b["lakes"]:
        rm = lk["guilds"][prim]["measured"]
        rp = lk["guilds"][prim]["power_law"]["p1.0"]
        xs.append(rm["O_loc"])
        ys.append(rp["O_loc"])
        cs.append(lk["effective_power_law_p"])
        labels.append(lk)
    xs = np.array(xs)
    ys = np.array(ys)
    cs = np.array(cs)

    for reg, mk, rlab in [
        ("Regime_III_Global_Deficit",      "^", "Regime III · Deficit ($n=2$)"),
        ("Regime_II_Inaccessible_Reversal","D", "Regime II · Reversal ($n=3$)"),
        ("Regime_I_Mixable",               "s", "Regime I · Not excluded ($n=4$)"),
        ("Already_Adequate",               "o", "Already adequate ($n=6$)"),
    ]:
        idx = [i for i, lk in enumerate(labels) if lk["guilds"][prim]["measured"]["regime"] == reg]
        ax.scatter(xs[idx], ys[idx], c=cs[idx], cmap=CMAP_PEFF, vmin=0.35, vmax=2.70,
                   s=72 if mk != "D" else 64, marker=mk, edgecolor=C_INK, lw=0.80, zorder=5, label=rlab)

    fig.canvas.draw()
    pos7 = ax.get_position()
    cb_h7 = pos7.height * 0.72
    cb_y7 = pos7.y0 + 0.5 * (pos7.height - cb_h7)
    cax7 = fig.add_axes([pos7.x1 + 0.022 * pos7.width, cb_y7, 0.036 * pos7.width, cb_h7])
    vmin7, vmax7, n_st7 = 0.35, 2.70, 128
    edges7 = np.linspace(vmin7, vmax7, n_st7 + 1)
    dy7 = (vmax7 - vmin7) / n_st7
    for k in range(n_st7):
        val7 = 0.5 * (edges7[k] + edges7[k + 1])
        cax7.add_patch(patches.Rectangle((0.0, edges7[k]), 1.0, dy7 * 1.15,
                                         facecolor=CMAP_PEFF((val7 - vmin7) / (vmax7 - vmin7)),
                                         edgecolor="none", lw=0))
    cax7.set_xlim(0.0, 1.0)
    cax7.set_ylim(vmin7, vmax7)
    cax7.set_xticks([])
    cax7.set_yticks([0.5, 1.0, 1.5, 2.0, 2.5])
    cax7.yaxis.tick_right()
    cax7.yaxis.set_label_position("right")
    cax7.set_ylabel("Measured basin shape $p_{\\mathrm{eff}}$", fontsize=7.6, fontweight="bold", color=C_INK, labelpad=3.5)
    cax7.tick_params(labelsize=7.2, colors=C_INK, length=2.5, width=0.65)
    for sp in cax7.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.65)
        sp.set_edgecolor(C_MUTED)

    # Smart non-overlapping leader labels
    label_offsets = {
        "NTL_TB":     ("Trout Bog",     (-0.10, 0.95),  "center"),
        "WVWA_BVR":   ("Beaverdam*",    (1.85,  0.00),  "left"),
        "NTL_MO":     ("Monona",        (-0.90, 0.85),  "right"),
        "NTL_ME":     ("Mendota",       (1.00, -0.70),  "left"),
        "NTL_AL":     ("Allequash",     (-0.95, 1.55),  "right"),
        "WVWA_FCR":   ("Falling Creek", (0.85, -1.20),  "left"),
        "WVWA_CCR":   ("Carvins Cove",  (-0.95, 0.90),  "right"),
        "NEON_CRAM":  ("Crampton",      (0.85, -0.60),  "left"),
        "FLARE_SUNP": ("Sunapee",       (-1.05, 0.72),  "right"),
        "NTL_TR":     ("Trout L.",      (-1.05, 1.00),  "right"),
        "NTL_CR":     ("Crystal*",      (-0.90, 0.78),  "right"),
        "NEON_TOOK":  ("Toolik",        (0.85, -0.58),  "left"),
    }
    for i, lk in enumerate(labels):
        lid = lk["lake_id"]
        if lid in label_offsets:
            txt, (dx, dy), ha = label_offsets[lid]
            ax.annotate(
                txt,
                xy=(xs[i], ys[i]),
                xytext=(xs[i] + dx, ys[i] + dy),
                fontsize=6.9,
                fontweight="bold",
                color=C_INK,
                ha=ha,
                va="center",
                arrowprops=dict(arrowstyle="-", color=C_MUTED, lw=0.72, shrinkA=1, shrinkB=3.5),
                zorder=6,
            )

    n_conc_excl = sum(
        1 for lk in labels
        if lk["guilds"][prim]["measured"]["is_locally_excluded"] and lk["guilds"][prim]["power_law"]["p1.0"]["is_locally_excluded"]
    )
    n_meas_excl = sum(1 for lk in labels if lk["guilds"][prim]["measured"]["is_locally_excluded"])
    n_conc_not = sum(
        1 for lk in labels
        if (not lk["guilds"][prim]["measured"]["is_locally_excluded"]) and (not lk["guilds"][prim]["power_law"]["p1.0"]["is_locally_excluded"])
    )
    n_meas_not = len(labels) - n_meas_excl

    ax.text(0.85, 4.34, f"Concordant excluded\n({n_conc_excl} / {n_meas_excl})", fontsize=7.0,
            fontweight="bold", color=C_R2_DK, va="top", ha="left")
    ax.text(11.80, 5.66, f"Concordant not excluded\n({n_conc_not} / {n_meas_not})", fontsize=7.0,
            fontweight="bold", color=C_R1_DK, va="bottom", ha="right")

    # Refined honest multi-guild summary badge in bottom-right corner
    stats_txt = (
        f"{s_p1['full_classification_agreement_n']}/{s_p1['n_lakes']} primary "
        f"({gz_p1['outside_full_regime_match_n']}/{gz_p1['outside_grey_zone_n']} outside gray zone)\n"
        f"{pp1['full_regime_match_n']}/{pp1['n_pairs']} across 4 guilds · MedAE {s_p1['medae_mgl']:.2f} · $r = {s_p1['pearson_r']:.3f}$\n"
        f"MAE {s_p1['mae_mgl']:.2f} · Bias {s_p1['bias_p_minus_meas_mgl']:+.2f} · $p_{{\\mathrm{{eff}}}} \\in [0.37, 2.69]$\n"
        f"*Also has separate EPA NLA visit (2/2 match)"
    )
    ax.text(0.97, 0.03, stats_txt, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6.3, fontweight="bold", color=C_INK,
            bbox=dict(boxstyle="round,pad=0.30", fc="white", ec=C_BORDER, alpha=0.95, lw=0.8), zorder=7)

    ax.set_xlim(0.55, 12.15)
    ax.set_ylim(0.55, 12.15)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Local bound $O_{\\mathrm{loc}}^*$ — measured $A(z)$ (mg L$^{-1}$)")
    ax.set_ylabel("Local bound $O_{\\mathrm{loc}}^*$ — assumed $p = 1$ (mg L$^{-1}$)")
    ax.legend(loc="upper left", fontsize=6.5, frameon=True, facecolor="white",
              edgecolor=C_GRID, framealpha=0.94, handletextpad=0.35, labelspacing=0.28)
    ax.grid(True, color=C_GRID, linewidth=0.55, zorder=0)
    ax.text(0.0, 1.072, "(a)  Paraboloid matches measured bathymetry across 15 lakes",
            transform=ax.transAxes, fontsize=9.8, fontweight="bold", color=C_INK, va="bottom", ha="left", clip_on=False)
    ax.text(0.0, 1.020, "Matched depth horizon $[0, z_{\\max}]$ · cold salmonids (18°C, 5 mg L$^{-1}$, $v_B = 20\\%$)",
            transform=ax.transAxes, fontsize=7.6, color=C_MUTED, va="bottom", ha="left", clip_on=False)

    # ------------------------------------------------------------------
    # PANEL (b): Screening Bounds vs. Published Field Records (5 Lakes)
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    cmap_cases = {c["case_id"]: c for c in opt_a["cases"]}

    ev_greif = cmap_cases["GREIFENSEE_CH"]["profiles"]["pre_intervention_or_anoxic"]["evaluations"]["Cold Salmonids (18C, 5 mg/L)"]["primary_bathymetry"]
    ev_hall  = cmap_cases["HALLWIL_CH"]["profiles"]["post_intervention_or_active"]["evaluations"]["Cold Salmonids (18C, 5 mg/L)"]["primary_bathymetry"]
    ev_crys  = cmap_cases["CRYSTAL_WI_USA"]["profiles"]["pre_intervention_or_anoxic"]["evaluations"]["Cold Salmonids (18C, 5 mg/L)"]["primary_bathymetry"]
    ev_ccr   = cmap_cases["CCR_VA_USA"]["profiles"]["pre_intervention_or_anoxic"]["evaluations"]["Lake Trout (15C, 6 mg/L)"]["primary_bathymetry"]
    ev_fcr   = cmap_cases["FCR_VA_USA"]["profiles"]["pre_intervention_or_anoxic"]["evaluations"]["Lake Trout (15C, 6 mg/L)"]["primary_bathymetry"]

    # Separated explicitly into Primary target (top 3) vs. Lake-trout target (bottom 2)
    rows_plot = [
        (5.10, "Greifensee (CH)\nAug 2008 · Pre-interv.",      ev_greif, C_R2,   C_R2_LT,   C_R2_DK,
         "Regime II · HOx refuge", f"$O_{{\\mathrm{{loc}}}}^*={ev_greif['O_loc']:.2f}<5$ → 2009 local HOx", False),
        (4.10, "Lake Hallwil (CH)\nAug 2015 · Active HOx era",   ev_hall,  C_ADEQ, C_ADEQ_LT, C_ADEQ_DK,
         "Adequate · Active HOx",  f"$T_B={ev_hall['T_B0']:.1f}°$C, $O_{{B,0}}={ev_hall['O_B0']:.1f}$ (since 1986)", False),
        (3.10, "Crystal Lake (WI)\n2011 pre-mix → 2012 GELI",    ev_crys,  C_R3,   C_R3_LT,   C_R3_DK,
         "Warming failure",        "GELI mix: $T_B$ 6.6 → 21.4 °C (lost)", True),
        (1.45, "Carvins Cove (VA)\nJul 2023 · Active HOx era",   ev_ccr,   C_R2,   C_R2_LT,   C_R2_DK,
         "Regime II · 15°C / 6",   f"$O_{{\\mathrm{{loc}}}}^*={ev_ccr['O_loc']:.2f}$ · HOx since 2005", False),
        (0.45, "Falling Creek (VA)\nAug 2014 · Brief HOx-OFF",   ev_fcr,   C_R3,   C_R3_LT,   C_R3_DK,
         "Regime III · 15°C / 6",  f"$O_{{\\mathrm{{loc}}}}^*={ev_fcr['O_loc']:.2f}$ · $\\Pi_O={ev_fcr['Pi_O_display']}$", False),
    ]
    y_pos = [r[0] for r in rows_plot]

    # Soft alternating swimlanes
    for idx_r, row in enumerate(rows_plot):
        y = row[0]
        if idx_r in (1, 4):
            ax2.axhspan(y - 0.43, y + 0.43, color=C_MIST, alpha=0.85, zorder=0)

    # Vertical threshold band (5 to 6 mg/L)
    ax2.axvspan(5.0, 6.0, color=C_ADEQ_LT, alpha=0.45, zorder=0.5)
    ax2.axvline(5.0, color=C_ADEQ, lw=1.35, ls="--", zorder=1)
    ax2.axvline(6.0, color=C_MUTED, lw=1.0, ls=":", zorder=1)
    ax2.text(4.85, 6.02, "$O_c=5$\n(18°C)", fontsize=6.5, fontweight="bold", color=C_ADEQ_DK, ha="right", va="bottom")
    ax2.text(6.15, 6.02, "$O_c=6$\n(15°C)", fontsize=6.5, fontweight="bold", color=C_MUTED, ha="left", va="bottom")

    # Group separator & crisp target tags
    ax2.text(-0.45, 5.70, "Primary target: 18 °C, 5 mg L$^{-1}$", fontsize=6.7, fontweight="bold",
             color=C_ADEQ_DK, ha="left", va="center",
             bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C_ADEQ, lw=0.65, alpha=0.95), zorder=6)
    ax2.axhline(2.38, color=C_BORDER, lw=1.05, ls="--", zorder=1.5)
    ax2.text(-0.45, 2.06, "Lake-trout target: 15 °C, 6 mg L$^{-1}$ (Regime I at 18/5)", fontsize=6.5,
             fontweight="bold", color=C_R3_DK, ha="left", va="center",
             bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C_R3, lw=0.65, alpha=0.95), zorder=6)

    # Subtle vertical divider separating plot range from aligned published-outcome column
    ax2.axvline(17.9, color=C_BORDER, lw=0.85, ls="-", zorder=1)
    ax2.text(18.55, 6.02, "Published field outcome", fontsize=7.0, fontweight="bold",
             color=C_INK, ha="left", va="bottom")

    for idx_r, (y, ylab, ev, col, col_lt, col_dk, badge_hdr, badge_sub, is_crystal) in enumerate(rows_plot):
        ob0 = float(ev["O_B0"])
        oloc = float(ev["O_loc"])
        oglob = float(ev["O_glob"])

        # Shaded inaccessible gap bar + dashed arrow O_loc* -> O_glob*
        if oglob > oloc + 0.15:
            ax2.plot([oloc, oglob], [y, y], color=col if col == C_R2 else "#A7B3BE",
                     lw=5.0, alpha=0.28, solid_capstyle="butt", zorder=2)
            ax2.annotate("", xy=(oglob - 0.35, y), xytext=(oloc + 0.30, y),
                         arrowprops=dict(arrowstyle="->", color=col_dk if col == C_R2 else C_MUTED,
                                         lw=1.0, ls="--"), zorder=3)

        # Directional solid arrow O_{B,0} -> O_loc* showing local mixing reach
        if oloc > ob0 + 0.35:
            ax2.annotate("", xy=(oloc - 0.32, y), xytext=(ob0 + 0.22, y),
                         arrowprops=dict(arrowstyle="-|>", color=col, lw=2.1, mutation_scale=11), zorder=4)
        elif abs(oloc - ob0) > 0.05:
            ax2.plot([ob0, oloc], [y, y], color=col, lw=2.0, zorder=4)

        # Markers
        ax2.scatter([ob0], [y], s=58, color=C_INK, marker="s", edgecolor="white", lw=0.7, zorder=5,
                    label="Initial refuge $O_{B,0}$" if idx_r == 0 else None)
        ax2.scatter([oloc], [y], s=78, color=col, marker="D", edgecolor="white", lw=0.8, zorder=6,
                    label="Local bound $O_{\\mathrm{loc}}^*$" if idx_r == 0 else None)
        ax2.scatter([oglob], [y], s=66, facecolors="white", edgecolors=C_INK, marker="o", lw=1.35, zorder=5,
                    label="Global blend $O_{\\mathrm{glob}}^*$" if idx_r == 0 else None)

        # Crystal Lake special 2011 -> 2012 warming-failure arrow!
        if is_crystal:
            ev_post = cmap_cases["CRYSTAL_WI_USA"]["profiles"]["post_intervention_or_active"]["evaluations"]["Cold Salmonids (18C, 5 mg/L)"]["primary_bathymetry"]
            x_post = float(ev_post["O_B0"])
            ax2.annotate("", xy=(x_post, y - 0.31), xytext=(ob0, y - 0.06),
                         arrowprops=dict(arrowstyle="-|>", color=C_R3_DK, lw=1.5, ls="-",
                                         connectionstyle="arc3,rad=0.18", mutation_scale=10), zorder=6)
            ax2.scatter([x_post], [y - 0.32], s=78, color=C_R3, marker="X", edgecolor="white", lw=0.7, zorder=7,
                        label="2012 mix ($T_B=21.4°$C > $T_c$)")
            ax2.text(x_post + 0.50, y - 0.32, "2012: 21.4°C", fontsize=6.1, color=C_R3_DK,
                     fontweight="bold", va="center", ha="left")

        # Clean aligned outcome badge in right column
        ax2.add_patch(patches.FancyBboxPatch(
            (18.55, y - 0.29), 13.5, 0.58,
            boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor=col_lt, edgecolor=col, linewidth=0.85, zorder=4
        ))
        ax2.text(19.05, y + 0.09, badge_hdr, fontsize=6.8, fontweight="bold", color=col_dk,
                 va="center", ha="left", zorder=5)
        ax2.text(19.05, y - 0.13, badge_sub, fontsize=6.15, color=C_INK,
                 va="center", ha="left", zorder=5)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r[1] for r in rows_plot], fontsize=7.6, fontweight="bold", color=C_INK)
    ax2.set_xlim(-0.7, 32.6)
    ax2.set_xticks([0, 3, 6, 9, 12, 15, 18])
    ax2.set_ylim(-0.35, 6.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color(C_BORDER)
    ax2.set_xlabel("Dissolved oxygen (mg L$^{-1}$) — measured / morphometry-matched $A(z)$")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=4, fontsize=6.4,
               frameon=False, columnspacing=1.1, handletextpad=0.35)
    ax2.grid(True, axis="x", color=C_GRID, lw=0.55, zorder=0)
    ax2.text(0.0, 1.072, "(b)  Screening bounds vs. published field records (5 lakes)",
             transform=ax2.transAxes, fontsize=9.8, fontweight="bold", color=C_INK, va="bottom", ha="left", clip_on=False)
    ax2.text(0.0, 1.020, "Solid arrow: local mixing reach ($O_{B,0} \\to O_{\\mathrm{loc}}^*$); dashed arrow: inaccessible gap ($O_{\\mathrm{loc}}^* \\to O_{\\mathrm{glob}}^*$)",
             transform=ax2.transAxes, fontsize=7.5, color=C_MUTED, va="bottom", ha="left", clip_on=False)

    png_path = os.path.join(FIG_DIR, "fig7_real_bathymetry_and_cases.png")
    svg_path = os.path.join(FIG_DIR, "fig7_real_bathymetry_and_cases.svg")
    pdf_path = os.path.join(FIG_DIR, "fig7_real_bathymetry_and_cases.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"  [SAVED] {png_path}, .svg & .pdf")


# ==============================================================================
# 5. MARKDOWN SUMMARY TABLES EXPORT
# ==============================================================================

def write_markdown_tables(opt_b, opt_a):
    prim = "Cold Salmonids (18C, 5 mg/L)"
    lt = "Lake Trout (15C, 6 mg/L)"
    lines = [
        "# Real-World Empirical Anchor Validation Summary Tables",
        "",
        "## Table 1. Matched-Depth Measured Bathymetry $A(z)$ vs. Assumed Paraboloid ($p=1.0$) Across 15 U.S. Lakes (Primary Guild: 18°C, 5 mg L$^{-1}$, $v_B=20\\%$)",
        "*Both measured $A(z)$ and power-law $p$ are evaluated on the exact same full-basin depth horizon $[0, z_{\\max,\\mathrm{matched}}]$ ($z_{\\max,\\mathrm{matched}} = \\max(z_{\\mathrm{hypso}}, z_{\\mathrm{prof}})$), extending the bottommost CTD reading cleanly to $z_{\\max,\\mathrm{matched}}$.*",
        "",
        "| Lake (State) | Origin | $z_{\\max,\\mathrm{matched}}$ (m) | $p_{\\mathrm{eff}}$ | $T_{B,0}$ (°C) | $O_{B,0}$ (mg/L) | $O_{\\mathrm{loc}}^*$ Meas. | $O_{\\mathrm{loc}}^*$ ($p=1$) | $\\Delta O_{\\mathrm{loc}}^*$ | $O_{\\mathrm{glob}}^*$ Meas. | $\\Pi_O$ Meas. | Regime (Meas.) | Regime ($p=1$) | $M_{\\mathrm{O_2,min}}$ Meas. (kg) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|",
    ]

    short_reg = {
        "Already_Adequate": "Adequate",
        "Regime_I_Mixable": "Regime I (Not Excl.)",
        "Regime_II_Inaccessible_Reversal": "Regime II (Reversal)",
        "Regime_III_Global_Deficit": "Regime III (Deficit)",
        "Warm_No_Refuge": "Warm (No Refuge)",
    }

    for lk in opt_b["lakes"]:
        rm = lk["guilds"][prim]["measured"]
        rp = lk["guilds"][prim]["power_law"]["p1.0"]
        diff = rp["O_loc"] - rm["O_loc"]
        mo2 = f"{rm['M_O2_min_kg']:,.0f}" if rm["M_O2_min_kg"] is not None else "—"
        nla_tag = " *" if lk["epa_nla_crosscheck"] is not None else ""
        lines.append(
            f"| {lk['lake_name']} ({lk['state']}){nla_tag} | {lk['lake_origin']} | {lk['z_max_matched_m']:.1f} | {lk['effective_power_law_p']:.2f} "
            f"| {rm['T_B0']:.2f} | {rm['O_B0']:.2f} | {rm['O_loc']:.2f} | {rp['O_loc']:.2f} | {diff:+.2f} "
            f"| {rm['O_glob']:.2f} | {rm['Pi_O_display']} | {short_reg[rm['regime']]} | {short_reg[rp['regime']]} | {mo2} |"
        )

    cap_p1 = opt_b["profile_capped_horizon_check"]["p1.0"]
    lines += [
        "",
        "*Note*: Asterisk (`*`) indicates sites that also have a separate EPA NLA survey visit (Crystal Lake WI `2007_NLA06608-1166_V1` and Beaverdam Reservoir VA `2017_NLA17_VA-HP003_V1`); the tabulated and Fig. 7a plotted values above use each site's monitoring-program summer profile (e.g., Beaverdam Reservoir LakeBeD profile, not its separate 2017 NLA visit). One non-physical sensor spike in raw Toolik Lake data (`z=8.0 m`, `DO=93.0 mg/L > 25 mg/L`) was removed by the standard Stage-2 physical QC filter.",
        "",
        "## Table 2. Matched-Depth Bathymetry Approximation Accuracy Across Hypsographic Exponents and Ecological Guilds ($N=15$ Real U.S. Lakes)",
        "",
        "| Ecological Guild | Exponent $p$ | MAE (mg/L) | MedAE (mg/L) | Bias ($p - \\mathrm{meas}$) | Pearson $r$ | Binary Excl. Match | Full Regime Match | Hypoxic 3-Regime Match |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for gname, _, _ in GUILDS:
        for p_val in P_LIST:
            s = opt_b["summary_by_guild"][gname][f"p{p_val:.1f}"]
            lines.append(
                f"| {gname} | $p={p_val:.1f}$ | {s['mae_mgl']:.2f} | {s['medae_mgl']:.2f} | {s['bias_p_minus_meas_mgl']:+.2f} "
                f"| {s['pearson_r']:.3f} | {s['binary_exclusion_agreement_n']}/15 ({s['binary_exclusion_agreement_pct']:.1f}%) "
                f"| {s['full_classification_agreement_n']}/15 ({s['full_classification_agreement_pct']:.1f}%) "
                f"| {s['hypoxic_3regime_agreement_n']}/{s['hypoxic_3regime_n']} ({s['hypoxic_3regime_agreement_pct']:.1f}%) |"
            )

    lines += [
        "",
        f"*Profile-capped horizon check ($[0, z_{{\\mathrm{{prof,max}}}}]$ for both measured $A(z)$ and $p=1.0$, primary 18°C/5 mg L$^{{-1}}$ guild)*: "
        f"MAE = {cap_p1['mae_mgl']:.2f} mg/L, MedAE = {cap_p1['medae_mgl']:.2f} mg/L, Bias = {cap_p1['bias_p_minus_meas_mgl']:+.2f} mg/L, "
        f"$r = {cap_p1['pearson_r']:.3f}$, Full match = {cap_p1['full_classification_agreement_n']}/15, "
        f"Hypoxic 3-regime match = {cap_p1['hypoxic_3regime_agreement_n']}/{cap_p1['hypoxic_3regime_n']}.",
        "",
        "### Table 2b. Outside-Gray-Zone Concordance ($|O_{\\mathrm{loc},p=1}^* - O_c| > 0.5\\,\\mathrm{mg\\,L^{-1}}$) Across All 4 Ecological Guilds ($N=15$ Lakes)",
        "",
        "| Ecological Guild | All-15 Full Match | All-15 Binary Excl. | In $\\pm 0.5$ Gray Zone | Outside Gray Zone Full Match | Outside Gray Zone Binary Excl. | Outside-Gray-Zone Mismatches |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for gname, _, _ in GUILDS:
        s1 = opt_b["summary_by_guild"][gname]["p1.0"]
        gz1 = s1["gray_zone_pm0.5"]
        mm_txt = ", ".join(f"{m['lake_name']} ($p_{{\\mathrm{{eff}}}}={m['p_eff']:.2f}$)" for m in gz1["outside_mismatches"]) or "None"
        lines.append(
            f"| {gname} | {s1['full_classification_agreement_n']}/15 ({s1['full_classification_agreement_pct']:.1f}%) "
            f"| {s1['binary_exclusion_agreement_n']}/15 ({s1['binary_exclusion_agreement_pct']:.1f}%) "
            f"| {gz1['in_grey_zone_n']} "
            f"| {gz1['outside_full_regime_match_n']}/{gz1['outside_grey_zone_n']} ({gz1['outside_full_regime_match_pct']:.1f}%) "
            f"| {gz1['outside_binary_excl_match_n']}/{gz1['outside_grey_zone_n']} ({gz1['outside_binary_excl_match_pct']:.1f}%) "
            f"| {mm_txt} |"
        )
    pp1 = opt_b["pooled_4guild_p1_summary"]
    lines += [
        f"| **Pooled (4 guilds × 15 lakes)** | **{pp1['full_regime_match_n']}/{pp1['n_pairs']} ({pp1['full_regime_match_pct']:.1f}%)** "
        f"| **{pp1['binary_excl_match_n']}/{pp1['n_pairs']} ({pp1['binary_excl_match_pct']:.1f}%)** "
        f"| **{pp1['in_grey_zone_n']}** "
        f"| **{pp1['outside_full_regime_match_n']}/{pp1['outside_grey_zone_n']} ({pp1['outside_full_regime_match_pct']:.1f}%)** "
        f"| **{pp1['outside_binary_excl_match_n']}/{pp1['outside_grey_zone_n']} ({pp1['outside_binary_excl_match_pct']:.1f}%)** "
        f"| 3 steep conical basins + 1 $O_{{B,0}}$ boundary shift |",
        "",
        "## Table 3. Retrospective Screening of 5 Documented Historical Field Cases",
        "",
        "| Lake (Location) | Profile Date & State | Bathymetry | $T_{B,0}$ (°C) | $O_{B,0}$ (mg L$^{-1}$) | $O_{\\mathrm{loc}}^*$ / $O_{\\mathrm{glob}}^*$ (18°C, 5) | $O_{\\mathrm{loc}}^*$ / $O_{\\mathrm{glob}}^*$ (15°C, 6) | $\\Pi_O$ (18°C, 5 / 15°C, 6) | Regime (18°C, 5) | Regime (15°C, 6) | $M_{\\mathrm{O_2,min}}$ (kg)† | Published Field Outcome & Primary DOI |",
        "|---|---|---|---:|---:|---|---|---|---|---:|---|",
    ]

    case_rows_md = [
        ("GREIFENSEE_CH", "pre_intervention_or_anoxic", "Profile: Canton Zürich AWEL / Eawag Datalakes (dataset 1470, file 2945144). Canton Zürich rejected destratification and installed a localized HOx fish refuge in 2009 (depletion context: `10.1021/es301422r`)."),
        ("GREIFENSEE_CH", "post_intervention_or_active", "Profile: Canton Zürich AWEL / Eawag Datalakes (dataset 1470, file 2945145). Pelagic station outside localized 2009 HOx refuge remains hypoxic (depletion context: `10.1021/es301422r`, `10.1038/s41598-019-54486-3`)."),
        ("FCR_VA_USA", "pre_intervention_or_anoxic", "Brief experimental HOx shutoff (residual DO at 6–7 m); side-stream HOx restored bottom DO 0.21→7.40 mg/L at 10–12°C (`10.1016/j.watres.2014.09.002`)."),
        ("FCR_VA_USA", "post_intervention_or_active", "Consistent with active HOx (25 kg O2/d) during summer stratification (`10.1016/j.watres.2014.09.002`)."),
        ("CCR_VA_USA", "pre_intervention_or_anoxic", "Profile: Water Quality Portal (`21VASWCB-4ACRV006.19`). Consistent with active pure-O2 bubble-plume HOx era (since 2005); induced HOD documented (`10.1016/j.watres.2008.12.053`)."),
        ("CRYSTAL_WI_USA", "pre_intervention_or_anoxic", "Natural pre-mixing cold refuge before 2012–2013 GELI mechanical destratification (`10.1139/cjfas-2014-0346`)."),
        ("CRYSTAL_WI_USA", "post_intervention_or_active", "GELI mechanical mixing raised 18 m DO 2.8→5.2 mg L⁻¹ while warming refuge 6.6→21.4 °C; reported ~90% cold-water smelt mortality (`10.1139/cjfas-2014-0346`)."),
        ("HALLWIL_CH", "post_intervention_or_active", "Profile: Canton Aargau / Eawag Datalakes (dataset 1323, file 2919323). Consistent with active post-1986 HOx (5.7 °C whitefish refuge; no pre-1986 digital CTD available; context: `10.1021/es980418l`, `10.1021/es301422r`)."),
    ]
    cmap = {c["case_id"]: c for c in opt_a["cases"]}
    for cid, pname, outcome in case_rows_md:
        c = cmap[cid]
        pr = c["profiles"][pname]
        e18 = pr["evaluations"][prim]["primary_bathymetry"]
        e15 = pr["evaluations"][lt]["primary_bathymetry"]
        btype = pr["evaluations"][prim]["primary_bathymetry_type"]
        ol18 = f"{e18['O_loc']:.2f}" if e18["O_loc"] is not None else "N/A"
        og18 = f"{e18['O_glob']:.2f}" if e18["O_glob"] is not None else "N/A"
        ol15 = f"{e15['O_loc']:.2f}" if e15["O_loc"] is not None else "N/A"
        og15 = f"{e15['O_glob']:.2f}" if e15["O_glob"] is not None else "N/A"
        if e18["M_O2_min_kg"] is not None:
            mo2_s = f"{e18['M_O2_min_kg']:,.0f} (18/5)"
        elif e15["M_O2_min_kg"] is not None:
            mo2_s = f"{e15['M_O2_min_kg']:,.0f} (15/6)"
        else:
            mo2_s = "—"
        state_lbl = pr["display_state_label"]
        lines.append(
            f"| {c['lake_name']} ({c['location']}) | {pr['date']} ({state_lbl}) | {btype} "
            f"| {e18['T_B0']:.2f} | {e18['O_B0']:.2f} | {ol18} / {og18} | {ol15} / {og15} | {e18['Pi_O_display']} / {e15['Pi_O_display']} "
            f"| {short_reg[e18['regime']]} | {short_reg[e15['regime']]} | {mo2_s} | {outcome} |"
        )
    lines += [
        "",
        "†*$M_{\\mathrm{O_2,min}}$ criterion tag*: `(18/5)` evaluates the ideal net dissolved oxygen inventory lower bound under the primary 18 °C / 5 mg L$^{-1}$ criterion; `(15/6)` evaluates the stricter 15 °C / 6 mg L$^{-1}$ lake-trout criterion where the primary criterion is met (Falling Creek 2014-08-04: 90 kg; Carvins Cove 2023-07-05: 1,838 kg). Under 15 °C / 6 mg L$^{-1}$, Falling Creek (2014-08-04) has ceilings 4.60 / 4.63 mg L$^{-1}$ and Carvins Cove (2023-07-05) has ceilings 5.60 / 6.12 mg L$^{-1}$, matching the markers plotted in Fig. 7b.",
    ]

    out_md = os.path.join(RESULTS_DIR, "real_anchors_tables.md")
    with open(out_md, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  [SAVED] {out_md}")


def main():
    out_json = os.path.join(RESULTS_DIR, "real_anchors_validation.json")
    if "--fig-only" in sys.argv and os.path.exists(out_json):
        with open(out_json) as f:
            payload = json.load(f)
        opt_b = payload["measured_bathymetry_validation"]
        opt_a = payload["historical_field_cases"]
        print("Loaded cached real_anchors_validation.json; rendering Figure 7 triplet only...")
        make_fig7(opt_b, opt_a)
        return

    with open(os.path.join(DATA_DIR, "bathymetry_sources_verified.json")) as f:
        bathy_data = json.load(f)
    with open(os.path.join(DATA_DIR, "historical_cases_verified.json")) as f:
        cases_data = json.load(f)
    nla_prof_df = pd.read_csv(os.path.join(PROC_DIR, "nla_profiles_clean.csv"))

    print("Running Measured Bathymetry Validation: A(z) vs. Power-Law Hypsography (15 real U.S. lakes)...")
    opt_b = run_measured_bathymetry_validation(bathy_data, nla_prof_df)

    print("Running Historical Field Cases: Retrospective Screening of 5 Documented Historical Field Cases...")
    opt_a = run_historical_cases_screening(cases_data)

    payload = {
        "measured_bathymetry_validation": opt_b,
        "historical_field_cases": opt_a,
    }
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"  [SAVED] {out_json}")

    write_markdown_tables(opt_b, opt_a)
    if "--no-fig" in sys.argv:
        print("Skipping Figure 7 rendering (--no-fig).")
    else:
        print("Rendering Figure 7 (300 DPI PNG + vector SVG + PDF)...")
        make_fig7(opt_b, opt_a)

    # Concise verification summary to stdout
    prim = "Cold Salmonids (18C, 5 mg/L)"
    print("\n=== MEASURED BATHYMETRY SUMMARY (15 REAL U.S. LAKES — PRIMARY 18C, 5 mg/L) ===")
    for p_val in P_LIST:
        s = opt_b["summary_by_guild"][prim][f"p{p_val:.1f}"]
        sh = opt_b["primary_hypoxic_subset_summary"][f"p{p_val:.1f}"]
        print(
            f"  p={p_val:.1f}: MAE={s['mae_mgl']:.3f}, MedAE={s['medae_mgl']:.3f}, Bias={s['bias_p_minus_meas_mgl']:+.3f}, "
            f"r={s['pearson_r']:.4f} | BinMatch={s['binary_exclusion_agreement_n']}/15 ({s['binary_exclusion_agreement_pct']}%), "
            f"FullMatch={s['full_classification_agreement_n']}/15 ({s['full_classification_agreement_pct']}%), "
            f"Hyp3Reg={s['hypoxic_3regime_agreement_n']}/{s['hypoxic_3regime_n']} | HypOnly MAE={sh['mae_mgl']:.3f}"
        )
    print(f"  Max LP vs Hull diff (Bathymetry): {opt_b['max_lp_vs_hull_diff_mgl']:.2e}")
    print(f"  QC dropped points: {opt_b['qc_dropped_points']}")

    print("\n=== EXTENDED GUILD CONCORDANCE & ±0.5 GRAY-ZONE SUMMARY (p=1.0 vs Measured) ===")
    for gname, _, _ in GUILDS:
        s = opt_b["summary_by_guild"][gname]["p1.0"]
        gz = s["gray_zone_pm0.5"]
        print(
            f"  {gname:30s}: MAE={s['mae_mgl']:.3f}, MedAE={s['medae_mgl']:.3f}, "
            f"BinMatch={s['binary_exclusion_agreement_n']}/15 ({s['binary_exclusion_agreement_pct']}%), "
            f"FullMatch={s['full_classification_agreement_n']}/15 ({s['full_classification_agreement_pct']}%), "
            f"InGZ={gz['in_grey_zone_n']}, OutGZ Full={gz['outside_full_regime_match_n']}/{gz['outside_grey_zone_n']} ({gz['outside_full_regime_match_pct']}%), "
            f"OutGZ Bin={gz['outside_binary_excl_match_n']}/{gz['outside_grey_zone_n']} ({gz['outside_binary_excl_match_pct']}%), "
            f"OutGZ Mismatches={[m['lake_id'] for m in gz['outside_mismatches']]}"
        )
    pp1 = opt_b["pooled_4guild_p1_summary"]
    print(
        f"  POOLED (4 guilds x 15 lakes)  : Full={pp1['full_regime_match_n']}/{pp1['n_pairs']} ({pp1['full_regime_match_pct']}%), "
        f"Bin={pp1['binary_excl_match_n']}/{pp1['n_pairs']} ({pp1['binary_excl_match_pct']}%), "
        f"InGZ={pp1['in_grey_zone_n']}, OutGZ Full={pp1['outside_full_regime_match_n']}/{pp1['outside_grey_zone_n']} ({pp1['outside_full_regime_match_pct']}%), "
        f"OutGZ Bin={pp1['outside_binary_excl_match_n']}/{pp1['outside_grey_zone_n']} ({pp1['outside_binary_excl_match_pct']}%)"
    )

    print("\n=== EPA NLA DIRECT CROSS-CHECKS (2 MATCHED SITES) ===")
    for lk in opt_b["lakes"]:
        nc = lk["epa_nla_crosscheck"]
        if nc:
            print(
                f"  {lk['lake_name']} ({nc['visit_key']}): Meas Oloc={nc['measured']['O_loc']:.2f} ({nc['measured']['regime']}) "
                f"vs p=1 Oloc={nc['p1.0']['O_loc']:.2f} ({nc['p1.0']['regime']}), diff={nc['O_loc_diff_p1_minus_meas']:+.2f}"
            )

    print("\n=== HISTORICAL FIELD CASES SUMMARY (5 HISTORICAL CASES) ===")
    print(f"  Max LP vs Hull diff (Historical Cases): {opt_a['max_lp_vs_hull_diff_mgl']:.2e}")
    for c in opt_a["cases"]:
        for pname, pr in c["profiles"].items():
            e18 = pr["evaluations"][prim]["primary_bathymetry"]
            e15 = pr["evaluations"]["Lake Trout (15C, 6 mg/L)"]["primary_bathymetry"]
            print(
                f"  {c['case_id']:14s} | {pr['display_state_label'][:34]:34s} ({pr['date']}) | TB0={e18['T_B0']:5.2f} OB0={e18['O_B0']:4.2f} "
                f"| 18C/5: Oloc={e18['O_loc']} PiO={e18['Pi_O_display']} {e18['regime']} (MO2={e18['M_O2_min_kg']} kg) "
                f"| 15C/6: Oloc={e15['O_loc']} PiO={e15['Pi_O_display']} {e15['regime']} (MO2={e15['M_O2_min_kg']} kg)"
            )


if __name__ == "__main__":
    main()
