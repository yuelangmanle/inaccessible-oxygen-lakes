#!/usr/bin/env python3
"""
03_run_fv_simulations.py
1D Finite-Volume Advection-Diffusion-Reaction PDE Verification, Biogeochemical
SOD/Reaeration Stress-Testing, Climate-Warming Counterfactuals (+1/+2/+3 C),
1,000-Resample Unique-Lake Bootstrap CIs, and Master Verified Results Export.
"""

import json
import os
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import solve_banded

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"
SCRIPTS_DIR = BASE_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import importlib.util
_spec = importlib.util.spec_from_file_location("feas", SCRIPTS_DIR / "02_compute_mixing_bounds.py")
feas = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(feas)


def _sanitize_json(obj):
    """Recursively convert non-finite floats (NaN/Inf) to None for strict RFC 8259 JSON."""
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


# ==============================================================================
# 1. HENRY'S LAW O2 SATURATION (Benson & Krause 1984 freshwater exact polynomial)
# ==============================================================================

def do_saturation_mgl(T_c):
    """Exact freshwater dissolved oxygen saturation (mg/L at 1 atm, Benson & Krause 1984)."""
    Tk = np.asarray(T_c, dtype=float) + 273.15
    ln_c = (
        -139.34411
        + 1.575701e5 / Tk
        - 6.642308e7 / (Tk ** 2)
        + 1.243800e10 / (Tk ** 3)
        - 8.621949e11 / (Tk ** 4)
    )
    return np.exp(ln_c)


# ==============================================================================
# 2. 1D CONSERVATIVE FINITE-VOLUME PDE SOLVER IN CUMULATIVE VOLUME COORDINATE
# ==============================================================================

def step_backward_euler_fv(phi, dv, D_face, dt, source=None, linear_sink=None):
    """
    Strictly conservative, unconditionally stable, monotone Backward-Euler 1D finite-volume step
    on cell volumes dv (bottom-to-top, sum(dv)=1) with interface diffusivities D_face[0..M-2] >= 0
    and no-flux boundaries F_{-1/2} = F_{M-1/2} = 0:
      dv_i * (phi_i^{n+1} - phi_i^n) / dt = F_{i+1/2}^{n+1} - F_{i-1/2}^{n+1} + dv_i*(S_i - k_i*phi_i^{n+1})
    where F_{i+1/2} = g_{i+1/2} * (phi_{i+1} - phi_i), g_{i+1/2} = D_face[i] / (0.5*(dv_i + dv_{i+1})).
    """
    M = len(dv)
    d_dist = 0.5 * (dv[:-1] + dv[1:])
    g = D_face / np.maximum(d_dist, 1e-12)  # conductance at M-1 internal faces

    # Tridiagonal matrix A * phi^{n+1} = rhs
    ab = np.zeros((3, M), dtype=float)
    diag = dv / dt
    if linear_sink is not None:
        diag = diag + dv * linear_sink
    diag[:-1] += g
    diag[1:] += g
    ab[1, :] = diag
    ab[0, 1:] = -g    # superdiagonal
    ab[2, :-1] = -g   # subdiagonal

    rhs = (dv / dt) * phi
    if source is not None:
        rhs = rhs + dv * source
    return solve_banded((1, 1), ab, rhs)


def run_conservative_pde_protocol(dv, Tb, Ob, m_idx, v_B, T_c, protocol_type, rng, n_steps=60):
    """
    Simulate one conservative mixing protocol D(v, t) >= 0 and track (T_B(t), O_B(t)).
    Returns (max_O_under_Tc, trajectory_T_B, trajectory_O_B, mass_conservation_err).
    """
    M = len(dv)
    V = np.cumsum(dv)
    v_faces = V[:-1]  # M-1 internal interfaces in (0, 1)

    T = Tb.copy()
    O = Ob.copy()
    T_mass0 = float(np.sum(dv * T))
    O_mass0 = float(np.sum(dv * O))

    # Choose protocol parameters
    if protocol_type == "uniform":
        D0 = 10.0 ** rng.uniform(-4.5, -1.5)
        D_base = np.full(M - 1, D0)
        time_mod = lambda s: 1.0
    elif protocol_type == "localized_plume":
        v_center = rng.uniform(0.10, 0.85)
        width = rng.uniform(0.05, 0.30)
        D0 = 10.0 ** rng.uniform(-3.5, -0.8)
        D_base = D0 * np.exp(-0.5 * ((v_faces - v_center) / width) ** 2)
        time_mod = lambda s: 1.0
    elif protocol_type == "two_cutoff_slab":
        # Realistic targeted partial-depth mixing between v_low and v_high (leaves deep core or top unmixed)
        v_lo = rng.uniform(0.0, v_B * 0.95)
        v_hi = rng.uniform(v_B * 1.05, 1.0)
        D0 = 10.0 ** rng.uniform(-3.0, -0.5)
        D_base = D0 * ((v_faces >= v_lo) & (v_faces <= v_hi)).astype(float) + 1e-9
        time_mod = lambda s: 1.0
    else:  # stochastic space-time pulsing
        D0 = 10.0 ** rng.uniform(-4.0, -1.0)
        v_c1 = rng.uniform(0.05, 0.90)
        v_c2 = rng.uniform(0.05, 0.90)
        w1, w2 = rng.uniform(0.05, 0.25), rng.uniform(0.05, 0.25)
        D_base = D0 * np.exp(-0.5 * ((v_faces - v_c1) / w1) ** 2)
        D_alt = D0 * np.exp(-0.5 * ((v_faces - v_c2) / w2) ** 2)
        time_mod = lambda s: (1.0 if s < 0.5 else 0.0)

    dt = 0.25
    traj_T = [float(np.sum(dv[:m_idx + 1] * T[:m_idx + 1]) / v_B)]
    traj_O = [float(np.sum(dv[:m_idx + 1] * O[:m_idx + 1]) / v_B)]

    for step in range(n_steps):
        frac = step / max(n_steps - 1, 1)
        if protocol_type == "pulsed":
            D_f = D_base if frac < 0.5 else D_alt
        else:
            D_f = D_base * time_mod(frac)
        T = step_backward_euler_fv(T, dv, D_f, dt)
        O = step_backward_euler_fv(O, dv, D_f, dt)
        traj_T.append(float(np.sum(dv[:m_idx + 1] * T[:m_idx + 1]) / v_B))
        traj_O.append(float(np.sum(dv[:m_idx + 1] * O[:m_idx + 1]) / v_B))

    mass_err = max(abs(float(np.sum(dv * T)) - T_mass0), abs(float(np.sum(dv * O)) - O_mass0))
    traj_T = np.array(traj_T)
    traj_O = np.array(traj_O)
    feasible = traj_T <= T_c + 1e-12
    best_O = float(np.max(traj_O[feasible])) if np.any(feasible) else np.nan
    return best_O, traj_T, traj_O, mass_err


def run_biogeochemical_sod_stress(z, T_raw, O_raw, p, v_B, T_c, sod_gm2d, days=14,
                                  reaeration_md=0.0, surf_heat_cd=0.0):
    """
    Simulate realistic 1D vertical eddy-diffusion mixing over `days` (dt = 0.25 day)
    with hypsographic benthic Sediment Oxygen Demand (SOD in g O2/m2/d), optional
    surface air-water gas exchange (k_gas in m/d), and optional surface solar heating.
    Tests 18 mixing intensities/plume depths (6 uniform & 12 targeted partial-depth slabs)
    and returns max O_B achieved while T_B <= T_c!
    """
    built = feas.build_volume_layers(z, T_raw, O_raw, p=p, v_B=v_B)
    dv, Tb, Ob, V, m_idx = built
    z_max = float(z[-1])
    M = len(dv)
    V_edges = np.concatenate([[0.0], V])  # bottom-up cumulative volume 0..1

    # Exact paraboloid/power-law sediment area-to-volume ratio per cell (1/m):
    # A(v)/A_0 = v^(p/(p+1)), V_tot / A_0 = z_max / (p+1)
    # => delta_A_i / delta_V_i = (p+1)/z_max * (V_top^(p/(p+1)) - V_bot^(p/(p+1))) / dv_i
    # Note: for cylindrical p=0, bottom cell receives bottom-area SOD (1/z_max / dv_0).
    if p > 0:
        a_edges = V_edges ** (p / (p + 1.0))
        sed_a_over_v = ((p + 1.0) / z_max) * (a_edges[1:] - a_edges[:-1]) / np.maximum(dv, 1e-12)
    else:
        sed_a_over_v = np.zeros(M)
        sed_a_over_v[0] = 1.0 / (z_max * max(dv[0], 1e-12))

    # Surface area-to-volume ratio of top cell (index M-1) for gas exchange & heating
    surf_a_over_v = np.zeros(M)
    surf_a_over_v[-1] = ((p + 1.0) / z_max) / max(dv[-1], 1e-12)

    dt = 0.25  # days
    n_steps = int(round(days / dt))
    v_faces = V[:-1]

    # Sweep 18 mixing intensities & plume depths to find best achievable O_B under T_B <= T_c
    # and verify Theorem 3's exact open-surface reaeration upper bound at every feasible step:
    #   O_B(t) <= O_loc* + cum_dO_surf_tot(t), where cum_dO_surf_tot = sum (A_s/V_tot)*k_L*[O_sat - O_s]_+ * dt
    #   and the trivial whole-mass-credited refuge upper bound O_loc* + (1/v_B)*cum_dO_surf_tot(t).
    best_O_overall = -np.inf
    best_traj = None
    best_cum_dO_surf_tot = 0.0
    max_open_exc_thm3 = -np.inf
    max_open_exc_refuge = -np.inf
    O_loc_ref = feas.solve_local_bound_hull(dv, Tb, Ob, V, m_idx, v_B, T_c)

    configs = (
        [("uniform", d0, 0.0, 1.0) for d0 in [1e-4, 5e-4, 2e-3, 1e-2, 5e-2, 2e-1]]
        + [("slab", d0, 0.0, vh) for d0 in [5e-3, 5e-2, 3e-1] for vh in [0.35, 0.55, 0.75, 0.90]]
    )

    for mode, d0, vlo, vhi in configs:
        T = Tb.copy()
        O = Ob.copy()
        if mode == "uniform":
            D_f = np.full(M - 1, d0)
        else:
            D_f = d0 * ((v_faces >= vlo) & (v_faces <= vhi)).astype(float) + 1e-7

        tr_T = [float(np.sum(dv[:m_idx + 1] * T[:m_idx + 1]) / v_B)]
        tr_O = [float(np.sum(dv[:m_idx + 1] * O[:m_idx + 1]) / v_B)]
        cum_dO_surf_tot = 0.0  # mg/L added per unit TOTAL lake volume V_tot
        tr_surf = [0.0]

        for _ in range(n_steps):
            # Temperature step (optional surface solar heating)
            T_src = np.zeros(M)
            if surf_heat_cd > 0:
                top_mask = V >= 0.80
                if np.any(top_mask):
                    T_src[top_mask] = surf_heat_cd
            T = step_backward_euler_fv(T, dv, D_f, dt, source=T_src)

            # Oxygen step: Michaelis-Menten SOD + optional surface reaeration
            sod_sink_rate = sod_gm2d * sed_a_over_v / (O + 0.5)
            o_src = np.zeros(M)
            o_lin_sink = sod_sink_rate.copy()
            k_surf = 0.0
            o_sat = 0.0
            if reaeration_md > 0:
                o_sat = float(do_saturation_mgl(T[-1]))
                k_surf = reaeration_md * surf_a_over_v[-1]
                o_src[-1] += k_surf * o_sat
                o_lin_sink[-1] += k_surf

            O = step_backward_euler_fv(O, dv, D_f, dt, source=o_src, linear_sink=o_lin_sink)
            O = np.maximum(O, 0.0)
            if reaeration_md > 0:
                # Exact implicit positive surface O2 influx per unit TOTAL lake volume:
                # dv[-1] * k_surf * [o_sat - O[-1]]_+ * dt = ((p+1)/z_max) * k_L * [o_sat - O[-1]]_+ * dt
                dO_step = float(dv[-1] * k_surf * max(0.0, o_sat - O[-1]) * dt)
                cum_dO_surf_tot += dO_step

            tB = float(np.sum(dv[:m_idx + 1] * T[:m_idx + 1]) / v_B)
            oB = float(np.sum(dv[:m_idx + 1] * O[:m_idx + 1]) / v_B)
            tr_T.append(tB)
            tr_O.append(oB)
            tr_surf.append(cum_dO_surf_tot)

            if tB <= T_c + 1e-9 and np.isfinite(O_loc_ref):
                exc_thm3 = oB - (O_loc_ref + cum_dO_surf_tot)
                exc_ref = oB - (O_loc_ref + cum_dO_surf_tot / v_B)
                if exc_thm3 > max_open_exc_thm3:
                    max_open_exc_thm3 = exc_thm3
                if exc_ref > max_open_exc_refuge:
                    max_open_exc_refuge = exc_ref

        tr_T = np.array(tr_T)
        tr_O = np.array(tr_O)
        tr_surf = np.array(tr_surf)
        ok = tr_T <= T_c + 1e-9
        if np.any(ok):
            idx_mx = int(np.argmax(np.where(ok, tr_O, -np.inf)))
            mx = float(tr_O[idx_mx])
            if mx > best_O_overall:
                best_O_overall = mx
                best_traj = (tr_T, tr_O)
                best_cum_dO_surf_tot = float(tr_surf[idx_mx])

    return (
        float(best_O_overall) if np.isfinite(best_O_overall) else np.nan,
        best_traj,
        {
            "cum_dO_surf_tot_at_peak_mgl": best_cum_dO_surf_tot,
            "max_exc_open_thm3_mgl": float(max_open_exc_thm3) if np.isfinite(max_open_exc_thm3) else np.nan,
            "max_exc_open_refuge_mgl": float(max_open_exc_refuge) if np.isfinite(max_open_exc_refuge) else np.nan,
        },
    )


# ==============================================================================
# 3. CLIMATE-WARMING COUNTERFACTUALS (+1, +2, +3 C)
# ==============================================================================

def run_warming_counterfactuals(grouped, meta_idx, p=1.0, v_B=0.20, T_c=18.0, O_c=5.0):
    """
    Stylized Warming Sensitivity Scenarios (+0, +1, +2, +3 C across ALL 3,385 NLA visits):
      Branch A (Fixed-DO / Mass-Conserving Thermal-Only): observed DO unchanged at every depth
        - uniform_fixed_do
        - epilimnion_amplified_fixed_do
      Branch B (Solubility-Scaled DO): DO scaled proportionally by freshwater Henry's-law saturation ratio
        - uniform (solubility-scaled; preserves legacy key for compatibility)
        - epilimnion_amplified (solubility-scaled)
    """
    results = {}
    configs = [
        ("uniform_fixed_do", "uniform", False),
        ("epilimnion_amplified_fixed_do", "epilimnion_amplified", False),
        ("uniform", "uniform", True),
        ("epilimnion_amplified", "epilimnion_amplified", True),
    ]
    for scen_key, temp_mode, scale_do in configs:
        scen_rows = []
        base_regimes = {}
        for dT in [0.0, 1.0, 2.0, 3.0]:
            counts = {
                "Warm_No_Refuge": 0, "Already_Adequate": 0,
                "Regime_I_Mixable": 0, "Regime_II_Inaccessible_Reversal": 0,
                "Regime_III_Global_Deficit": 0,
            }
            m_o2_sum_kg = 0.0
            n_m_o2 = 0
            cur_regimes = {}

            for vk, (z, T, O) in grouped.items():
                z_max = float(z[-1])
                if temp_mode == "uniform":
                    dT_z = np.full_like(T, dT)
                else:
                    dT_z = dT * (1.0 - 0.7 * np.clip(z / max(z_max, 1e-6), 0.0, 1.0))

                T_w = T + dT_z
                if dT > 0 and scale_do:
                    O_w = O * (do_saturation_mgl(T_w) / do_saturation_mgl(T))
                else:
                    O_w = O

                built = feas.build_volume_layers(z, T_w, O_w, p=p, v_B=v_B)
                dv, Tb, Ob, V, m_idx = built
                T_B0 = float(np.sum(dv[:m_idx + 1] * Tb[:m_idx + 1]) / v_B)
                O_B0 = float(np.sum(dv[:m_idx + 1] * Ob[:m_idx + 1]) / v_B)

                if T_B0 > T_c + 1e-9:
                    reg = "Warm_No_Refuge"
                    o_loc = np.nan
                elif O_B0 >= O_c - 1e-9:
                    reg = "Already_Adequate"
                    o_loc = O_B0
                else:
                    o_loc = feas.solve_local_bound_hull(dv, Tb, Ob, V, m_idx, v_B, T_c)
                    if np.isfinite(o_loc) and o_loc >= O_c - 1e-9:
                        reg = "Regime_I_Mixable"
                    else:
                        o_glob = feas.solve_global_bound_lp(dv, Tb, Ob, v_B, T_c)
                        if np.isfinite(o_glob) and o_glob >= O_c - 1e-9:
                            reg = "Regime_II_Inaccessible_Reversal"
                        else:
                            reg = "Regime_III_Global_Deficit"
                        mrow = meta_idx.loc[vk]
                        if pd.notna(mrow["area_ha"]) and mrow["area_ha"] > 0:
                            z_m = float(mrow["max_depth_m"]) if pd.notna(mrow["max_depth_m"]) else z_max
                            v_B_m3 = v_B * (float(mrow["area_ha"]) * 1e4) * z_m / (p + 1.0)
                            def_o = max(0.0, O_c - (o_loc if np.isfinite(o_loc) else O_B0))
                            m_o2_sum_kg += 1e-3 * v_B_m3 * def_o
                            n_m_o2 += 1

                counts[reg] += 1
                cur_regimes[vk] = reg

            if dT == 0.0:
                base_regimes = cur_regimes

            n_hyp = counts["Regime_I_Mixable"] + counts["Regime_II_Inaccessible_Reversal"] + counts["Regime_III_Global_Deficit"]
            n_cold_all = n_hyp + counts["Already_Adequate"]
            n_glob = counts["Regime_I_Mixable"] + counts["Regime_II_Inaccessible_Reversal"]

            trans = {}
            if dT > 0:
                for vk, r0 in base_regimes.items():
                    r1 = cur_regimes[vk]
                    key = f"{r0} -> {r1}"
                    trans[key] = trans.get(key, 0) + 1

            scen_rows.append({
                "scenario": scen_key,
                "temp_mode": temp_mode,
                "do_rule": "solubility_scaled" if scale_do else "fixed_do",
                "delta_T_C": dT,
                **counts,
                "n_cold_refuge_total": n_cold_all,
                "n_hypoxic_cold": n_hyp,
                "pct_R1_of_hyp": float(100.0 * counts["Regime_I_Mixable"] / max(n_hyp, 1)),
                "pct_R2_of_hyp": float(100.0 * counts["Regime_II_Inaccessible_Reversal"] / max(n_hyp, 1)),
                "pct_R3_of_hyp": float(100.0 * counts["Regime_III_Global_Deficit"] / max(n_hyp, 1)),
                "pct_impossible_of_hyp": float(100.0 * (counts["Regime_II_Inaccessible_Reversal"] + counts["Regime_III_Global_Deficit"]) / max(n_hyp, 1)),
                "pct_rev_of_glob": float(100.0 * counts["Regime_II_Inaccessible_Reversal"] / max(n_glob, 1)),
                "total_M_O2_min_tonnes_all_visits": float(m_o2_sum_kg / 1000.0),
                "transitions_from_baseline": trans,
            })
        results[scen_key] = scen_rows
    return results


# ==============================================================================
# 4. 1,000-RESAMPLE UNIQUE-LAKE CLUSTER BOOTSTRAP CONFIDENCE INTERVALS
# ==============================================================================

def compute_cluster_bootstraps(df_p1, df_p0, B=1000, seed=2026):
    rng = np.random.default_rng(seed)
    hyp_states = {"Regime_I_Mixable", "Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"}

    def boot_df(df):
        hyp = df[df["regime"].isin(hyp_states)].copy()
        uids = hyp["unique_id"].unique()
        n_u = len(uids)
        # Pre-index rows by unique_id for blazing fast resampling
        uid_groups = [grp[["regime", "ag_eco9", "cycle"]].values for _, grp in hyp.groupby("unique_id", sort=False)]
        # Map each unique_id to integer arrays
        reg_map = {"Regime_I_Mixable": 0, "Regime_II_Inaccessible_Reversal": 1, "Regime_III_Global_Deficit": 2}
        eco_list = sorted(hyp["ag_eco9"].dropna().unique())
        eco_to_i = {e: i for i, e in enumerate(eco_list)}
        cyc_list = [2007, 2012, 2017, 2022]
        cyc_to_i = {c: i for i, c in enumerate(cyc_list)}

        # Build compact per-unique-lake count matrices:
        # nat_counts[u, 3], eco_counts[u, n_eco, 3], cyc_counts[u, 4, 3]
        nat_c = np.zeros((n_u, 3), dtype=float)
        eco_c = np.zeros((n_u, len(eco_list), 3), dtype=float)
        cyc_c = np.zeros((n_u, 4, 3), dtype=float)
        for u_i, arr in enumerate(uid_groups):
            for r_s, e_s, c_v in arr:
                ri = reg_map[r_s]
                nat_c[u_i, ri] += 1.0
                if pd.notna(e_s) and e_s in eco_to_i:
                    eco_c[u_i, eco_to_i[e_s], ri] += 1.0
                if int(c_v) in cyc_to_i:
                    cyc_c[u_i, cyc_to_i[int(c_v)], ri] += 1.0

        draws = rng.integers(0, n_u, size=(B, n_u))
        # Vectorized summation across B draws
        nat_b = np.einsum("bu,ur->br", np.eye(n_u)[draws].sum(axis=1), nat_c) if n_u <= 1200 else np.array([nat_c[d].sum(axis=0) for d in draws])
        eco_b = np.array([eco_c[d].sum(axis=0) for d in draws])  # (B, n_eco, 3)
        cyc_b = np.array([cyc_c[d].sum(axis=0) for d in draws])  # (B, 4, 3)

        def ci_dict(counts_b):
            tot = np.maximum(counts_b.sum(axis=-1), 1.0)
            p1 = 100.0 * counts_b[..., 0] / tot
            p2 = 100.0 * counts_b[..., 1] / tot
            p3 = 100.0 * counts_b[..., 2] / tot
            p_imp = 100.0 * (counts_b[..., 1] + counts_b[..., 2]) / tot
            p_rev = 100.0 * counts_b[..., 1] / np.maximum(counts_b[..., 0] + counts_b[..., 1], 1.0)
            return {
                "pct_R1_ci95": [float(np.percentile(p1, 2.5)), float(np.percentile(p1, 97.5))],
                "pct_R2_ci95": [float(np.percentile(p2, 2.5)), float(np.percentile(p2, 97.5))],
                "pct_R3_ci95": [float(np.percentile(p3, 2.5)), float(np.percentile(p3, 97.5))],
                "pct_impossible_ci95": [float(np.percentile(p_imp, 2.5)), float(np.percentile(p_imp, 97.5))],
                "pct_rev_of_glob_ci95": [float(np.percentile(p_rev, 2.5)), float(np.percentile(p_rev, 97.5))],
            }

        return {
            "B": B,
            "n_unique_hypoxic_lakes": int(n_u),
            "national": ci_dict(nat_b),
            "by_ecoregion": {eco_list[i]: ci_dict(eco_b[:, i, :]) for i in range(len(eco_list))},
            "by_cycle": {str(cyc_list[i]): ci_dict(cyc_b[:, i, :]) for i in range(4)},
        }

    return {
        "paraboloid_p1.0": boot_df(df_p1),
        "cylindrical_p0.0": boot_df(df_p0),
    }


# ==============================================================================
# 5. MAIN EXECUTION & MASTER SUMMARY EXPORT
# ==============================================================================

def main():
    t0 = time.time()
    prof = pd.read_csv(os.path.join(PROC_DIR, "nla_profiles_clean.csv"))
    meta = pd.read_csv(os.path.join(PROC_DIR, "nla_visits_metadata.csv"))
    df_p1 = pd.read_csv(os.path.join(RESULTS_DIR, "nla_feasibility_paraboloid_p1.0.csv"))
    df_p0 = pd.read_csv(os.path.join(RESULTS_DIR, "nla_feasibility_cylindrical_p0.0.csv"))
    with open(os.path.join(RESULTS_DIR, "feasibility_analysis_results.json")) as f:
        feas_res = json.load(f)
    with open(BASE_DIR / "data" / "nla_qc_summary.json") as f:
        qc_res = json.load(f)

    meta_idx = meta.set_index("visit_key")
    grouped = {vk: (g["depth_m"].values, g["temp_c"].values, g["do_mgl"].values)
               for vk, g in prof.groupby("visit_key", sort=False)}

    # --- EXPERIMENT 1: 1D FINITE-VOLUME PDE ZERO-VIOLATION & TIGHTNESS VERIFICATION ---
    print("=== EXPERIMENT 1: 1D FINITE-VOLUME PDE VERIFICATION (2,400 CONSERVATIVE RUNS) ===")
    rng = np.random.default_rng(42)
    hyp_p1 = df_p1[df_p1["regime"].isin([
        "Regime_I_Mixable", "Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"
    ])].copy()
    emblematic = feas_res["emblematic_lakes"]
    emb_keys = [emblematic[k]["visit_key"] for k in ["Regime_I", "Regime_II", "Regime_III"]]

    sample_keys = list(emb_keys)
    for reg in ["Regime_I_Mixable", "Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"]:
        pool = hyp_p1[(hyp_p1["regime"] == reg) & (~hyp_p1["visit_key"].isin(sample_keys)) & (hyp_p1["n_depths"] >= 8)]
        pick = pool.sample(n=min(19, len(pool)), random_state=42)["visit_key"].tolist()
        sample_keys.extend(pick)

    protocols = ["uniform"] * 10 + ["localized_plume"] * 10 + ["two_cutoff_slab"] * 10 + ["pulsed"] * 10
    p_val, v_B, T_c, O_c = 1.0, 0.20, 18.0, 5.0

    pde_rows = []
    max_exceedance = -np.inf
    max_mass_err = 0.0
    n_violations = 0
    emb_trajectories = {}

    df_p1_idx = df_p1.set_index("visit_key")
    for vk in sample_keys:
        z, T, O = grouped[vk]
        built = feas.build_volume_layers(z, T, O, p=p_val, v_B=v_B)
        dv, Tb, Ob, V, m_idx = built
        O_loc = float(df_p1_idx.loc[vk, "O_loc"])
        O_glob = float(df_p1_idx.loc[vk, "O_glob"])
        O_B0 = float(df_p1_idx.loc[vk, "O_B0"])
        reg = str(df_p1_idx.loc[vk, "regime"])

        best_unif = -np.inf
        best_any = -np.inf
        best_any_protocol = None
        best_any_peak_T = np.nan
        best_any_peak_O = np.nan
        unif_peak_T = np.nan
        unif_peak_O = np.nan
        best_emb_traj = None
        unif_emb_traj = None

        for idx_p, ptype in enumerate(protocols):
            best_O, tr_T, tr_O, merr = run_conservative_pde_protocol(dv, Tb, Ob, m_idx, v_B, T_c, ptype, rng, n_steps=60)
            if merr > max_mass_err:
                max_mass_err = merr
            if np.isfinite(best_O):
                exc = best_O - O_loc
                if exc > max_exceedance:
                    max_exceedance = exc
                if exc > 1e-8:
                    n_violations += 1
                feas_mask = tr_T <= T_c + 1e-12
                pk_idx = int(np.argmax(np.where(feas_mask, tr_O, -np.inf)))
                if ptype == "uniform" and best_O > best_unif:
                    best_unif = best_O
                    unif_peak_T = float(tr_T[pk_idx])
                    unif_peak_O = float(tr_O[pk_idx])
                    if vk in emb_keys:
                        unif_emb_traj = (tr_T.tolist(), tr_O.tolist())
                if best_O > best_any:
                    best_any = best_O
                    best_any_protocol = ptype
                    best_any_peak_T = float(tr_T[pk_idx])
                    best_any_peak_O = float(tr_O[pk_idx])
                    if vk in emb_keys:
                        best_emb_traj = (tr_T.tolist(), tr_O.tolist())
                pde_rows.append({
                    "visit_key": vk, "regime": reg, "protocol": ptype,
                    "O_B0": O_B0, "O_loc": O_loc, "O_glob": O_glob,
                    "O_pde_max": best_O, "exceedance": exc,
                    "tightness_ratio": (best_O - O_B0) / max(O_loc - O_B0, 1e-6) if (O_loc - O_B0) > 0.1 else np.nan,
                })

        if vk in emb_keys:
            emb_trajectories[vk] = {
                "regime": reg, "O_B0": O_B0, "O_loc": O_loc, "O_glob": O_glob,
                "best_protocol": best_any_protocol,
                "best_peak_T": best_any_peak_T,
                "best_peak_O": best_any_peak_O,
                "uniform_peak_T": unif_peak_T,
                "uniform_peak_O": unif_peak_O,
                "best_localized_T": best_emb_traj[0] if best_emb_traj else [],
                "best_localized_O": best_emb_traj[1] if best_emb_traj else [],
                "best_uniform_T": unif_emb_traj[0] if unif_emb_traj else [],
                "best_uniform_O": unif_emb_traj[1] if unif_emb_traj else [],
            }

    pde_df = pd.DataFrame(pde_rows)
    pde_df.to_csv(os.path.join(RESULTS_DIR, "pde_verification_runs.csv"), index=False)
    assert n_violations == 0, f"PDE violated O_loc* {n_violations} times! max_exc={max_exceedance}"
    assert max_mass_err < 1e-7, f"Mass conservation error too large: {max_mass_err}"

    # Per-protocol-class tightness breakdown (explicit separation of all 4 protocol families)
    lake_tight = pde_df.groupby(["visit_key", "regime"]).agg(
        O_B0=("O_B0", "first"),
        O_loc=("O_loc", "first"),
        O_best_all=("O_pde_max", "max"),
    ).reset_index()
    valid_t = (lake_tight["O_loc"] - lake_tight["O_B0"]) > 0.25
    lake_tight["tight_best_all"] = np.where(
        valid_t, (lake_tight["O_best_all"] - lake_tight["O_B0"]) / (lake_tight["O_loc"] - lake_tight["O_B0"]), np.nan
    )

    proto_tight_stats = {}
    for ptype in ["uniform", "localized_plume", "two_cutoff_slab", "pulsed"]:
        s_max = pde_df[pde_df["protocol"] == ptype].groupby("visit_key")["O_pde_max"].max()
        vals = lake_tight["visit_key"].map(s_max)
        t_arr = np.where(valid_t, (vals - lake_tight["O_B0"]) / (lake_tight["O_loc"] - lake_tight["O_B0"]), np.nan)
        t_clean = t_arr[np.isfinite(t_arr)]
        proto_tight_stats[ptype] = {
            "n_lakes": int(len(t_clean)),
            "median_pct": float(np.median(t_clean) * 100.0),
            "iqr_pct": [float(np.percentile(t_clean, 25) * 100.0), float(np.percentile(t_clean, 75) * 100.0)],
        }
        lake_tight[f"tight_{ptype}"] = t_arr

    # Also compute best across non-uniform protocols only (30 runs/lake)
    s_nonu = pde_df[pde_df["protocol"] != "uniform"].groupby("visit_key")["O_pde_max"].max()
    t_nonu = np.where(valid_t, (lake_tight["visit_key"].map(s_nonu) - lake_tight["O_B0"]) / (lake_tight["O_loc"] - lake_tight["O_B0"]), np.nan)
    t_nonu_c = t_nonu[np.isfinite(t_nonu)]
    proto_tight_stats["best_non_uniform_30runs"] = {
        "n_lakes": int(len(t_nonu_c)),
        "median_pct": float(np.median(t_nonu_c) * 100.0),
        "iqr_pct": [float(np.percentile(t_nonu_c, 25) * 100.0), float(np.percentile(t_nonu_c, 75) * 100.0)],
    }
    t_all_c = lake_tight["tight_best_all"].dropna().values
    proto_tight_stats["best_sampled_protocol_max_40runs"] = {
        "n_lakes": int(len(t_all_c)),
        "median_pct": float(np.median(t_all_c) * 100.0),
        "iqr_pct": [float(np.percentile(t_all_c, 25) * 100.0), float(np.percentile(t_all_c, 75) * 100.0)],
    }
    lake_tight.to_csv(os.path.join(RESULTS_DIR, "pde_lake_tightness_by_protocol.csv"), index=False)

    print(f"  [PDE PASS] {len(pde_df):,} conservative PDE runs across {len(sample_keys)} real NLA lakes:")
    print(f"    Violations of O_loc*         : {n_violations} (max O_pde - O_loc* = {max_exceedance:+.2e} mg/L)")
    print(f"    Max mass-conservation error  : {max_mass_err:.2e}")
    for k_p, v_p in proto_tight_stats.items():
        print(f"    Tightness [{k_p:32s}]: median={v_p['median_pct']:5.1f}% (IQR {v_p['iqr_pct'][0]:.1f}%-{v_p['iqr_pct'][1]:.1f}%)")

    # --- EXPERIMENT 2: BIOGEOCHEMICAL SOD + REAERATION + WARMING STRESS-TEST & EXACT OPEN BOUND ---
    print("\n=== EXPERIMENT 2: BIOGEOCHEMICAL SOD STRESS-TEST & EXACT OPEN-BOUND CHECK (60 REAL LAKES) ===")
    sod_summary = []
    sod_detail_rows = []
    open_bound_total_checks = 0
    open_bound_thm3_violations = 0
    open_bound_refuge_violations = 0
    open_bound_max_exc_thm3 = -np.inf
    open_bound_max_exc_refuge = -np.inf

    for days in [7, 30]:
        for sod in [0.0, 0.5, 1.0, 2.0]:
            for rea, sh, label in [
                (0.0, 0.0, "Closed_SOD_Only"),
                (0.5, 0.05, "Open_Reaeration_Plus_Heating"),
            ]:
                if days == 7 and label == "Open_Reaeration_Plus_Heating" and sod not in [0.5, 1.0]:
                    continue
                o_vals, drops_vs_loc, infeas_exceed_Oc = [], [], 0
                n_infeas_tested = 0
                scen_max_exc_thm3 = -np.inf
                scen_thm3_viol = 0
                scen_med_surf_flux = []
                for vk in sample_keys:
                    z, T, O = grouped[vk]
                    o_loc = float(df_p1_idx.loc[vk, "O_loc"])
                    reg = str(df_p1_idx.loc[vk, "regime"])
                    o_max, _, ob_info = run_biogeochemical_sod_stress(
                        z, T, O, p=1.0, v_B=0.20, T_c=18.0, sod_gm2d=sod, days=days,
                        reaeration_md=rea, surf_heat_cd=sh
                    )
                    if np.isfinite(o_max):
                        o_vals.append(o_max)
                        drops_vs_loc.append(o_max - o_loc)
                        scen_med_surf_flux.append(ob_info["cum_dO_surf_tot_at_peak_mgl"])
                        if np.isfinite(ob_info["max_exc_open_thm3_mgl"]):
                            open_bound_total_checks += 1
                            if ob_info["max_exc_open_thm3_mgl"] > scen_max_exc_thm3:
                                scen_max_exc_thm3 = ob_info["max_exc_open_thm3_mgl"]
                            if ob_info["max_exc_open_thm3_mgl"] > open_bound_max_exc_thm3:
                                open_bound_max_exc_thm3 = ob_info["max_exc_open_thm3_mgl"]
                            if ob_info["max_exc_open_thm3_mgl"] > 1e-6:
                                scen_thm3_viol += 1
                                open_bound_thm3_violations += 1
                        if np.isfinite(ob_info["max_exc_open_refuge_mgl"]):
                            if ob_info["max_exc_open_refuge_mgl"] > open_bound_max_exc_refuge:
                                open_bound_max_exc_refuge = ob_info["max_exc_open_refuge_mgl"]
                            if ob_info["max_exc_open_refuge_mgl"] > 1e-6:
                                open_bound_refuge_violations += 1

                        if reg in ("Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"):
                            n_infeas_tested += 1
                            if o_max >= O_c:
                                infeas_exceed_Oc += 1
                        sod_detail_rows.append({
                            "visit_key": vk, "regime": reg, "days": days, "sod": sod,
                            "mode": label, "O_loc": o_loc, "O_max_sod": o_max, "diff_vs_loc": o_max - o_loc,
                            "cum_dO_surf_tot_mgl": ob_info["cum_dO_surf_tot_at_peak_mgl"],
                            "max_exc_open_thm3_mgl": ob_info["max_exc_open_thm3_mgl"],
                        })
                sod_summary.append({
                    "days": days, "sod_gm2d": sod, "mode": label,
                    "n_lakes": len(o_vals),
                    "median_O_max_mgl": float(np.median(o_vals)),
                    "median_shift_vs_O_loc_mgl": float(np.median(drops_vs_loc)),
                    "median_cum_dO_surf_tot_mgl": float(np.median(scen_med_surf_flux)),
                    "n_infeas_tested": n_infeas_tested,
                    "n_infeas_exceeding_Oc": infeas_exceed_Oc,
                    "scenario_pct_infeas_still_below_Oc": float(100.0 * (1.0 - infeas_exceed_Oc / max(n_infeas_tested, 1))),
                    "open_bound_thm3_violations": int(scen_thm3_viol),
                    "open_bound_thm3_max_exc_mgl": float(scen_max_exc_thm3) if np.isfinite(scen_max_exc_thm3) else np.nan,
                })
    sod_df = pd.DataFrame(sod_summary)
    pd.DataFrame(sod_detail_rows).to_csv(os.path.join(RESULTS_DIR, "sod_stress_details.csv"), index=False)
    print(f"  [OPEN BOUND CHECK] Across {open_bound_total_checks} lake-scenario runs (x 18 protocols = {open_bound_total_checks*18:,} runs):")
    print(f"    Theorem 3 exact open bound (O_loc* + dO_surf_tot) violations: {open_bound_thm3_violations} (max exc = {open_bound_max_exc_thm3:+.2e} mg/L)")
    print(f"    Whole-mass refuge bound (O_loc* + dO_surf_tot/v_B) violations: {open_bound_refuge_violations} (max exc = {open_bound_max_exc_refuge:+.2e} mg/L)")
    print(sod_df[["days", "sod_gm2d", "mode", "median_shift_vs_O_loc_mgl", "scenario_pct_infeas_still_below_Oc", "open_bound_thm3_violations"]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    # --- EXPERIMENT 3: CLIMATE-WARMING COUNTERFACTUALS (+1, +2, +3 C) ---
    print("\n=== EXPERIMENT 3: CLIMATE-WARMING COUNTERFACTUALS (+0 to +3 C, N=3,385 VISITS) ===")
    warming_res = run_warming_counterfactuals(grouped, meta_idx, p=1.0, v_B=0.20, T_c=18.0, O_c=5.0)
    for scen, rows in warming_res.items():
        print(f"  Scenario: {scen}")
        for r in rows:
            print(f"    +{r['delta_T_C']:.0f}C: ColdTotal={r['n_cold_refuge_total']:4d} (Adeq={r['Already_Adequate']:3d}, Hyp={r['n_hypoxic_cold']:3d}) | "
                  f"R1={r['Regime_I_Mixable']:3d} ({r['pct_R1_of_hyp']:4.1f}%), "
                  f"R2={r['Regime_II_Inaccessible_Reversal']:3d} ({r['pct_R2_of_hyp']:4.1f}%), "
                  f"R3={r['Regime_III_Global_Deficit']:3d} ({r['pct_R3_of_hyp']:4.1f}%) | "
                  f"Impossible={r['pct_impossible_of_hyp']:4.1f}% | Rev/Glob={r['pct_rev_of_glob']:4.1f}%")

    # --- EXPERIMENT 4: 1,000-RESAMPLE UNIQUE-LAKE CLUSTER BOOTSTRAP CIs ---
    print("\n=== EXPERIMENT 4: 1,000-RESAMPLE UNIQUE-LAKE CLUSTER BOOTSTRAP 95% CIs ===")
    boot_res = compute_cluster_bootstraps(df_p1, df_p0, B=1000, seed=2026)
    for pname in ["paraboloid_p1.0", "cylindrical_p0.0"]:
        nb = boot_res[pname]["national"]
        print(f"  {pname} (n_unique_hyp={boot_res[pname]['n_unique_hypoxic_lakes']}):")
        print(f"    R1 CI95: {nb['pct_R1_ci95']} | R2 CI95: {nb['pct_R2_ci95']} | R3 CI95: {nb['pct_R3_ci95']}")
        print(f"    Impossible CI95: {nb['pct_impossible_ci95']} | Reversal/Glob CI95: {nb['pct_rev_of_glob_ci95']}")

    # --- SAVE MASTER VERIFIED METRICS & SUMMARY TABLES ---
    master = {
        "data_qc_summary": qc_res["qc_funnel"],
        "per_cycle_valid": qc_res["per_cycle_valid"],
        "feasibility_co_headline": feas_res["co_headline"],
        "vertical_interpolation_sensitivity": feas_res["vertical_interpolation_sensitivity"],
        "breakdowns_paraboloid_p1": feas_res["breakdowns_paraboloid_p1"],
        "statistical_tests_p1": feas_res["statistical_tests_p1"],
        "emblematic_lakes": feas_res["emblematic_lakes"],
        "sensitivity_grid_summary": feas_res["sensitivity_grid_summary"],
        "regime_II_mechanism_decomposition": feas_res.get("regime_II_mechanism_decomposition"),
        "decision_gray_zone_summary": feas_res.get("decision_gray_zone_summary"),
        "contiguous_oxythermal_habitat_check": feas_res.get("contiguous_oxythermal_habitat_check"),
        "pde_verification": {
            "n_lakes_simulated": len(sample_keys),
            "n_total_conservative_runs": int(len(pde_df)),
            "n_violations_of_O_loc": int(n_violations),
            "max_exceedance_mgl": float(max_exceedance),
            "max_mass_conservation_error": float(max_mass_err),
            "tightness_by_protocol": proto_tight_stats,
            "best_sampled_protocol_max_pct": proto_tight_stats["best_sampled_protocol_max_40runs"]["median_pct"],
            "best_sampled_protocol_iqr_pct": proto_tight_stats["best_sampled_protocol_max_40runs"]["iqr_pct"],
            "median_tightness_uniform_pct": proto_tight_stats["uniform"]["median_pct"],
            "emblematic_trajectories": emb_trajectories,
        },
        "sod_stress_test": sod_summary,
        "open_reaeration_bound_verification": {
            "total_lake_scenario_checks": int(open_bound_total_checks),
            "total_protocol_simulations_checked": int(open_bound_total_checks * 18),
            "thm3_open_bound_violations": int(open_bound_thm3_violations),
            "thm3_open_bound_max_exceedance_mgl": float(open_bound_max_exc_thm3),
            "refuge_mass_bound_violations": int(open_bound_refuge_violations),
            "refuge_mass_bound_max_exceedance_mgl": float(open_bound_max_exc_refuge),
        },
        "climate_warming_counterfactuals": warming_res,
        "bootstrap_ci95_B1000": boot_res,
        "runtime_sec": round(time.time() - t0, 2),
    }

    master_path = os.path.join(RESULTS_DIR, "verified_metrics.json")
    with open(master_path, "w") as f:
        json.dump(_sanitize_json(master), f, indent=2, allow_nan=False)

    # Write human-readable publication summary tables -> results/summary_tables.md
    write_summary_tables_md(master)
    print(f"\nALL PDE, SOD, WARMING & BOOTSTRAP VERIFICATIONS COMPLETE ({time.time()-t0:.1f}s)!")
    print(f"Master metrics -> {master_path}")


def write_summary_tables_md(m):
    p1 = m["feasibility_co_headline"]["paraboloid_p1.0"]
    p0 = m["feasibility_co_headline"]["cylindrical_p0.0"]
    p05 = m["feasibility_co_headline"]["ellipsoid_p0.5"]
    p2 = m["feasibility_co_headline"]["conical_p2.0"]
    b1 = m["bootstrap_ci95_B1000"]["paraboloid_p1.0"]["national"]
    b0 = m["bootstrap_ci95_B1000"]["cylindrical_p0.0"]["national"]

    lines = [
        "# Verified Quantitative Summary Tables — US EPA NLA 2007–2022 Continental Feasibility Analysis",
        "",
        "## Table 1. Co-Headline Continental Regime Breakdown Across 4 Hypsographic Bathymetry Models",
        "*Baseline cold-water salmonid refuge standard: $T_c = 18^\\circ\\text{C}$, $O_c = 5.0\\text{ mg L}^{-1}$, bottom refuge volume $v_B = 20\\%$.*",
        "",
        "| Hypsographic Shape ($A(z) \\propto (1 - z/z_{\\max})^p$) | Hypoxic Cold Candidates ($N$) | Regime I: Locally Mixable (%) | Regime II: Inaccessible Reversal (%) | Regime III: Global Deficit (%) | Reversal Rate among Globally Feasible $R_2/(R_1+R_2)$ (%) | Total Locally Impossible (%) | EPA-Weighted Impossible (%) | Median $M_{\\mathrm{O_2,min}}$ (kg; kg/ha) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, d in [
        ("**Paraboloid ($p=1.0$, Co-Headline Primary)**", p1),
        ("**Cylindrical ($p=0.0$, Co-Headline)**", p0),
        ("Ellipsoid ($p=0.5$)", p05),
        ("Conical ($p=2.0$)", p2),
    ]:
        s = d["summary"]
        o = d["oxygen_budget"]
        lines.append(
            f"| {label} | {s['n_hypoxic_cold_candidates']:,} | "
            f"{s['n_regime_I']} ({s['pct_regime_I_of_hyp']:.1f}%) | "
            f"{s['n_regime_II']} ({s['pct_regime_II_of_hyp']:.1f}%) | "
            f"{s['n_regime_III']} ({s['pct_regime_III_of_hyp']:.1f}%) | "
            f"{s['pct_reversal_among_globally_feasible']:.1f}% (wgt {s['weighted_pct_reversal_among_glob']:.1f}%) | "
            f"{s['pct_impossible_of_hyp']:.1f}% | "
            f"{s['weighted_pct_regime_II']+s['weighted_pct_regime_III']:.1f}% | "
            f"{o['median_M_O2_min_kg_all_infeas']:,.0f} kg ({o['median_M_O2_kgha_all_infeas']:.1f}) |"
        )

    lines += [
        "",
        f"**1,000-Resample Unique-Lake Bootstrap 95% CIs (Paraboloid $p=1.0$, $n={m['bootstrap_ci95_B1000']['paraboloid_p1.0']['n_unique_hypoxic_lakes']}$ unique hypoxic lakes)**:",
        f"- Regime I: {p1['summary']['pct_regime_I_of_hyp']:.1f}% [{b1['pct_R1_ci95'][0]:.1f}%, {b1['pct_R1_ci95'][1]:.1f}%]",
        f"- Regime II (Inaccessible Reversal): {p1['summary']['pct_regime_II_of_hyp']:.1f}% [{b1['pct_R2_ci95'][0]:.1f}%, {b1['pct_R2_ci95'][1]:.1f}%]",
        f"- Regime III (Global Deficit): {p1['summary']['pct_regime_III_of_hyp']:.1f}% [{b1['pct_R3_ci95'][0]:.1f}%, {b1['pct_R3_ci95'][1]:.1f}%]",
        f"- Reversal Rate among Globally Feasible: {p1['summary']['pct_reversal_among_globally_feasible']:.1f}% [{b1['pct_rev_of_glob_ci95'][0]:.1f}%, {b1['pct_rev_of_glob_ci95'][1]:.1f}%]",
        f"- Total Locally Impossible: {p1['summary']['pct_impossible_of_hyp']:.1f}% [{b1['pct_impossible_ci95'][0]:.1f}%, {b1['pct_impossible_ci95'][1]:.1f}%]",
        "",
        f"**Cylindrical $p=0.0$ Bootstrap 95% CIs**: Reversal/Globally Feasible = {p0['summary']['pct_reversal_among_globally_feasible']:.1f}% [{b0['pct_rev_of_glob_ci95'][0]:.1f}%, {b0['pct_rev_of_glob_ci95'][1]:.1f}%]; Total Impossible = {p0['summary']['pct_impossible_of_hyp']:.1f}% [{b0['pct_impossible_ci95'][0]:.1f}%, {b0['pct_impossible_ci95'][1]:.1f}%].",
        "",
        f"**Harmonized Unique-Lake Latest-Visit Ideal Net DO Inventory Sum** (latest visit per unique lake selected first by `(cycle, visit_no)` matching Table 1, then summed across excluded latest visits with area):",
        f"- Paraboloid ($p=1.0$): **{p1['oxygen_budget']['sum_M_O2_min_tonnes_unique_infeas_lakes']:,.1f} tonnes O$_2$** across **{p1['oxygen_budget']['n_unique_infeas_lakes_with_area']}** unique excluded latest-visit lakes (visit-level median across {p1['oxygen_budget']['n_infeasible_visits_with_area']} excluded visits = {p1['oxygen_budget']['median_M_O2_min_kg_all_infeas']:,.0f} kg O$_2$, {p1['oxygen_budget']['median_M_O2_kgha_all_infeas']:.1f} kg ha$^{{-1}}$).",
        f"- Cylindrical ($p=0.0$): **{p0['oxygen_budget']['sum_M_O2_min_tonnes_unique_infeas_lakes']:,.1f} tonnes O$_2$** across **{p0['oxygen_budget']['n_unique_infeas_lakes_with_area']}** unique excluded latest-visit lakes.",
        "",
        f"**Repeat-Lake Next-Observed-Cycle Exclusion Persistence (1,000-Resample Lake-Cluster Bootstrap 95% CIs)**:",
        f"- Paraboloid ($p=1.0$): **{p1['repeat_lakes']['persistence_infeasible_to_infeasible_pct']:.1f}%** ({p1['repeat_lakes']['k_infeasible_to_infeasible']}/{p1['repeat_lakes']['n_transitions_from_infeasible']} pairs across {p1['repeat_lakes']['n_unique_lakes_from_infeasible']} unique lakes), lake-cluster bootstrap 95% CI **[{p1['repeat_lakes']['persistence_infeasible_cluster_boot_ci95'][0]:.1f}%, {p1['repeat_lakes']['persistence_infeasible_cluster_boot_ci95'][1]:.1f}%]** (Wilson CI [{p1['repeat_lakes']['persistence_infeasible_wilson_ci95'][0]:.1f}%, {p1['repeat_lakes']['persistence_infeasible_wilson_ci95'][1]:.1f}%]).",
        f"- Cylindrical ($p=0.0$): **{p0['repeat_lakes']['persistence_infeasible_to_infeasible_pct']:.1f}%** ({p0['repeat_lakes']['k_infeasible_to_infeasible']}/{p0['repeat_lakes']['n_transitions_from_infeasible']} pairs across {p0['repeat_lakes']['n_unique_lakes_from_infeasible']} unique lakes), lake-cluster bootstrap 95% CI **[{p0['repeat_lakes']['persistence_infeasible_cluster_boot_ci95'][0]:.1f}%, {p0['repeat_lakes']['persistence_infeasible_cluster_boot_ci95'][1]:.1f}%]**.",
        "",
        "## Table 2. Null-Model Screening Error Benchmark (Paraboloid $p=1.0$, $N=811$ Hypoxic Cold-Water Lakes)",
        "",
        "| Conventional Screening Method | TP | FP (Falsely Approved Impossible Lakes!) | FN (Missed Mixable Lakes) | TN | False Positive Rate (% of Impossible) | False Discovery Rate (% of Approved Failing!) | False Negative Rate (% of Mixable Missed) | Overall Accuracy (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in p1["null_benchmarks"].items():
        lines.append(
            f"| {k} | {v['TP']} | {v['FP']} | {v['FN']} | {v['TN']} | "
            f"{v['FPR_pct_of_impossible']:.1f}% | {v['FDR_pct_of_approved_that_fail']:.1f}% | "
            f"{v['FNR_pct_of_mixable_missed']:.1f}% | {v['accuracy_pct']:.1f}% |"
        )

    lines += [
        "",
        "## Table 3. EPA Ecoregional Breakdown (Paraboloid $p=1.0$)",
        "",
        "| EPA Ecoregion | Hypoxic Cold ($N$) | Regime I (%) | Regime II Reversal (%) | Regime III Deficit (%) | Total Impossible (%) | Reversal / Globally Feasible (%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for eco, v in sorted(m["breakdowns_paraboloid_p1"]["by_ecoregion"].items(), key=lambda kv: -kv[1]["n_hyp"]):
        lines.append(
            f"| {eco} | {v['n_hyp']} | {v['pct_R1']:.1f}% | {v['pct_R2']:.1f}% | "
            f"{v['pct_R3']:.1f}% | {v['pct_impossible']:.1f}% | {v['pct_rev_of_glob']:.1f}% |"
        )

    lines += [
        "",
        "## Table 4. Climate-Warming Counterfactuals (+0 to +3 C, Paraboloid $p=1.0$, $N=3,385$ Visits)",
        "",
        "| Warming Scenario | $\\Delta T$ | Total Cold Refuges ($T_{B,0} \\le 18^\\circ$C) | Already Adequate | Hypoxic Cold Candidates | Regime I (%) | Regime II Reversal (%) | Regime III Deficit (%) | Total Excluded (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scen, rows in m["climate_warming_counterfactuals"].items():
        for r in rows:
            lines.append(
                f"| {scen} | +{r['delta_T_C']:.0f} C | {r['n_cold_refuge_total']:,} | {r['Already_Adequate']:,} | "
                f"{r['n_hypoxic_cold']:,} | {r['pct_R1_of_hyp']:.1f}% | {r['pct_R2_of_hyp']:.1f}% | "
                f"{r['pct_R3_of_hyp']:.1f}% | {r['pct_impossible_of_hyp']:.1f}% |"
            )

    lines += [
        "",
        "## Table 5. 1D Finite-Volume PDE Verification & Biogeochemical SOD Stress-Test",
        f"- **Conservative PDE Verification**: {m['pde_verification']['n_total_conservative_runs']:,} randomized mixing protocols across {m['pde_verification']['n_lakes_simulated']} real NLA lakes.",
        f"- **Zero Violations**: {m['pde_verification']['n_violations_of_O_loc']} violations of $O_{{\\mathrm{{loc}}}}^*$ (max $O_{{\\mathrm{{PDE}}}} - O_{{\\mathrm{{loc}}}}^* = {m['pde_verification']['max_exceedance_mgl']:+.2e}\\text{{ mg/L}}$; max mass-conservation error $= {m['pde_verification']['max_mass_conservation_error']:.2e}$).",
        f"- **Tightness Ratio by Protocol Class**: Best sampled protocol (max over all 40 runs) = **{m['pde_verification']['best_sampled_protocol_max_pct']:.1f}%** (IQR {m['pde_verification']['best_sampled_protocol_iqr_pct'][0]:.1f}%–{m['pde_verification']['best_sampled_protocol_iqr_pct'][1]:.1f}%); Uniform = **{m['pde_verification']['tightness_by_protocol']['uniform']['median_pct']:.1f}%**; Localized Plume = **{m['pde_verification']['tightness_by_protocol']['localized_plume']['median_pct']:.1f}%**; Two-Cutoff Slab = **{m['pde_verification']['tightness_by_protocol']['two_cutoff_slab']['median_pct']:.1f}%**; Pulsed = **{m['pde_verification']['tightness_by_protocol']['pulsed']['median_pct']:.1f}%**.",
        f"- **Open-Column Reaeration Bound Verification**: {m['open_reaeration_bound_verification']['thm3_open_bound_violations']} violations exceeding $10^{{-6}}\\text{{ mg/L}}$ of $O_{{\\mathrm{{loc}}}}^* + \\Delta O_{{\\mathrm{{surf,tot}}}}$ across {m['open_reaeration_bound_verification']['total_protocol_simulations_checked']:,} forced simulations (max numerical residual $= {m['open_reaeration_bound_verification']['thm3_open_bound_max_exceedance_mgl']:+.2e}\\text{{ mg/L}}$).",
        "",
        "| Duration (d) | SOD ($\\text{g O}_2\\text{ m}^{-2}\\text{ d}^{-1}$) | Boundary Mode | Median Shift vs $O_{\\mathrm{loc}}^*$ (mg/L) | Scenario Share Still $< O_c$ (%) | Open Bound Violations |",
        "|---:|---:|---|---:|---:|---:|",
    ]
    for s in m["sod_stress_test"]:
        lines.append(
            f"| {s['days']} | {s['sod_gm2d']:.1f} | {s['mode']} | {s['median_shift_vs_O_loc_mgl']:+.2f} | {s['scenario_pct_infeas_still_below_Oc']:.1f}% | {s['open_bound_thm3_violations']} |"
        )

    with open(os.path.join(RESULTS_DIR, "summary_tables.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
