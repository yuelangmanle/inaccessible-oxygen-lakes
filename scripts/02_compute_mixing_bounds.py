#!/usr/bin/env python3
"""
02_compute_mixing_bounds.py
Exact Dual-Conservation Local vs. Global Physical Feasibility Analysis across ALL 4
US EPA National Lakes Assessment cycles (2007-2022, N = 3,385 QC-passed lake visits).

Verifies exact equivalence (< 1e-10) between:
  (a) Exact monotone-bounded Linear Program (HiGHS) over W_loc
  (b) Exact geometric upper-concave-hull algorithm over all W_loc extreme vertices
Computes:
  - Co-headline paraboloid (p=1.0) and cylindrical (p=0.0) plus ellipsoid (p=0.5) & conical (p=2.0) hypsography
  - Full 48-cell sensitivity grid: 4 fish guilds x 3 refuge volume fractions x 4 hypsographic shapes
  - Ecoregional, morphometric, trophic, lake-origin, multi-cycle & repeat-lake persistence analysis
  - Exact minimum pure-O2 mass budgets M_{O2,min} (kg & kg/ha)
  - Null-model screening error benchmarks (whole-lake mean, whole-lake DO, global mixing, Osgood index)
"""

import json
import os
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy import stats

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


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
# 1. HYPSOGRAPHIC VOLUME DISCRETIZATION (BOTTOM-UP CUMULATIVE VOLUME v in [0, 1])
# ==============================================================================

def build_volume_layers(depths, temps, dos, p=1.0, v_B=0.20):
    """
    Convert depth-ordered profile (z_0 < z_1 < ... < z_{N-1}, surface to bottom)
    into bottom-up finite-volume cells (index 0 = lake bottom, index M-1 = surface)
    under hypsographic area curve A(z) = A_0 * (1 - z / z_max)^p,
    so cumulative bottom-up volume is v(z) = (1 - z / z_max)^(p + 1).
    Splits the cell straddling v = v_B so some exact cumulative index m has V_m == v_B.
    """
    z = np.asarray(depths, dtype=float)
    T = np.asarray(temps, dtype=float)
    O = np.asarray(dos, dtype=float)
    z_max = float(z[-1])
    if z_max <= 0 or len(z) < 2:
        return None

    # Cell edges in depth (surface 0 to z_max)
    edges = np.empty(len(z) + 1, dtype=float)
    edges[0] = 0.0
    edges[1:-1] = 0.5 * (z[:-1] + z[1:])
    edges[-1] = z_max

    # Bottom-up cumulative volume at edges: v(z) = (1 - z/z_max)^(p+1)
    v_edges = (1.0 - np.clip(edges / z_max, 0.0, 1.0)) ** (p + 1.0)
    # Cell volume fractions from surface to bottom: dv_surf[i] = v_edges[i] - v_edges[i+1]
    dv_surf = v_edges[:-1] - v_edges[1:]

    # Reverse to BOTTOM-TO-TOP order (index 0 = deepest cell)
    dv_bot = dv_surf[::-1].copy()
    T_bot = T[::-1].copy()
    O_bot = O[::-1].copy()

    # Drop any numerical zero-volume cells
    pos = dv_bot > 1e-14
    dv_bot, T_bot, O_bot = dv_bot[pos], T_bot[pos], O_bot[pos]
    dv_bot /= dv_bot.sum()

    # Split the cell straddling v_B so V_m == v_B identically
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
    m_idx = int(np.argmin(np.abs(V_cum - v_B)))  # 0-based index where V_cum[m_idx] == v_B
    return dv_bot, T_bot, O_bot, V_cum, m_idx


# ==============================================================================
# 2. EXACT SOLVERS: LOCAL-EXCHANGE LP, GEOMETRIC UPPER CONCAVE HULL & GLOBAL LP
# ==============================================================================

def solve_local_bound_lp(dv, T, O, v_B, T_c):
    """
    Exact LP for O_loc*(T_c, v_B) over the exact monotone-bounded local-exchange polytope:
      max  sum_j (w_j * dv_j) * O_j
      s.t. 1/v_B >= w_0 >= w_1 >= ... >= w_{M-1} >= 0
           sum_j w_j * dv_j = 1
           sum_j w_j * dv_j * T_j <= T_c
    Parameterize via nonnegative increments d_k = w_k - w_{k+1} >= 0 (w_M = 0),
    so w_j = sum_{k=j}^{M-1} d_k, giving:
      sum_j w_j dv_j X_j = sum_k d_k * (sum_{j<=k} dv_j X_j) = sum_k alpha_k * Xbar_k
      where alpha_k = d_k * V_k >= 0, sum_k alpha_k = 1, sum_k (alpha_k / V_k) <= 1/v_B!
    """
    V = np.cumsum(dv)
    Tbar = np.cumsum(dv * T) / V
    Obar = np.cumsum(dv * O) / V
    M = len(dv)

    c = -Obar
    A_ub = np.vstack([Tbar, v_B / V])
    b_ub = np.array([T_c, 1.0])
    A_eq = np.ones((1, M))
    b_eq = np.array([1.0])

    res = linprog(
        c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0),
        method="highs-ds",
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
    )
    if not res.success:
        return np.nan
    return float(-res.fun)


def _upper_hull_eval(pts_T, pts_O, T_c):
    """
    Evaluate max { O : (T, O) in conv(pts), T <= T_c } in O(K log K) via exact
    2D upper concave hull (Andrew's monotone chain) + horizontal extension for T <= T_c.
    """
    if np.min(pts_T) > T_c + 1e-12:
        return np.nan

    # Sort by T ascending, then O descending; deduplicate identical T keeping max O
    order = np.lexsort((-pts_O, pts_T))
    t_s = pts_T[order]
    o_s = pts_O[order]

    # Build upper concave hull
    hull_T = []
    hull_O = []
    for ti, oi in zip(t_s, o_s):
        if hull_T and abs(ti - hull_T[-1]) < 1e-13:
            if oi > hull_O[-1]:
                hull_O[-1] = oi
            continue
        while len(hull_T) >= 2:
            # Cross product of (p[-2]->p[-1]) x (p[-1]->p_new); pop if >= 0 (non-concave)
            dx1 = hull_T[-1] - hull_T[-2]
            dy1 = hull_O[-1] - hull_O[-2]
            dx2 = ti - hull_T[-1]
            dy2 = oi - hull_O[-1]
            if dx1 * dy2 - dy1 * dx2 >= 0.0:
                hull_T.pop()
                hull_O.pop()
            else:
                break
        hull_T.append(float(ti))
        hull_O.append(float(oi))

    hull_T = np.array(hull_T)
    hull_O = np.array(hull_O)

    # Since we maximize O over T <= T_c:
    # Check all hull vertices with T <= T_c plus linear interpolation at T_c if hull spans T_c
    best = -np.inf
    mask = hull_T <= T_c + 1e-14
    if np.any(mask):
        best = float(np.max(hull_O[mask]))
    if hull_T[0] <= T_c <= hull_T[-1]:
        idx = int(np.searchsorted(hull_T, T_c))
        if idx > 0 and idx < len(hull_T):
            t0, t1 = hull_T[idx - 1], hull_T[idx]
            o0, o1 = hull_O[idx - 1], hull_O[idx]
            if t1 > t0:
                o_interp = o0 + (o1 - o0) * (T_c - t0) / (t1 - t0)
                if o_interp > best:
                    best = float(o_interp)
    return float(best) if np.isfinite(best) else np.nan


def get_local_polytope_vertices(dv, T, O, V, m_idx, v_B):
    """
    Enumerate ALL extreme vertices of the exact monotone-bounded local-exchange polytope W_loc:
      1) Pure cumulative-bottom slabs P_k = (Tbar_k, Obar_k) for k >= m_idx (V_k >= v_B)
      2) Two-cutoff unmixed-core + mixed-upper-slab P_{j,k} for 0 <= j < m_idx < k < M:
         w = 1/v_B on [0, V_j], w = (1 - V_j/v_B)/(V_k - V_j) on (V_j, V_k], w = 0 above V_k.
    """
    cumT = np.cumsum(dv * T)
    cumO = np.cumsum(dv * O)
    Tbar = cumT / V
    Obar = cumO / V
    M = len(dv)

    # 1) Single-cutoff vertices k >= m_idx
    pts_T = [Tbar[m_idx:]]
    pts_O = [Obar[m_idx:]]

    # 2) Two-cutoff vertices 0 <= j < m_idx < k < M
    if m_idx > 0 and m_idx < M - 1:
        js = np.arange(0, m_idx)
        ks = np.arange(m_idx + 1, M)
        Vj = V[js][:, None]       # shape (m_idx, 1)
        Vk = V[ks][None, :]       # shape (1, M - m_idx - 1)
        f_core = Vj / v_B         # fraction of refuge left unmixed in [0, V_j]
        denom = Vk - Vj
        # Upper slab average over (V_j, V_k]
        T_slab = (cumT[ks][None, :] - cumT[js][:, None]) / denom
        O_slab = (cumO[ks][None, :] - cumO[js][:, None]) / denom
        T_jk = f_core * Tbar[js][:, None] + (1.0 - f_core) * T_slab
        O_jk = f_core * Obar[js][:, None] + (1.0 - f_core) * O_slab
        pts_T.append(T_jk.ravel())
        pts_O.append(O_jk.ravel())

    return np.concatenate(pts_T), np.concatenate(pts_O)


def solve_local_bound_hull(dv, T, O, V, m_idx, v_B, T_c):
    """Exact geometric upper-concave-hull evaluation of O_loc*(T_c, v_B)."""
    pts_T, pts_O = get_local_polytope_vertices(dv, T, O, V, m_idx, v_B)
    return _upper_hull_eval(pts_T, pts_O, T_c)


def solve_global_bound_lp(dv, T, O, v_B, T_c):
    """
    Exact LP for unconstrained arbitrary-layer mixing bound O_glob*(T_c, v_B):
      max  sum_j x_j * O_j
      s.t. 0 <= x_j <= dv_j / v_B   (where x_j = w_j * dv_j is weight mass from layer j)
           sum_j x_j = 1
           sum_j x_j * T_j <= T_c
    """
    M = len(dv)
    c = -O
    A_ub = T.reshape(1, M)
    b_ub = np.array([T_c])
    A_eq = np.ones((1, M))
    b_eq = np.array([1.0])
    bounds = [(0.0, float(min(1.0, dvj / v_B))) for dvj in dv]
    res = linprog(
        c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
        method="highs-ds",
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
    )
    if not res.success:
        return np.nan
    return float(-res.fun)


def classify_lake_regime(T_B0, O_B0, O_loc, O_glob, T_c, O_c):
    """
    Classify lake status relative to cold-water refuge standard (T_c, O_c):
      - Already_Adequate : T_B0 <= T_c and O_B0 >= O_c (healthy cold-water refuge already exists!)
      - Warm_No_Refuge   : T_B0 > T_c (and even coldest water > T_c, or initial bottom refuge > T_c)
      Among Hypoxic Cold-Water Refuge Candidates (T_B0 <= T_c and O_B0 < O_c):
      - Regime_I_Mixable : O_loc >= O_c
      - Regime_II_Inaccessible_Reversal : O_loc < O_c <= O_glob
      - Regime_III_Global_Deficit : O_glob < O_c
    """
    tol = 1e-9
    if T_B0 > T_c + tol:
        return "Warm_No_Refuge"
    if O_B0 >= O_c - tol:
        return "Already_Adequate"
    # Hypoxic cold-water refuge candidate!
    if np.isfinite(O_loc) and O_loc >= O_c - tol:
        return "Regime_I_Mixable"
    if np.isfinite(O_glob) and O_glob >= O_c - tol:
        return "Regime_II_Inaccessible_Reversal"
    return "Regime_III_Global_Deficit"


# ==============================================================================
# 3. MAIN CONTINENTAL COMPUTATION ENGINE
# ==============================================================================

def evaluate_dataset_config(grouped_profiles, meta_idx, p=1.0, v_B=0.20, T_c=18.0, O_c=5.0, verify_lp=False):
    rows = []
    max_lp_hull_diff = 0.0
    ordering_violations = 0

    for vk, (z, T, O) in grouped_profiles.items():
        built = build_volume_layers(z, T, O, p=p, v_B=v_B)
        if built is None:
            continue
        dv, Tb, Ob, V, m_idx = built

        # Initial bottom refuge state & whole-lake volume-weighted mean
        T_B0 = float(np.sum(dv[:m_idx + 1] * Tb[:m_idx + 1]) / v_B)
        O_B0 = float(np.sum(dv[:m_idx + 1] * Ob[:m_idx + 1]) / v_B)
        T_lake = float(np.sum(dv * Tb))
        O_lake = float(np.sum(dv * Ob))

        O_loc_hull = solve_local_bound_hull(dv, Tb, Ob, V, m_idx, v_B, T_c)
        if verify_lp:
            O_loc_lp = solve_local_bound_lp(dv, Tb, Ob, v_B, T_c)
            if np.isfinite(O_loc_hull) and np.isfinite(O_loc_lp):
                diff = abs(O_loc_hull - O_loc_lp)
                if diff > max_lp_hull_diff:
                    max_lp_hull_diff = diff
            O_loc = O_loc_lp if np.isfinite(O_loc_lp) else O_loc_hull
        else:
            O_loc = O_loc_hull

        O_glob = solve_global_bound_lp(dv, Tb, Ob, v_B, T_c)

        # Verify fundamental ordering O_B0 <= O_loc <= O_glob whenever T_B0 <= T_c
        if T_B0 <= T_c + 1e-9 and np.isfinite(O_loc) and np.isfinite(O_glob):
            if O_loc < O_B0 - 1e-8 or O_glob < O_loc - 1e-8:
                ordering_violations += 1

        regime = classify_lake_regime(T_B0, O_B0, O_loc, O_glob, T_c, O_c)

        # Dimensionless Restoration Feasibility Gap Pi_O = (O_c - O_B0) / (O_loc - O_B0)
        if T_B0 <= T_c and O_B0 < O_c:
            denom = (O_loc - O_B0) if np.isfinite(O_loc) else 0.0
            pi_O = float((O_c - O_B0) / denom) if denom > 1e-9 else np.inf
            inacc_gap = float(O_glob - O_loc) if (np.isfinite(O_glob) and np.isfinite(O_loc)) else np.nan
            do_deficit_loc = float(max(0.0, O_c - O_loc)) if np.isfinite(O_loc) else float(max(0.0, O_c - O_B0))
        else:
            pi_O = np.nan
            inacc_gap = float(O_glob - O_loc) if (np.isfinite(O_glob) and np.isfinite(O_loc)) else np.nan
            do_deficit_loc = 0.0

        # Real morphometric volume & minimum pure-O2 injection floor M_{O2,min} (kg)
        mrow = meta_idx.loc[vk]
        area_ha = float(mrow["area_ha"]) if pd.notna(mrow["area_ha"]) else np.nan
        zmax_m = float(mrow["max_depth_m"]) if pd.notna(mrow["max_depth_m"]) else float(z[-1])
        if np.isfinite(area_ha) and area_ha > 0 and zmax_m > 0:
            v_tot_m3 = (area_ha * 1e4) * zmax_m / (p + 1.0)
            v_B_m3 = v_B * v_tot_m3
            m_o2_min_kg = 1e-3 * v_B_m3 * do_deficit_loc
            m_o2_kgha = m_o2_min_kg / area_ha
            z_mean_m = zmax_m / (p + 1.0)
            osgood_idx = z_mean_m / np.sqrt(area_ha / 100.0)  # area in km^2 = ha / 100
        else:
            v_tot_m3 = v_B_m3 = m_o2_min_kg = m_o2_kgha = z_mean_m = osgood_idx = np.nan

        rows.append({
            "visit_key": vk,
            "T_B0": T_B0, "O_B0": O_B0,
            "T_lake": T_lake, "O_lake": O_lake,
            "O_loc": O_loc, "O_glob": O_glob,
            "inaccessible_gap_mgl": inacc_gap,
            "do_deficit_loc_mgl": do_deficit_loc,
            "Pi_O": pi_O,
            "regime": regime,
            "V_tot_m3": v_tot_m3, "V_B_m3": v_B_m3,
            "M_O2_min_kg": m_o2_min_kg, "M_O2_min_kgha": m_o2_kgha,
            "osgood_index": osgood_idx,
            # Null-model screening flags (for hypoxic cold-water candidates)
            "screen_whole_lake_both": (T_lake <= T_c) and (O_lake >= O_c),
            "screen_whole_lake_O_only": (O_lake >= O_c),
            "screen_global_mix": np.isfinite(O_glob) and (O_glob >= O_c - 1e-9),
            "screen_osgood_weak": np.isfinite(osgood_idx) and (osgood_idx < 6.0),
        })

    res_df = pd.DataFrame(rows)
    return res_df, max_lp_hull_diff, ordering_violations


def build_volume_layers_linear(depths, temps, dos, p=1.0, v_B=0.20, n_grid=50):
    """
    Alternative piecewise-linear vertical profile reconstruction (interpolation sensitivity test):
    Linearly interpolates observed (z, T, O) onto a fine uniform n_grid-layer vertical mesh
    from z=0 to z_max (evaluating each sub-layer at its midpoint depth, flat extrapolation
    above shallowest observation if z[0] > 0), then maps onto exact power-law hypsographic
    bottom-up cumulative volumes v(z) = (1 - z/z_max)^(p+1) with exact split at v_B.
    """
    z = np.asarray(depths, dtype=float)
    T = np.asarray(temps, dtype=float)
    O = np.asarray(dos, dtype=float)
    z_max = float(z[-1])
    if z_max <= 0 or len(z) < 2:
        return None

    edges = np.linspace(0.0, z_max, n_grid + 1)
    mids = 0.5 * (edges[:-1] + edges[1:])
    T_lin = np.interp(mids, z, T)
    O_lin = np.interp(mids, z, O)

    v_edges = (1.0 - np.clip(edges / z_max, 0.0, 1.0)) ** (p + 1.0)
    dv_surf = v_edges[:-1] - v_edges[1:]
    dv_bot = dv_surf[::-1].copy()
    T_bot = T_lin[::-1].copy()
    O_bot = O_lin[::-1].copy()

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


def wilson_ci95(k, n):
    """Exact 95% Wilson score confidence interval for binomial proportion k/n (returned in %)."""
    if n <= 0:
        return [np.nan, np.nan]
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return [float(max(0.0, 100.0 * (center - half))), float(min(100.0, 100.0 * (center + half)))]


def stratified_cluster_domain_ratio_ci95(df_full, domain_mask, y_mask, strata_arr, cluster_arr):
    """
    Stratified-cluster domain ratio-estimator Taylor variance and approximate 95% CI (in %):
      p_hat = sum_{i in D} w_i y_i / sum_{i in D} w_i
      e_{hc} = sum_{i in cluster c, stratum h} w_i * I_D(i) * (y_i - p_hat)
      Var_hat = (1 / W_D^2) * sum_h [ n_h / (n_h - 1) * sum_{c in h} (e_{hc} - ebar_h)^2 ]
    Explicitly accounts for ecoregional stratification and within-lake clustering across
    multi-cycle repeat visits; uses approximate stratified-cluster domain-ratio variance
    omitting GRTS local spatial covariance.
    Handles any singleton strata (n_h < 2) cleanly by skipping and reporting count.
    """
    w = df_full["wgt_tp"].values.astype(float)
    d = np.asarray(domain_mask, dtype=float)
    y = np.asarray(y_mask, dtype=float)
    W_D = float(np.sum(w * d))
    if W_D <= 0 or len(y) == 0:
        return np.nan, np.nan, [np.nan, np.nan], {"n_strata": 0, "n_clusters": 0, "n_singletons": 0}
    p_hat = float(np.sum(w * d * y) / W_D)
    z_lin = w * d * (y - p_hat)
    tmp = pd.DataFrame({
        "stratum": np.asarray(strata_arr),
        "cluster": np.asarray(cluster_arr),
        "z": z_lin,
    })
    cl = tmp.groupby(["stratum", "cluster"], as_index=False)["z"].sum()
    var_tot = 0.0
    n_singletons = 0
    for _, grp in cl.groupby("stratum"):
        nh = len(grp)
        if nh < 2:
            n_singletons += 1
            continue
        eh = grp["z"].values
        ebar = float(np.mean(eh))
        var_tot += (nh / (nh - 1.0)) * float(np.sum((eh - ebar) ** 2))
    se = np.sqrt(max(var_tot, 0.0)) / W_D
    zc = 1.959963984540054
    meta = {
        "n_strata": int(cl["stratum"].nunique()),
        "n_clusters": int(len(cl)),
        "n_singletons": int(n_singletons),
    }
    return (
        100.0 * p_hat,
        100.0 * se,
        [float(max(0.0, 100.0 * (p_hat - zc * se))), float(min(100.0, 100.0 * (p_hat + zc * se)))],
        meta,
    )


def summarize_regimes(df_merged):
    """
    Compute all three clearly separated estimands:
      (a) EPA-weighted population estimates on index visits (visit_no == 1, wgt_tp > 0)
          with stratified-cluster approximate 95% CIs (ag_eco9 strata, unique_id lake clusters;
          omitting GRTS local-neighborhood spatial covariance)
      (b) Pooled sample-visit descriptive census (all visits)
      (c) Unique-lake latest-visit descriptive census (1 latest visit per unique_id)
    """
    hyp_states = ["Regime_I_Mixable", "Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"]
    infeas_states = ["Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"]
    glob_states = ["Regime_I_Mixable", "Regime_II_Inaccessible_Reversal"]
    n_total = len(df_merged)
    vc_all = df_merged["regime"].value_counts().to_dict()
    hyp = df_merged[df_merged["regime"].isin(hyp_states)].copy()
    n_hyp = len(hyp)
    n_r1 = int((hyp["regime"] == "Regime_I_Mixable").sum())
    n_r2 = int((hyp["regime"] == "Regime_II_Inaccessible_Reversal").sum())
    n_r3 = int((hyp["regime"] == "Regime_III_Global_Deficit").sum())
    n_glob_ok = n_r1 + n_r2

    # (a) EPA-weighted population estimates using full index-visit sample (visit_no == 1, wgt_tp > 0)
    idx_full = df_merged[(df_merged["visit_no"] == 1) & (df_merged["wgt_tp"] > 0)].copy()
    hyp_w = idx_full[idx_full["regime"].isin(hyp_states)].copy()
    if len(hyp_w) > 0:
        # Canonical single ecoregion stratum per unique_id (latest cycle) so repeat lakes are never split
        canon_eco = idx_full.sort_values("cycle").groupby("unique_id")["ag_eco9"].last()
        strata_eco = idx_full["unique_id"].map(canon_eco).values
        clusters_uid = idx_full["unique_id"].values
        strata_cyc_eco = (idx_full["cycle"].astype(str) + "_" + idx_full["ag_eco9"].astype(str)).values

        d_hyp = idx_full["regime"].isin(hyp_states).values
        d_glob = idx_full["regime"].isin(glob_states).values

        w_r1, se_r1, ci_r1, vmeta = stratified_cluster_domain_ratio_ci95(
            idx_full, d_hyp, idx_full["regime"].values == "Regime_I_Mixable", strata_eco, clusters_uid
        )
        w_r2, se_r2, ci_r2, _ = stratified_cluster_domain_ratio_ci95(
            idx_full, d_hyp, idx_full["regime"].values == "Regime_II_Inaccessible_Reversal", strata_eco, clusters_uid
        )
        w_r3, se_r3, ci_r3, _ = stratified_cluster_domain_ratio_ci95(
            idx_full, d_hyp, idx_full["regime"].values == "Regime_III_Global_Deficit", strata_eco, clusters_uid
        )
        w_imp, se_imp, ci_imp, _ = stratified_cluster_domain_ratio_ci95(
            idx_full, d_hyp, idx_full["regime"].isin(infeas_states).values, strata_eco, clusters_uid
        )
        w_rev_given_glob, se_rev, ci_rev, _ = stratified_cluster_domain_ratio_ci95(
            idx_full, d_glob, idx_full["regime"].values == "Regime_II_Inaccessible_Reversal", strata_eco, clusters_uid
        )
        # Also record cycle x ag_eco9 (36 strata) sensitivity
        _, se_imp_ce, ci_imp_ce, vmeta_ce = stratified_cluster_domain_ratio_ci95(
            idx_full, d_hyp, idx_full["regime"].isin(infeas_states).values, strata_cyc_eco, clusters_uid
        )
        _, se_rev_ce, ci_rev_ce, _ = stratified_cluster_domain_ratio_ci95(
            idx_full, d_glob, idx_full["regime"].values == "Regime_II_Inaccessible_Reversal", strata_cyc_eco, clusters_uid
        )
        # Kish effective sample size (diagnostic only, not used for variance)
        w = hyp_w["wgt_tp"].values
        n_eff = float((np.sum(w) ** 2) / np.sum(w ** 2))
    else:
        w_r1 = w_r2 = w_r3 = w_imp = w_rev_given_glob = np.nan
        se_r1 = se_r2 = se_r3 = se_imp = se_rev = n_eff = se_imp_ce = se_rev_ce = np.nan
        ci_r1 = ci_r2 = ci_r3 = ci_imp = ci_rev = ci_imp_ce = ci_rev_ce = [np.nan, np.nan]
        vmeta = {"n_strata": 0, "n_clusters": 0, "n_singletons": 0}
        vmeta_ce = {"n_strata": 0, "n_clusters": 0, "n_singletons": 0}

    # (c) Unique-lake latest-visit census (1 latest visit per unique_id)
    uniq_all = df_merged.sort_values(["cycle", "visit_no"]).groupby("unique_id").tail(1)
    uniq_hyp = uniq_all[uniq_all["regime"].isin(hyp_states)]
    u_n = len(uniq_hyp)
    u_r1 = int((uniq_hyp["regime"] == "Regime_I_Mixable").sum())
    u_r2 = int((uniq_hyp["regime"] == "Regime_II_Inaccessible_Reversal").sum())
    u_r3 = int((uniq_hyp["regime"] == "Regime_III_Global_Deficit").sum())

    return {
        "n_total_visits": int(n_total),
        "n_warm_no_refuge": int(vc_all.get("Warm_No_Refuge", 0)),
        "n_already_adequate": int(vc_all.get("Already_Adequate", 0)),
        "n_hypoxic_cold_candidates": int(n_hyp),
        "n_regime_I": n_r1,
        "n_regime_II": n_r2,
        "n_regime_III": n_r3,
        "pct_regime_I_of_hyp": float(100.0 * n_r1 / max(n_hyp, 1)),
        "pct_regime_II_of_hyp": float(100.0 * n_r2 / max(n_hyp, 1)),
        "pct_regime_III_of_hyp": float(100.0 * n_r3 / max(n_hyp, 1)),
        "pct_impossible_of_hyp": float(100.0 * (n_r2 + n_r3) / max(n_hyp, 1)),
        "pct_reversal_among_globally_feasible": float(100.0 * n_r2 / max(n_glob_ok, 1)),
        "weighted_full_index_sample_n": int(len(idx_full)),
        "weighted_index_visits_n": int(len(hyp_w)),
        "weighted_kish_n_eff": n_eff,
        "weighted_variance_method": (
            "Stratified-cluster domain ratio-estimator Taylor linearization "
            "(strata=ag_eco9 [9 ecoregions], PSU/cluster=unique_id across pooled cycles; "
            "approximate stratified-cluster domain-ratio variance omitting GRTS local spatial covariance)"
        ),
        "weighted_variance_design_meta": vmeta,
        "weighted_pct_regime_I": w_r1,
        "weighted_se_regime_I": se_r1,
        "weighted_ci95_regime_I": ci_r1,
        "weighted_pct_regime_II": w_r2,
        "weighted_se_regime_II": se_r2,
        "weighted_ci95_regime_II": ci_r2,
        "weighted_pct_regime_III": w_r3,
        "weighted_se_regime_III": se_r3,
        "weighted_ci95_regime_III": ci_r3,
        "weighted_pct_impossible": w_imp,
        "weighted_se_impossible": se_imp,
        "weighted_ci95_impossible": ci_imp,
        "weighted_pct_reversal_among_glob": w_rev_given_glob,
        "weighted_se_reversal_among_glob": se_rev,
        "weighted_ci95_reversal_among_glob": ci_rev,
        "weighted_cycle_x_eco_sensitivity": {
            "design_meta": vmeta_ce,
            "se_impossible": se_imp_ce,
            "ci95_impossible": ci_imp_ce,
            "se_reversal_among_glob": se_rev_ce,
            "ci95_reversal_among_glob": ci_rev_ce,
        },
        "unique_lake_latest_census": {
            "n_unique_lakes_total": int(len(uniq_all)),
            "n_unique_hypoxic": int(u_n),
            "n_R1": u_r1, "n_R2": u_r2, "n_R3": u_r3,
            "pct_R1": float(100.0 * u_r1 / max(u_n, 1)),
            "pct_R2": float(100.0 * u_r2 / max(u_n, 1)),
            "pct_R3": float(100.0 * u_r3 / max(u_n, 1)),
            "pct_impossible": float(100.0 * (u_r2 + u_r3) / max(u_n, 1)),
            "pct_rev_of_glob": float(100.0 * u_r2 / max(u_r1 + u_r2, 1)),
            "wilson_ci95_impossible": wilson_ci95(u_r2 + u_r3, u_n),
            "wilson_ci95_rev_of_glob": wilson_ci95(u_r2, u_r1 + u_r2),
        },
    }


def benchmark_null_screeners(hyp_df):
    """Quantify False Positive Rate (approves impossible lakes!) & False Negative Rate."""
    true_mix = (hyp_df["regime"] == "Regime_I_Mixable").values
    true_imp = ~true_mix
    n_mix = int(true_mix.sum())
    n_imp = int(true_imp.sum())

    out = {}
    for name, col in [
        ("Whole-Lake Mean (T_lake<=Tc & O_lake>=Oc)", "screen_whole_lake_both"),
        ("Whole-Lake Oxygen Only (O_lake>=Oc)", "screen_whole_lake_O_only"),
        ("Unconstrained Global Mixing (O_glob*>=Oc)", "screen_global_mix"),
        ("Osgood Index Heuristic (OI < 6)", "screen_osgood_weak"),
    ]:
        pred = hyp_df[col].fillna(False).values
        tp = int(np.sum(pred & true_mix))
        fp = int(np.sum(pred & true_imp))
        fn = int(np.sum((~pred) & true_mix))
        tn = int(np.sum((~pred) & true_imp))
        fpr = float(100.0 * fp / max(n_imp, 1))
        fnr = float(100.0 * fn / max(n_mix, 1))
        fdr = float(100.0 * fp / max(tp + fp, 1))  # fraction of approved lakes that FAIL!
        acc = float(100.0 * (tp + tn) / max(len(hyp_df), 1))
        out[name] = {
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "FPR_pct_of_impossible": fpr,
            "FDR_pct_of_approved_that_fail": fdr,
            "FNR_pct_of_mixable_missed": fnr,
            "accuracy_pct": acc,
        }
    return out


def _cluster_boot_rate_ci95(sub_df, success_mask_fn, B=1000, seed=2026):
    """
    1,000-resample lake-cluster bootstrap 95% CI (percentile, in %) for a transition rate,
    resampling unique lakes (clusters) with replacement to preserve within-lake correlation
    across multiple consecutive observed-cycle pairs.
    """
    if len(sub_df) == 0:
        return [np.nan, np.nan]
    ks, ns = [], []
    for _, grp in sub_df.groupby("unique_id", sort=True):
        ks.append(int(np.sum(success_mask_fn(grp))))
        ns.append(int(len(grp)))
    ks_arr = np.asarray(ks, dtype=float)
    ns_arr = np.asarray(ns, dtype=float)
    n_u = len(ks_arr)
    if n_u == 0:
        return [np.nan, np.nan]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_u, size=(B, n_u))
    rates = 100.0 * ks_arr[draws].sum(axis=1) / np.maximum(ns_arr[draws].sum(axis=1), 1.0)
    return [float(np.percentile(rates, 2.5)), float(np.percentile(rates, 97.5))]


def _gap_summary(df_pairs):
    """Summarize inter-observation cycle gaps (in years) across consecutive observed-cycle pairs."""
    n_tot = int(len(df_pairs))
    if n_tot == 0:
        return {"n_pairs": 0, "by_gap_years": {}, "median_gap_years": np.nan, "mean_gap_years": np.nan}
    vc = df_pairs["gap_years"].value_counts().sort_index()
    by_gap = {
        str(int(g)): {"n": int(cnt), "pct": round(100.0 * int(cnt) / n_tot, 1)}
        for g, cnt in vc.items()
    }
    return {
        "n_pairs": n_tot,
        "by_gap_years": by_gap,
        "median_gap_years": float(df_pairs["gap_years"].median()),
        "mean_gap_years": round(float(df_pairs["gap_years"].mean()), 2),
    }


def analyze_repeat_lakes(df_merged):
    """Longitudinal regime transition matrix & persistence on repeat-sampled lakes (UNIQUE_ID)."""
    # Keep index visits (VISIT_NO == 1) per (unique_id, cycle)
    idx = df_merged[df_merged["visit_no"] == 1].sort_values(["unique_id", "cycle"]).drop_duplicates(["unique_id", "cycle"])
    counts = idx.groupby("unique_id")["cycle"].nunique()
    rep_ids = set(counts[counts >= 2].index)
    rep = idx[idx["unique_id"].isin(rep_ids)].copy()

    # Build consecutive observed-cycle transitions (t -> next observed cycle)
    pairs = []
    for uid, grp in rep.groupby("unique_id"):
        grp = grp.sort_values("cycle")
        regs = grp["regime"].values
        cycs = grp["cycle"].values
        for i in range(len(regs) - 1):
            pairs.append({
                "unique_id": uid,
                "c1": int(cycs[i]),
                "c2": int(cycs[i + 1]),
                "gap_years": int(cycs[i + 1] - cycs[i]),
                "from": regs[i],
                "to": regs[i + 1],
            })
    p_df = pd.DataFrame(pairs)
    ct = pd.crosstab(p_df["from"], p_df["to"])

    # Next-observed survey-cycle transition rates with exact Wilson & lake-cluster bootstrap 95% CIs
    infeas = {"Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"}
    from_infeas = p_df[p_df["from"].isin(infeas)]
    k_infeas_stay = int(from_infeas["to"].isin(infeas).sum())
    n_infeas_tr = int(len(from_infeas))
    n_infeas_lakes = int(from_infeas["unique_id"].nunique())
    k_infeas_warm = int((from_infeas["to"] == "Warm_No_Refuge").sum())
    persist_infeas_pct = float(100.0 * k_infeas_stay / max(n_infeas_tr, 1)) if n_infeas_tr > 0 else np.nan

    from_r2 = p_df[p_df["from"] == "Regime_II_Inaccessible_Reversal"]
    k_r2_stay = int(from_r2["to"].isin(infeas).sum())
    n_r2_tr = int(len(from_r2))
    r2_stay_infeas_pct = float(100.0 * k_r2_stay / max(n_r2_tr, 1)) if n_r2_tr > 0 else np.nan

    from_r3 = p_df[p_df["from"] == "Regime_III_Global_Deficit"]
    k_r3_stay = int(from_r3["to"].isin(infeas).sum())
    n_r3_tr = int(len(from_r3))
    r3_stay_infeas_pct = float(100.0 * k_r3_stay / max(n_r3_tr, 1)) if n_r3_tr > 0 else np.nan

    boot_infeas_stay = _cluster_boot_rate_ci95(from_infeas, lambda g: g["to"].isin(infeas), B=1000, seed=2026)
    boot_infeas_warm = _cluster_boot_rate_ci95(from_infeas, lambda g: g["to"] == "Warm_No_Refuge", B=1000, seed=2026)
    boot_r2_stay = _cluster_boot_rate_ci95(from_r2, lambda g: g["to"].isin(infeas), B=1000, seed=2026)
    boot_r3_stay = _cluster_boot_rate_ci95(from_r3, lambda g: g["to"].isin(infeas), B=1000, seed=2026)

    return {
        "n_repeat_unique_lakes": int(len(rep_ids)),
        "n_consecutive_cycle_transitions": int(len(p_df)),
        "cycle_gap_years_all_transitions": _gap_summary(p_df),
        "n_transitions_from_infeasible": n_infeas_tr,
        "n_unique_lakes_from_infeasible": n_infeas_lakes,
        "cycle_gap_years_from_infeasible": _gap_summary(from_infeas),
        "k_infeasible_to_infeasible": k_infeas_stay,
        "k_infeasible_to_warm_no_refuge": k_infeas_warm,
        "persistence_infeasible_to_infeasible_pct": persist_infeas_pct,
        "persistence_infeasible_wilson_ci95": wilson_ci95(k_infeas_stay, n_infeas_tr),
        "persistence_infeasible_cluster_boot_ci95": boot_infeas_stay,
        "bootstrap_B": 1000,
        "bootstrap_seed": 2026,
        "infeasible_to_warm_pct": float(100.0 * k_infeas_warm / max(n_infeas_tr, 1)) if n_infeas_tr > 0 else np.nan,
        "infeasible_to_warm_wilson_ci95": wilson_ci95(k_infeas_warm, n_infeas_tr),
        "infeasible_to_warm_cluster_boot_ci95": boot_infeas_warm,
        "n_transitions_from_r2": n_r2_tr,
        "k_r2_to_infeasible": k_r2_stay,
        "r2_to_infeasible_pct": r2_stay_infeas_pct,
        "r2_to_infeasible_wilson_ci95": wilson_ci95(k_r2_stay, n_r2_tr),
        "r2_to_infeasible_cluster_boot_ci95": boot_r2_stay,
        "n_transitions_from_r3": n_r3_tr,
        "k_r3_to_infeasible": k_r3_stay,
        "r3_to_infeasible_pct": r3_stay_infeas_pct,
        "r3_to_infeasible_wilson_ci95": wilson_ci95(k_r3_stay, n_r3_tr),
        "r3_to_infeasible_cluster_boot_ci95": boot_r3_stay,
        "transition_matrix": ct.to_dict(),
    }


def run_vertical_interpolation_sensitivity(grouped_profiles, base_df, p=1.0, v_B=0.20, T_c=18.0, O_c=5.0, n_grid=50):
    """
    Vertical interpolation sensitivity test: Compare piecewise-linear 50-layer vertical reconstruction
    against baseline midpoint piecewise-constant discretization across ALL 3,385 lake visits.
    """
    base_idx = base_df.set_index("visit_key")
    rows = []
    for vk, (z, T, O) in grouped_profiles.items():
        built = build_volume_layers_linear(z, T, O, p=p, v_B=v_B, n_grid=n_grid)
        if built is None:
            continue
        dv, Tb, Ob, V, m_idx = built
        T_B0 = float(np.sum(dv[:m_idx + 1] * Tb[:m_idx + 1]) / v_B)
        O_B0 = float(np.sum(dv[:m_idx + 1] * Ob[:m_idx + 1]) / v_B)
        O_loc = solve_local_bound_hull(dv, Tb, Ob, V, m_idx, v_B, T_c)
        O_glob = solve_global_bound_lp(dv, Tb, Ob, v_B, T_c)
        reg = classify_lake_regime(T_B0, O_B0, O_loc, O_glob, T_c, O_c)
        rows.append({
            "visit_key": vk,
            "O_loc_lin": O_loc, "O_glob_lin": O_glob, "regime_lin": reg,
            "O_loc_const": float(base_idx.loc[vk, "O_loc"]),
            "O_glob_const": float(base_idx.loc[vk, "O_glob"]),
            "regime_const": str(base_idx.loc[vk, "regime"]),
        })
    cdf = pd.DataFrame(rows)
    hyp_states = {"Regime_I_Mixable", "Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"}
    hyp_lin = cdf[cdf["regime_lin"].isin(hyp_states)]
    both_hyp = cdf[cdf["regime_lin"].isin(hyp_states) & cdf["regime_const"].isin(hyp_states)]
    diff_loc = (both_hyp["O_loc_lin"] - both_hyp["O_loc_const"]).abs().dropna()
    diff_glob = (both_hyp["O_glob_lin"] - both_hyp["O_glob_const"]).abs().dropna()

    n_h = len(hyp_lin)
    r1 = int((hyp_lin["regime_lin"] == "Regime_I_Mixable").sum())
    r2 = int((hyp_lin["regime_lin"] == "Regime_II_Inaccessible_Reversal").sum())
    r3 = int((hyp_lin["regime_lin"] == "Regime_III_Global_Deficit").sum())

    return {
        "n_grid_layers": n_grid,
        "n_total_visits": int(len(cdf)),
        "exact_5class_agreement_all_visits_pct": float(100.0 * (cdf["regime_lin"] == cdf["regime_const"]).mean()),
        "n_shared_hypoxic_candidates": int(len(both_hyp)),
        "exact_3regime_agreement_shared_hyp_pct": float(100.0 * (both_hyp["regime_lin"] == both_hyp["regime_const"]).mean()),
        "binary_mixable_vs_impossible_agreement_shared_hyp_pct": float(
            100.0 * ((both_hyp["regime_lin"] == "Regime_I_Mixable") == (both_hyp["regime_const"] == "Regime_I_Mixable")).mean()
        ),
        "median_abs_diff_O_loc_mgl": float(diff_loc.median()),
        "p95_abs_diff_O_loc_mgl": float(diff_loc.quantile(0.95)),
        "median_abs_diff_O_glob_mgl": float(diff_glob.median()),
        "linear_n_hyp": int(n_h),
        "linear_pct_R1": float(100.0 * r1 / max(n_h, 1)),
        "linear_pct_R2": float(100.0 * r2 / max(n_h, 1)),
        "linear_pct_R3": float(100.0 * r3 / max(n_h, 1)),
        "linear_pct_impossible": float(100.0 * (r2 + r3) / max(n_h, 1)),
        "linear_pct_rev_of_glob": float(100.0 * r2 / max(r1 + r2, 1)),
    }


def solve_local_bound_unconstrained_T_lp(dv, O, v_B):
    """
    Exact LP for the temperature-unconstrained local monotone ceiling O_loc*(inf, v_B):
      max  sum_j (w_j * dv_j) * O_j
      s.t. 1/v_B >= w_0 >= w_1 >= ... >= w_{M-1} >= 0
           sum_j w_j * dv_j = 1
    (No temperature constraint T_B <= T_c.)
    Note: Equals max_{V_k >= v_B} Obar_k when single-cutoff prefix averages dominate,
    but for profiles with subsurface DO maxima inside v < v_B, two-cutoff vertices
    P_{j,k} can strictly exceed the single-cutoff prefix mean.
    """
    V = np.cumsum(dv)
    Obar = np.cumsum(dv * O) / V
    M = len(dv)
    res = linprog(
        -Obar,
        A_ub=(v_B / V).reshape(1, M),
        b_ub=np.array([1.0]),
        A_eq=np.ones((1, M)),
        b_eq=np.array([1.0]),
        bounds=(0.0, 1.0),
        method="highs-ds",
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
    )
    if not res.success:
        return np.nan
    return float(-res.fun)


def solve_min_T_for_local_O_lp(dv, T, O, v_B, O_target):
    """Exact minimum refuge temperature T_B achievable over W_loc subject to O_B >= O_target."""
    V = np.cumsum(dv)
    Tbar = np.cumsum(dv * T) / V
    Obar = np.cumsum(dv * O) / V
    M = len(dv)
    res = linprog(
        Tbar,
        A_ub=np.vstack([-Obar, v_B / V]),
        b_ub=np.array([-O_target, 1.0]),
        A_eq=np.ones((1, M)),
        b_eq=np.array([1.0]),
        bounds=(0.0, 1.0),
        method="highs-ds",
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
    )
    if not res.success:
        return np.nan
    return float(res.fun)


def _upper_hull_min_T_for_O(pts_T, pts_O, O_target):
    """Minimum T in conv(pts) achieving O >= O_target via exact upper concave hull."""
    order = np.lexsort((-pts_O, pts_T))
    t_s, o_s = pts_T[order], pts_O[order]
    hull_T, hull_O = [], []
    for ti, oi in zip(t_s, o_s):
        if hull_T and abs(ti - hull_T[-1]) < 1e-13:
            if oi > hull_O[-1]:
                hull_O[-1] = oi
            continue
        while len(hull_T) >= 2:
            dx1, dy1 = hull_T[-1] - hull_T[-2], hull_O[-1] - hull_O[-2]
            dx2, dy2 = ti - hull_T[-1], oi - hull_O[-1]
            if dx1 * dy2 - dy1 * dx2 >= 0.0:
                hull_T.pop()
                hull_O.pop()
            else:
                break
        hull_T.append(float(ti))
        hull_O.append(float(oi))
    hull_T = np.array(hull_T)
    hull_O = np.array(hull_O)
    idx_max = int(np.argmax(hull_O))
    if hull_O[idx_max] < O_target - 1e-12:
        return np.nan
    hull_T, hull_O = hull_T[:idx_max + 1], hull_O[:idx_max + 1]
    if hull_O[0] >= O_target - 1e-12:
        return float(hull_T[0])
    for i in range(1, len(hull_O)):
        if hull_O[i] >= O_target - 1e-12:
            denom = hull_O[i] - hull_O[i - 1]
            if denom <= 0:
                return float(hull_T[i])
            frac = (O_target - hull_O[i - 1]) / denom
            return float(hull_T[i - 1] + frac * (hull_T[i] - hull_T[i - 1]))
    return np.nan


def decompose_regime_II_mechanisms(grouped_profiles, df_merged, p=1.0, v_B=0.20, T_c=18.0, O_c=5.0):
    """
    Decompose every Regime II reversal into:
      - Sub-regime IIa (Monotone-Dilution Blocked): O_loc*(inf) < O_c
      - Sub-regime IIb (Thermally Blocked): O_loc*(inf) >= O_c > O_loc*(T_c)
    Verifies LP vs full-vertex hull vs single-cutoff prefix-mean exactness.
    """
    tol = 1e-9
    hyp_states = ["Regime_I_Mixable", "Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"]
    r2 = df_merged[df_merged["regime"] == "Regime_II_Inaccessible_Reversal"].copy()

    recs = []
    max_lp_vs_prefix_r2 = 0.0
    max_lp_vs_hull_r2 = 0.0
    max_tcross_lp_vs_hull = 0.0
    prefix_strict_lt_lp_r2 = []

    for _, row in r2.iterrows():
        vk = row["visit_key"]
        z, T, O = grouped_profiles[vk]
        dv, Tb, Ob, V, m_idx = build_volume_layers(z, T, O, p=p, v_B=v_B)
        ol_inf_lp = solve_local_bound_unconstrained_T_lp(dv, Ob, v_B)
        Obar = np.cumsum(dv * Ob) / V
        ol_inf_prefix = float(np.max(Obar[m_idx:]))
        pts_T, pts_O = get_local_polytope_vertices(dv, Tb, Ob, V, m_idx, v_B)
        ol_inf_hull = float(np.max(pts_O))

        d_pref = abs(ol_inf_lp - ol_inf_prefix)
        d_hull = abs(ol_inf_lp - ol_inf_hull)
        max_lp_vs_prefix_r2 = max(max_lp_vs_prefix_r2, d_pref)
        max_lp_vs_hull_r2 = max(max_lp_vs_hull_r2, d_hull)
        if ol_inf_lp - ol_inf_prefix > 1e-9:
            prefix_strict_lt_lp_r2.append({
                "visit_key": str(vk),
                "O_loc_inf_lp": float(ol_inf_lp),
                "O_loc_inf_prefix": float(ol_inf_prefix),
                "diff_mgl": float(ol_inf_lp - ol_inf_prefix),
                "flips_subregime": bool((ol_inf_lp >= O_c - tol) != (ol_inf_prefix >= O_c - tol)),
            })

        t_plat = solve_min_T_for_local_O_lp(dv, Tb, Ob, v_B, ol_inf_lp)
        if ol_inf_lp >= O_c - tol:
            sub = "IIb_Thermally_Blocked"
            t_cross_lp = solve_min_T_for_local_O_lp(dv, Tb, Ob, v_B, O_c)
            t_cross_hull = _upper_hull_min_T_for_O(pts_T, pts_O, O_c)
            if np.isfinite(t_cross_lp) and np.isfinite(t_cross_hull):
                max_tcross_lp_vs_hull = max(max_tcross_lp_vs_hull, abs(t_cross_lp - t_cross_hull))
        else:
            sub = "IIa_Monotone_Dilution_Blocked"
            t_cross_lp = np.nan

        recs.append({
            "visit_key": str(vk),
            "unique_id": str(row["unique_id"]),
            "cycle": int(row["cycle"]),
            "visit_no": int(row["visit_no"]),
            "wgt_tp": float(row["wgt_tp"]) if pd.notna(row["wgt_tp"]) else 0.0,
            "state": str(row["state"]),
            "ag_eco9": str(row["ag_eco9"]),
            "z_max_m": float(row["profile_max_depth_m"]),
            "n_depths": int(row["n_depths"]),
            "T_B0": float(row["T_B0"]),
            "O_B0": float(row["O_B0"]),
            "O_lake": float(row["O_lake"]),
            "O_loc_Tc": float(row["O_loc"]),
            "O_loc_inf": float(ol_inf_lp),
            "O_loc_inf_prefix": float(ol_inf_prefix),
            "O_glob_Tc": float(row["O_glob"]),
            "T_plateau_C": float(t_plat) if np.isfinite(t_plat) else None,
            "T_cross_Oc_C": float(t_cross_lp) if np.isfinite(t_cross_lp) else None,
            "subregime": sub,
        })

    # Across ALL 3,385 visits, count how many times exact LP strictly exceeds single-cutoff prefix mean
    n_all_lp_gt_prefix = 0
    max_all_lp_minus_prefix = 0.0
    max_all_lp_gt_prefix_vk = None
    for vk, (z, T, O) in grouped_profiles.items():
        dv, Tb, Ob, V, m_idx = build_volume_layers(z, T, O, p=p, v_B=v_B)
        ol_inf_lp = solve_local_bound_unconstrained_T_lp(dv, Ob, v_B)
        Obar = np.cumsum(dv * Ob) / V
        ol_inf_prefix = float(np.max(Obar[m_idx:]))
        diff = ol_inf_lp - ol_inf_prefix
        if diff > 1e-9:
            n_all_lp_gt_prefix += 1
            if diff > max_all_lp_minus_prefix:
                max_all_lp_minus_prefix = float(diff)
                max_all_lp_gt_prefix_vk = str(vk)

    rdf = pd.DataFrame(recs)
    n_r2 = int(len(rdf))
    n_iia = int((rdf["subregime"] == "IIa_Monotone_Dilution_Blocked").sum())
    n_iib = int((rdf["subregime"] == "IIb_Thermally_Blocked").sum())

    # EPA-weighted shares (index visits: visit_no == 1, wgt_tp > 0)
    rw = rdf[(rdf["visit_no"] == 1) & (rdf["wgt_tp"] > 0)]
    w_r2_tot = float(rw["wgt_tp"].sum())
    w_iia_of_r2 = float(100.0 * rw.loc[rw["subregime"] == "IIa_Monotone_Dilution_Blocked", "wgt_tp"].sum() / max(w_r2_tot, 1e-12))
    w_iib_of_r2 = float(100.0 * rw.loc[rw["subregime"] == "IIb_Thermally_Blocked", "wgt_tp"].sum() / max(w_r2_tot, 1e-12))

    hw = df_merged[(df_merged["visit_no"] == 1) & (df_merged["wgt_tp"] > 0) & (df_merged["regime"].isin(hyp_states))]
    w_hyp_tot = float(hw["wgt_tp"].sum())
    w_iia_of_hyp = float(100.0 * rw.loc[rw["subregime"] == "IIa_Monotone_Dilution_Blocked", "wgt_tp"].sum() / max(w_hyp_tot, 1e-12))
    w_iib_of_hyp = float(100.0 * rw.loc[rw["subregime"] == "IIb_Thermally_Blocked", "wgt_tp"].sum() / max(w_hyp_tot, 1e-12))

    # Boundary-exact cases (within 1e-6 of O_c)
    exact_boundary_r2 = [
        {"visit_key": r["visit_key"], "O_loc_inf": r["O_loc_inf"], "subregime": r["subregime"]}
        for r in recs if abs(r["O_loc_inf"] - O_c) < 1e-6
    ]

    # Crescent Bay check (if present)
    cb_rows = rdf[rdf["visit_key"] == "2022_NLA22_WA-10032_V1"]
    crescent_bay = cb_rows.iloc[0].to_dict() if len(cb_rows) else None

    # Top NLA 2022 IIb candidates (ranked by clarity = (O_inf - O_c) * (O_c - O_loc) * min(n_depths, 20))
    c22 = rdf[(rdf["cycle"] == 2022) & (rdf["subregime"] == "IIb_Thermally_Blocked")].copy()
    if len(c22):
        c22["clarity_score"] = (c22["O_loc_inf"] - O_c) * (O_c - c22["O_loc_Tc"]) * np.minimum(c22["n_depths"], 20)
        c22 = c22.sort_values("clarity_score", ascending=False)
        nla2022_iib_list = c22.drop(columns=["wgt_tp", "visit_no", "clarity_score"]).to_dict("records")
    else:
        nla2022_iib_list = []

    iia_vals = rdf.loc[rdf["subregime"] == "IIa_Monotone_Dilution_Blocked", "O_loc_inf"]
    iib_vals = rdf.loc[rdf["subregime"] == "IIb_Thermally_Blocked", "O_loc_inf"]
    iib_tcross = rdf.loc[rdf["subregime"] == "IIb_Thermally_Blocked", "T_cross_Oc_C"].dropna()

    return {
        "p": float(p),
        "v_B": float(v_B),
        "T_c": float(T_c),
        "O_c": float(O_c),
        "n_regime_II": n_r2,
        "n_IIa_dilution_blocked": n_iia,
        "pct_IIa_of_R2": round(100.0 * n_iia / max(n_r2, 1), 2),
        "n_IIb_thermally_blocked": n_iib,
        "pct_IIb_of_R2": round(100.0 * n_iib / max(n_r2, 1), 2),
        "weighted_index_R2_n": int(len(rw)),
        "weighted_index_IIa_n": int((rw["subregime"] == "IIa_Monotone_Dilution_Blocked").sum()),
        "weighted_index_IIb_n": int((rw["subregime"] == "IIb_Thermally_Blocked").sum()),
        "weighted_pct_IIa_of_R2": round(w_iia_of_r2, 2),
        "weighted_pct_IIb_of_R2": round(w_iib_of_r2, 2),
        "weighted_pct_IIa_of_hypoxic": round(w_iia_of_hyp, 2),
        "weighted_pct_IIb_of_hypoxic": round(w_iib_of_hyp, 2),
        "max_lp_vs_full_hull_diff_r2_mgl": float(max_lp_vs_hull_r2),
        "max_lp_vs_prefix_mean_diff_r2_mgl": float(max_lp_vs_prefix_r2),
        "max_tcross_lp_vs_hull_diff_C": float(max_tcross_lp_vs_hull),
        "prefix_strictly_below_lp_r2_cases": prefix_strict_lt_lp_r2,
        "all_visits_lp_gt_prefix_count": int(n_all_lp_gt_prefix),
        "all_visits_max_lp_minus_prefix_mgl": float(max_all_lp_minus_prefix),
        "all_visits_max_lp_minus_prefix_visit_key": max_all_lp_gt_prefix_vk,
        "exact_boundary_cases_within_1e6": exact_boundary_r2,
        "IIa_O_loc_inf_summary_mgl": {
            "q25": round(float(iia_vals.quantile(0.25)), 4) if len(iia_vals) else None,
            "median": round(float(iia_vals.median()), 4) if len(iia_vals) else None,
            "q75": round(float(iia_vals.quantile(0.75)), 4) if len(iia_vals) else None,
            "max": round(float(iia_vals.max()), 4) if len(iia_vals) else None,
        },
        "IIb_O_loc_inf_summary_mgl": {
            "q25": round(float(iib_vals.quantile(0.25)), 4) if len(iib_vals) else None,
            "median": round(float(iib_vals.median()), 4) if len(iib_vals) else None,
            "q75": round(float(iib_vals.quantile(0.75)), 4) if len(iib_vals) else None,
            "max": round(float(iib_vals.max()), 4) if len(iib_vals) else None,
        },
        "IIb_T_cross_Oc_summary_C": {
            "min": round(float(iib_tcross.min()), 4) if len(iib_tcross) else None,
            "q25": round(float(iib_tcross.quantile(0.25)), 4) if len(iib_tcross) else None,
            "median": round(float(iib_tcross.median()), 4) if len(iib_tcross) else None,
            "q75": round(float(iib_tcross.quantile(0.75)), 4) if len(iib_tcross) else None,
            "max": round(float(iib_tcross.max()), 4) if len(iib_tcross) else None,
        },
        "crescent_bay_WA10032": crescent_bay,
        "nla2022_IIb_count": int(len(nla2022_iib_list)),
        "nla2022_IIb_top3_cleanest": nla2022_iib_list[:3],
        "nla2022_IIb_all": nla2022_iib_list,
    }


def evaluate_decision_gray_zone(df_merged, O_c=5.0, half_width=0.5):
    """
    Partition cold hypoxic visits and individual regimes around O_c +/- half_width:
      - Confidently Excluded: O_loc* < O_c - half_width
      - Grey Zone (Excluded Side): O_c - half_width <= O_loc* < O_c - tol
      - Grey Zone (Viable Side):   O_c - tol <= O_loc* <= O_c + half_width
      - Confidently Viable:        O_loc* > O_c + half_width
    """
    tol = 1e-9
    lo = O_c - half_width
    hi = O_c + half_width
    hyp_states = ["Regime_I_Mixable", "Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"]
    hyp = df_merged[df_merged["regime"].isin(hyp_states)].copy()

    def _bin_stats(sub):
        n = int(len(sub))
        ol = sub["O_loc"]
        c_excl = int((ol < lo).sum())
        c_gz_lo = int(((ol >= lo) & (ol < O_c - tol)).sum())
        c_gz_hi = int(((ol >= O_c - tol) & (ol <= hi)).sum())
        c_gz_eq = int((np.abs(ol - O_c) <= tol).sum())
        c_viable = int((ol > hi).sum())
        c_gz_tot = c_gz_lo + c_gz_hi
        return {
            "n": n,
            "confidently_excluded_lt_4.5_n": c_excl,
            "confidently_excluded_lt_4.5_pct": round(100.0 * c_excl / max(n, 1), 2),
            "grey_zone_total_4.5_to_5.5_n": c_gz_tot,
            "grey_zone_total_4.5_to_5.5_pct": round(100.0 * c_gz_tot / max(n, 1), 2),
            "grey_zone_excluded_side_4.5_to_5.0_n": c_gz_lo,
            "grey_zone_excluded_side_4.5_to_5.0_pct": round(100.0 * c_gz_lo / max(n, 1), 2),
            "grey_zone_viable_side_5.0_to_5.5_n": c_gz_hi,
            "grey_zone_viable_side_5.0_to_5.5_pct": round(100.0 * c_gz_hi / max(n, 1), 2),
            "exact_on_threshold_n": c_gz_eq,
            "confidently_viable_gt_5.5_n": c_viable,
            "confidently_viable_gt_5.5_pct": round(100.0 * c_viable / max(n, 1), 2),
        }

    # EPA-weighted proportions on hypoxic index visits
    hw = hyp[(hyp["visit_no"] == 1) & (hyp["wgt_tp"] > 0)]
    wt = float(hw["wgt_tp"].sum())
    w_stats = {
        "weighted_index_hypoxic_n": int(len(hw)),
        "confidently_excluded_lt_4.5_pct": round(100.0 * float(hw.loc[hw["O_loc"] < lo, "wgt_tp"].sum()) / max(wt, 1e-12), 2),
        "grey_zone_total_4.5_to_5.5_pct": round(100.0 * float(hw.loc[(hw["O_loc"] >= lo) & (hw["O_loc"] <= hi), "wgt_tp"].sum()) / max(wt, 1e-12), 2),
        "grey_zone_excluded_side_4.5_to_5.0_pct": round(100.0 * float(hw.loc[(hw["O_loc"] >= lo) & (hw["O_loc"] < O_c - tol), "wgt_tp"].sum()) / max(wt, 1e-12), 2),
        "grey_zone_viable_side_5.0_to_5.5_pct": round(100.0 * float(hw.loc[(hw["O_loc"] >= O_c - tol) & (hw["O_loc"] <= hi), "wgt_tp"].sum()) / max(wt, 1e-12), 2),
        "confidently_viable_gt_5.5_pct": round(100.0 * float(hw.loc[hw["O_loc"] > hi, "wgt_tp"].sum()) / max(wt, 1e-12), 2),
    }

    return {
        "O_c": float(O_c),
        "half_width": float(half_width),
        "buffer_range": [float(lo), float(hi)],
        "all_cold_hypoxic": _bin_stats(hyp),
        "regime_I": _bin_stats(hyp[hyp["regime"] == "Regime_I_Mixable"]),
        "regime_II": _bin_stats(hyp[hyp["regime"] == "Regime_II_Inaccessible_Reversal"]),
        "regime_III": _bin_stats(hyp[hyp["regime"] == "Regime_III_Global_Deficit"]),
        "epa_weighted_all_cold_hypoxic": w_stats,
    }


def check_contiguous_oxythermal_habitat(grouped_profiles, df_merged, p=1.0, v_B=0.20, T_c=18.0, O_c=5.0):
    """
    Compare bottom-20% volume-mean refuge classification against simultaneous
    layer-by-layer oxythermal habitat (T(z) <= T_c AND O(z) >= O_c), measuring
    presence of any observed layer, total simultaneous volume, and maximum
    contiguous layer volume fraction (and whether it forms a squeeze band above
    hypoxic bottom water O_0 < O_c).
    """
    tol = 1e-9

    def _max_contig_and_best_run(dv, mask):
        best_v, best_start = 0.0, -1
        cur_v, cur_start = 0.0, -1
        for i, (dvi, mi) in enumerate(zip(dv, mask)):
            if mi:
                if cur_start < 0:
                    cur_start = i
                cur_v += float(dvi)
                if cur_v > best_v:
                    best_v = cur_v
                    best_start = cur_start
            else:
                cur_v = 0.0
                cur_start = -1
        return best_v, best_start

    recs = []
    n_tol_diff = 0
    for _, row in df_merged.iterrows():
        vk = row["visit_key"]
        z, T, O = grouped_profiles[vk]
        dv, Tb, Ob, V, m_idx = build_volume_layers(z, T, O, p=p, v_B=v_B)
        h_raw = (T <= T_c + tol) & (O >= O_c - tol)
        h_bot = (Tb <= T_c + tol) & (Ob >= O_c - tol)
        h_bot_strict = (Tb <= T_c) & (Ob >= O_c)
        any_obs = bool(np.any(h_raw))
        tot_vol = float(np.sum(dv[h_bot]))
        max_contig, best_start = _max_contig_and_best_run(dv, h_bot)
        max_contig_strict, _ = _max_contig_and_best_run(dv, h_bot_strict)
        if abs(max_contig - max_contig_strict) > 1e-12 or any_obs != bool(np.any(h_bot)):
            n_tol_diff += 1
        squeezed_above_hyp = bool((best_start > 0) and (Ob[0] < O_c - tol))
        recs.append({
            "visit_key": str(vk),
            "regime": str(row["regime"]),
            "any_layer": any_obs,
            "tot_vol": tot_vol,
            "max_contig": max_contig,
            "squeezed_above_hyp": squeezed_above_hyp,
        })

    rdf = pd.DataFrame(recs)
    hyp_states = ["Regime_I_Mixable", "Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"]

    def _summarize(sub):
        n = int(len(sub))
        if n == 0:
            return {"n": 0}
        a_n = int(sub["any_layer"].sum())
        z_n = n - a_n
        c05 = int((sub["max_contig"] >= 0.05 - 1e-12).sum())
        c10 = int((sub["max_contig"] >= 0.10 - 1e-12).sum())
        c20 = int((sub["max_contig"] >= 0.20 - 1e-12).sum())
        t10 = int((sub["tot_vol"] >= 0.10 - 1e-12).sum())
        t20 = int((sub["tot_vol"] >= 0.20 - 1e-12).sum())
        sq05 = int(((sub["max_contig"] >= 0.05 - 1e-12) & sub["squeezed_above_hyp"]).sum())
        sq10 = int(((sub["max_contig"] >= 0.10 - 1e-12) & sub["squeezed_above_hyp"]).sum())
        return {
            "n": n,
            "any_layer_n": a_n,
            "any_layer_pct": round(100.0 * a_n / n, 2),
            "zero_layer_n": z_n,
            "zero_layer_pct": round(100.0 * z_n / n, 2),
            "contig_ge_5pct_n": c05,
            "contig_ge_5pct_pct": round(100.0 * c05 / n, 2),
            "contig_ge_10pct_n": c10,
            "contig_ge_10pct_pct": round(100.0 * c10 / n, 2),
            "contig_ge_20pct_n": c20,
            "contig_ge_20pct_pct": round(100.0 * c20 / n, 2),
            "total_vol_ge_10pct_n": t10,
            "total_vol_ge_10pct_pct": round(100.0 * t10 / n, 2),
            "total_vol_ge_20pct_n": t20,
            "total_vol_ge_20pct_pct": round(100.0 * t20 / n, 2),
            "squeezed_above_hyp_contig_ge_5pct_n": sq05,
            "squeezed_above_hyp_contig_ge_10pct_n": sq10,
            "median_max_contig_pct": round(100.0 * float(sub["max_contig"].median()), 2),
        }

    adeq_zero_keys = rdf.loc[(rdf["regime"] == "Already_Adequate") & (~rdf["any_layer"]), "visit_key"].tolist()
    return {
        "p": float(p),
        "v_B": float(v_B),
        "T_c": float(T_c),
        "O_c": float(O_c),
        "n_total_visits": int(len(rdf)),
        "n_boundary_tolerance_diffs": int(n_tol_diff),
        "already_adequate": _summarize(rdf[rdf["regime"] == "Already_Adequate"]),
        "already_adequate_zero_layer_visit_keys": adeq_zero_keys,
        "all_cold_hypoxic": _summarize(rdf[rdf["regime"].isin(hyp_states)]),
        "regime_I": _summarize(rdf[rdf["regime"] == "Regime_I_Mixable"]),
        "regime_II": _summarize(rdf[rdf["regime"] == "Regime_II_Inaccessible_Reversal"]),
        "regime_III": _summarize(rdf[rdf["regime"] == "Regime_III_Global_Deficit"]),
        "warm_no_refuge": _summarize(rdf[rdf["regime"] == "Warm_No_Refuge"]),
    }


def main():
    t0 = time.time()
    prof = pd.read_csv(os.path.join(PROC_DIR, "nla_profiles_clean.csv"))
    meta = pd.read_csv(os.path.join(PROC_DIR, "nla_visits_metadata.csv"))
    meta_idx = meta.set_index("visit_key")

    # Pre-group profiles into fast dict of numpy arrays
    grouped = {}
    for vk, grp in prof.groupby("visit_key", sort=False):
        grouped[vk] = (grp["depth_m"].values, grp["temp_c"].values, grp["do_mgl"].values)
    print(f"Loaded {len(grouped):,} clean profiles ({len(prof):,} depth observations).")

    # --- 1. CO-HEADLINE EVALUATION WITH FULL LP-vs-HULL EXACTNESS CHECK ---
    co_headline = {}
    for p_val, p_name in [(1.0, "paraboloid_p1.0"), (0.0, "cylindrical_p0.0"),
                          (0.5, "ellipsoid_p0.5"), (2.0, "conical_p2.0")]:
        verify = p_val in (1.0, 0.0)
        res_df, max_diff, ord_viol = evaluate_dataset_config(
            grouped, meta_idx, p=p_val, v_B=0.20, T_c=18.0, O_c=5.0, verify_lp=verify
        )
        assert ord_viol == 0, f"Ordering violation in {p_name}: {ord_viol}"
        if verify:
            assert max_diff < 1e-10, f"LP vs Hull mismatch in {p_name}: {max_diff}"
            print(f"[EXACTNESS PASS] {p_name}: max |O_loc_LP - O_loc_hull| = {max_diff:.2e} (< 1e-10), ordering violations = 0")

        merged = meta.merge(res_df, on="visit_key", how="inner")
        if p_val in (1.0, 0.0):
            merged.to_csv(os.path.join(RESULTS_DIR, f"nla_feasibility_{p_name}.csv"), index=False)

        summ = summarize_regimes(merged)
        hyp = merged[merged["regime"].isin([
            "Regime_I_Mixable", "Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"
        ])]
        nulls = benchmark_null_screeners(hyp)
        rep = analyze_repeat_lakes(merged)

        # Oxygen mass budgets across Regime II & III lakes with valid AREA_HA
        infeas = hyp[hyp["regime"].isin(["Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"])]
        infeas_v = infeas.dropna(subset=["M_O2_min_kg"])
        r2_v = hyp[hyp["regime"] == "Regime_II_Inaccessible_Reversal"].dropna(subset=["M_O2_min_kg"])
        r3_v = hyp[hyp["regime"] == "Regime_III_Global_Deficit"].dropna(subset=["M_O2_min_kg"])

        # Harmonized unique-lake latest-visit oxygen budget:
        # Select each unique lake's latest visit FIRST sorted deterministically by (cycle, visit_no),
        # matching Table 1's unique-lake latest-visit census, THEN sum M_{O2,min} over excluded latest visits with area.
        uniq_latest_all = merged.sort_values(["cycle", "visit_no", "visit_key"]).groupby("unique_id").tail(1)
        infeas_latest = uniq_latest_all[
            uniq_latest_all["regime"].isin(["Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"])
        ].dropna(subset=["M_O2_min_kg"])

        o2_budget = {
            "n_infeasible_visits_with_area": int(len(infeas_v)),
            "median_M_O2_min_kg_all_infeas": float(infeas_v["M_O2_min_kg"].median()),
            "iqr_M_O2_min_kg_all_infeas": [float(infeas_v["M_O2_min_kg"].quantile(0.25)),
                                           float(infeas_v["M_O2_min_kg"].quantile(0.75))],
            "median_M_O2_kgha_all_infeas": float(infeas_v["M_O2_min_kgha"].median()),
            "median_M_O2_min_kg_R2": float(r2_v["M_O2_min_kg"].median()) if len(r2_v) else np.nan,
            "median_M_O2_min_kg_R3": float(r3_v["M_O2_min_kg"].median()) if len(r3_v) else np.nan,
            "median_inaccessible_gap_mgl_R2": float(r2_v["inaccessible_gap_mgl"].median()) if len(r2_v) else np.nan,
            "median_Pi_O_R2": float(r2_v.loc[np.isfinite(r2_v["Pi_O"]), "Pi_O"].median()) if len(r2_v) else np.nan,
            "pct_R2_infinite_Pi_O": float(100.0 * np.isinf(r2_v["Pi_O"]).mean()) if len(r2_v) else np.nan,
            "unique_lake_budget_definition": (
                "Select each unique lake's latest visit first (sorted by cycle, visit_no), "
                "matching Table 1 latest-visit census, then sum M_O2,min across excluded latest visits with area."
            ),
            "sum_M_O2_min_tonnes_unique_infeas_lakes": float(infeas_latest["M_O2_min_kg"].sum() / 1000.0),
            "n_unique_infeas_lakes_with_area": int(len(infeas_latest)),
            "median_M_O2_min_kg_unique_latest_infeas": float(infeas_latest["M_O2_min_kg"].median()) if len(infeas_latest) else np.nan,
        }

        co_headline[p_name] = {
            "p": p_val,
            "max_lp_hull_diff": float(max_diff) if verify else None,
            "summary": summ,
            "null_benchmarks": nulls,
            "repeat_lakes": rep,
            "oxygen_budget": o2_budget,
        }

        print(f"\n--- {p_name} (T_c=18C, O_c=5 mg/L, v_B=20%) ---")
        print(f"  Hypoxic cold-water candidates: {summ['n_hypoxic_cold_candidates']:,} / {summ['n_total_visits']:,} "
              f"(Adequate: {summ['n_already_adequate']:,}, Warm/No-Refuge: {summ['n_warm_no_refuge']:,})")
        print(f"  Regime I  (Mixable)          : {summ['n_regime_I']:4d} ({summ['pct_regime_I_of_hyp']:5.1f}% | EPA-wgt: {summ['weighted_pct_regime_I']:5.1f}%)")
        print(f"  Regime II (Inacc. Reversal)  : {summ['n_regime_II']:4d} ({summ['pct_regime_II_of_hyp']:5.1f}% | EPA-wgt: {summ['weighted_pct_regime_II']:5.1f}%)")
        print(f"  Regime III (Global Deficit)  : {summ['n_regime_III']:4d} ({summ['pct_regime_III_of_hyp']:5.1f}% | EPA-wgt: {summ['weighted_pct_regime_III']:5.1f}%)")
        print(f"  Reversal rate among globally feasible (R2/(R1+R2)): {summ['pct_reversal_among_globally_feasible']:.1f}% (EPA-wgt: {summ['weighted_pct_reversal_among_glob']:.1f}%)")
        print(f"  Total locally impossible (R2+R3): {summ['pct_impossible_of_hyp']:.1f}%")
        print(f"  Repeat-lake persistence (infeasible -> infeasible next observed cycle): "
              f"{rep['persistence_infeasible_to_infeasible_pct']:.1f}% ({rep['k_infeasible_to_infeasible']}/{rep['n_transitions_from_infeasible']} pairs across {rep['n_unique_lakes_from_infeasible']} lakes; "
              f"cluster-boot 95% CI [{rep['persistence_infeasible_cluster_boot_ci95'][0]:.1f}%, {rep['persistence_infeasible_cluster_boot_ci95'][1]:.1f}%])")
        print(f"  Median M_O2,min: {o2_budget['median_M_O2_min_kg_all_infeas']:,.0f} kg ({o2_budget['median_M_O2_kgha_all_infeas']:.1f} kg/ha) | "
              f"Unique-lake sum: {o2_budget['sum_M_O2_min_tonnes_unique_infeas_lakes']:,.1f} tonnes O2 across {o2_budget['n_unique_infeas_lakes_with_area']} lakes")

    # --- 1b. VERTICAL INTERPOLATION SENSITIVITY (PIECEWISE-LINEAR 50-LAYER vs PIECEWISE-CONSTANT) ---
    print("\n=== RUNNING VERTICAL INTERPOLATION SENSITIVITY (50-LAYER PIECEWISE-LINEAR vs MIDPOINT CONSTANT) ===")
    interp_sens = {}
    for p_v, p_nm in [(1.0, "paraboloid_p1.0"), (0.0, "cylindrical_p0.0")]:
        base_df = pd.read_csv(os.path.join(RESULTS_DIR, f"nla_feasibility_{p_nm}.csv"))
        isens = run_vertical_interpolation_sensitivity(grouped, base_df, p=p_v, v_B=0.20, T_c=18.0, O_c=5.0, n_grid=50)
        interp_sens[p_nm] = isens
        print(f"  {p_nm}: 5-class agree={isens['exact_5class_agreement_all_visits_pct']:.1f}%, "
              f"binary agree (shared hyp n={isens['n_shared_hypoxic_candidates']})={isens['binary_mixable_vs_impossible_agreement_shared_hyp_pct']:.1f}%, "
              f"median |dO_loc|={isens['median_abs_diff_O_loc_mgl']:.3f} mg/L | "
              f"Linear: n_hyp={isens['linear_n_hyp']}, Imp={isens['linear_pct_impossible']:.1f}%, Rev/Glob={isens['linear_pct_rev_of_glob']:.1f}%")

    # --- 2. DETAILED BREAKDOWNS ON PRIMARY PARABOLOID (p=1.0) ---
    df_p1 = pd.read_csv(os.path.join(RESULTS_DIR, "nla_feasibility_paraboloid_p1.0.csv"))
    hyp_p1 = df_p1[df_p1["regime"].isin([
        "Regime_I_Mixable", "Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"
    ])].copy()

    def group_breakdown(df_sub, col):
        out = {}
        for k, grp in df_sub.dropna(subset=[col]).groupby(col):
            n = len(grp)
            r1 = int((grp["regime"] == "Regime_I_Mixable").sum())
            r2 = int((grp["regime"] == "Regime_II_Inaccessible_Reversal").sum())
            r3 = int((grp["regime"] == "Regime_III_Global_Deficit").sum())
            out[str(k)] = {
                "n_hyp": int(n), "n_R1": r1, "n_R2": r2, "n_R3": r3,
                "pct_R1": float(100.0 * r1 / n),
                "pct_R2": float(100.0 * r2 / n),
                "pct_R3": float(100.0 * r3 / n),
                "pct_impossible": float(100.0 * (r2 + r3) / n),
                "pct_rev_of_glob": float(100.0 * r2 / max(r1 + r2, 1)),
            }
        return out

    hyp_p1["depth_bin"] = pd.cut(hyp_p1["profile_max_depth_m"], bins=[0, 5, 10, 20, 400],
                                 labels=["<5 m", "5-10 m", "10-20 m", ">20 m"])
    hyp_p1["dt_bin"] = pd.cut(hyp_p1["delta_t"], bins=[-5, 4, 8, 12, 40],
                              labels=["<4 C", "4-8 C", "8-12 C", ">12 C"])

    breakdowns_p1 = {
        "by_ecoregion": group_breakdown(hyp_p1, "ag_eco9"),
        "by_cycle": group_breakdown(hyp_p1, "cycle"),
        "by_trophic_state": group_breakdown(hyp_p1, "trophic_state"),
        "by_lake_origin": group_breakdown(hyp_p1, "lake_origin_std"),
        "by_depth_bin": group_breakdown(hyp_p1, "depth_bin"),
        "by_delta_t_bin": group_breakdown(hyp_p1, "dt_bin"),
    }

    # Kruskal-Wallis & Chi-square hypothesis tests across regimes (depth, delta_T, PTL, CHLA, trophic)
    stat_tests = {}
    for var in ["profile_max_depth_m", "delta_t", "ptl_ugl", "chla_ugl", "area_ha"]:
        groups = [
            hyp_p1.loc[hyp_p1["regime"] == reg, var].dropna().values
            for reg in ["Regime_I_Mixable", "Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"]
        ]
        kw_h, kw_p = stats.kruskal(*groups)
        stat_tests[var] = {
            "median_R1": float(np.median(groups[0])),
            "median_R2": float(np.median(groups[1])),
            "median_R3": float(np.median(groups[2])),
            "kruskal_H": float(kw_h), "kruskal_p": float(kw_p),
        }

    # Natural vs Man-Made Reservoir chi-square test on Regime II/III prevalence
    orig_sub = hyp_p1[hyp_p1["lake_origin_std"].isin(["NATURAL", "MAN_MADE"])]
    ct_orig = pd.crosstab(orig_sub["lake_origin_std"], orig_sub["regime"])
    chi2_o, p_o, _, _ = stats.chi2_contingency(ct_orig)
    stat_tests["origin_chi2"] = {"chi2": float(chi2_o), "p": float(p_o)}

    # --- 3. FULL 48-CELL ECOLOGICAL GUILD x VOLUME x HYPSOGRAPHY SENSITIVITY GRID ---
    print("\n=== RUNNING 48-CELL GUILD x v_B x HYPSOGRAPHY SENSITIVITY GRID ===")
    guilds = [
        ("Lake Trout (15C, 6 mg/L)", 15.0, 6.0),
        ("Cold Salmonids (18C, 5 mg/L)", 18.0, 5.0),
        ("Cisco/Tullibee (20C, 3 mg/L)", 20.0, 3.0),
        ("Cool-Water Fish (22C, 5 mg/L)", 22.0, 5.0),
    ]
    v_Bs = [0.10, 0.20, 0.30]
    ps = [0.0, 0.5, 1.0, 2.0]

    grid_rows = []
    for p_v in ps:
        for v_B_v in v_Bs:
            # Precompute volume discretization & vertices ONCE per (p, v_B) across all 4 guilds!
            layer_cache = {}
            for vk, (z, T, O) in grouped.items():
                built = build_volume_layers(z, T, O, p=p_v, v_B=v_B_v)
                if built is None:
                    continue
                dv, Tb, Ob, V, m_idx = built
                pts_T, pts_O = get_local_polytope_vertices(dv, Tb, Ob, V, m_idx, v_B_v)
                T_B0 = float(np.sum(dv[:m_idx + 1] * Tb[:m_idx + 1]) / v_B_v)
                O_B0 = float(np.sum(dv[:m_idx + 1] * Ob[:m_idx + 1]) / v_B_v)
                layer_cache[vk] = (dv, Tb, Ob, pts_T, pts_O, T_B0, O_B0)

            for g_name, tc_v, oc_v in guilds:
                n_hyp = n_r1 = n_r2 = n_r3 = n_adeq = n_warm = 0
                for vk, (dv, Tb, Ob, pts_T, pts_O, T_B0, O_B0) in layer_cache.items():
                    if T_B0 > tc_v + 1e-9:
                        n_warm += 1
                        continue
                    if O_B0 >= oc_v - 1e-9:
                        n_adeq += 1
                        continue
                    n_hyp += 1
                    o_loc = _upper_hull_eval(pts_T, pts_O, tc_v)
                    if np.isfinite(o_loc) and o_loc >= oc_v - 1e-9:
                        n_r1 += 1
                    else:
                        o_glob = solve_global_bound_lp(dv, Tb, Ob, v_B_v, tc_v)
                        if np.isfinite(o_glob) and o_glob >= oc_v - 1e-9:
                            n_r2 += 1
                        else:
                            n_r3 += 1
                grid_rows.append({
                    "p": p_v, "v_B": v_B_v, "guild": g_name, "T_c": tc_v, "O_c": oc_v,
                    "n_hyp": n_hyp, "n_adeq": n_adeq, "n_warm": n_warm,
                    "n_R1": n_r1, "n_R2": n_r2, "n_R3": n_r3,
                    "pct_R1": float(100.0 * n_r1 / max(n_hyp, 1)),
                    "pct_R2": float(100.0 * n_r2 / max(n_hyp, 1)),
                    "pct_R3": float(100.0 * n_r3 / max(n_hyp, 1)),
                    "pct_impossible": float(100.0 * (n_r2 + n_r3) / max(n_hyp, 1)),
                    "pct_rev_of_glob": float(100.0 * n_r2 / max(n_r1 + n_r2, 1)),
                })

    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(os.path.join(RESULTS_DIR, "sensitivity_grid_48cells.csv"), index=False)
    print(grid_df[grid_df["v_B"] == 0.20][["p", "guild", "n_hyp", "pct_R1", "pct_R2", "pct_R3", "pct_rev_of_glob"]].to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    # --- 4. SELECT 3 EMBLEMATIC REAL NLA LAKES FOR FIGURE 1 & FIGURE 4 ---
    # Prefer NLA 2022 rich profiles (>= 12 depths, depth >= 10 m, clean stratified curves)
    cand_22 = hyp_p1[(hyp_p1["cycle"] == 2022) & (hyp_p1["n_depths"] >= 12) & (hyp_p1["profile_max_depth_m"] >= 10.0)].copy()
    # Emblematic Regime I: clearly mixable (O_loc >= 6.0, O_B0 < 2.5, T_surf > 21)
    r1_c = cand_22[(cand_22["regime"] == "Regime_I_Mixable") & (cand_22["O_loc"] >= 5.8) & (cand_22["O_B0"] <= 2.5) & (cand_22["t_surf"] >= 20.0)]
    ex_r1 = r1_c.sort_values("n_depths", ascending=False).iloc[0] if len(r1_c) else hyp_p1[hyp_p1["regime"] == "Regime_I_Mixable"].sort_values("n_depths", ascending=False).iloc[0]

    # Emblematic Regime II (Inaccessible Oxygen Reversal): large gap O_glob - O_loc, O_glob >= 6.0, O_loc <= 3.5, O_B0 <= 2.0, T_B0 <= 14
    r2_c = cand_22[(cand_22["regime"] == "Regime_II_Inaccessible_Reversal") & (cand_22["O_glob"] >= 5.8) & (cand_22["O_loc"] <= 3.8) & (cand_22["O_B0"] <= 2.0) & (cand_22["T_B0"] <= 14.0)]
    if len(r2_c) == 0:
        r2_c = hyp_p1[(hyp_p1["regime"] == "Regime_II_Inaccessible_Reversal") & (hyp_p1["n_depths"] >= 12) & (hyp_p1["O_glob"] >= 5.8) & (hyp_p1["O_loc"] <= 4.0)]
    ex_r2 = r2_c.sort_values("inaccessible_gap_mgl", ascending=False).iloc[0]

    # Emblematic Regime III (Global Deficit): O_glob <= 4.0, O_B0 <= 1.5, T_B0 <= 14
    r3_c = cand_22[(cand_22["regime"] == "Regime_III_Global_Deficit") & (cand_22["O_glob"] <= 4.0) & (cand_22["O_B0"] <= 1.5) & (cand_22["T_B0"] <= 15.0)]
    ex_r3 = r3_c.sort_values("n_depths", ascending=False).iloc[0] if len(r3_c) else hyp_p1[hyp_p1["regime"] == "Regime_III_Global_Deficit"].sort_values("n_depths", ascending=False).iloc[0]

    emblematic = {}
    for label, row in [("Regime_I", ex_r1), ("Regime_II", ex_r2), ("Regime_III", ex_r3)]:
        emblematic[label] = {
            "visit_key": str(row["visit_key"]),
            "site_id": str(row["site_id"]),
            "cycle": int(row["cycle"]),
            "state": str(row["state"]),
            "ag_eco9": str(row["ag_eco9"]),
            "max_depth_m": float(row["profile_max_depth_m"]),
            "n_depths": int(row["n_depths"]),
            "area_ha": float(row["area_ha"]) if pd.notna(row["area_ha"]) else None,
            "T_B0": float(row["T_B0"]), "O_B0": float(row["O_B0"]),
            "O_loc": float(row["O_loc"]), "O_glob": float(row["O_glob"]),
            "inaccessible_gap_mgl": float(row["inaccessible_gap_mgl"]),
            "Pi_O": float(row["Pi_O"]) if np.isfinite(row["Pi_O"]) else "inf",
            "M_O2_min_kg": float(row["M_O2_min_kg"]) if pd.notna(row["M_O2_min_kg"]) else None,
        }
    print("\n=== 3 EMBLEMATIC REAL NLA LAKES ===")
    for k, v in emblematic.items():
        print(f"  {k:10s}: {v['visit_key']} ({v['state']}, {v['ag_eco9']}, z={v['max_depth_m']:.1f}m, n={v['n_depths']}): "
              f"T_B0={v['T_B0']:.1f}C, O_B0={v['O_B0']:.2f}, O_loc*={v['O_loc']:.2f}, O_glob*={v['O_glob']:.2f}, gap={v['inaccessible_gap_mgl']:.2f} mg/L")

    # --- 5. TARGETED DIAGNOSTIC CHECKS (R2 MECHANISM, GREY ZONE, CONTIGUOUS OXYTHERMAL HABITAT) ---
    print("\n=== DIAGNOSTIC CHECKS 1-3: R2 MECHANISM, ±0.5 GREY ZONE, CONTIGUOUS OXYTHERMAL HABITAT ===")
    df_p0 = pd.read_csv(os.path.join(RESULTS_DIR, "nla_feasibility_cylindrical_p0.0.csv"))
    r2_mech = {}
    grey_zone = {}
    contig_hab = {}
    for p_v, p_nm, df_cur in [(1.0, "paraboloid_p1.0", df_p1), (0.0, "cylindrical_p0.0", df_p0)]:
        r2_m = decompose_regime_II_mechanisms(grouped, df_cur, p=p_v, v_B=0.20, T_c=18.0, O_c=5.0)
        assert r2_m["max_lp_vs_full_hull_diff_r2_mgl"] < 1e-10, f"R2 O_loc*(inf) LP vs hull mismatch: {r2_m['max_lp_vs_full_hull_diff_r2_mgl']}"
        r2_mech[p_nm] = r2_m
        gz = evaluate_decision_gray_zone(df_cur, O_c=5.0, half_width=0.5)
        grey_zone[p_nm] = gz
        ch = check_contiguous_oxythermal_habitat(grouped, df_cur, p=p_v, v_B=0.20, T_c=18.0, O_c=5.0)
        contig_hab[p_nm] = ch

        print(f"\n[{p_nm}] Check 1 (R2 N={r2_m['n_regime_II']}): "
              f"IIa Dilution={r2_m['n_IIa_dilution_blocked']} ({r2_m['pct_IIa_of_R2']:.1f}% | wgt {r2_m['weighted_pct_IIa_of_R2']:.1f}% of R2, {r2_m['weighted_pct_IIa_of_hypoxic']:.1f}% of hyp), "
              f"IIb Thermal={r2_m['n_IIb_thermally_blocked']} ({r2_m['pct_IIb_of_R2']:.1f}% | wgt {r2_m['weighted_pct_IIb_of_R2']:.1f}% of R2, {r2_m['weighted_pct_IIb_of_hypoxic']:.1f}% of hyp) | "
              f"max|LP-hull|={r2_m['max_lp_vs_full_hull_diff_r2_mgl']:.2e}, max|LP-prefix|(R2)={r2_m['max_lp_vs_prefix_mean_diff_r2_mgl']:.2e}, all-3385 LP>prefix={r2_m['all_visits_lp_gt_prefix_count']}")
        print(f"[{p_nm}] Check 2 (±0.5 grey zone): "
              f"Hyp(n={gz['all_cold_hypoxic']['n']}): <4.5={gz['all_cold_hypoxic']['confidently_excluded_lt_4.5_n']} ({gz['all_cold_hypoxic']['confidently_excluded_lt_4.5_pct']:.1f}%), "
              f"[4.5,5.0)={gz['all_cold_hypoxic']['grey_zone_excluded_side_4.5_to_5.0_n']} ({gz['all_cold_hypoxic']['grey_zone_excluded_side_4.5_to_5.0_pct']:.1f}%), "
              f"[5.0,5.5]={gz['all_cold_hypoxic']['grey_zone_viable_side_5.0_to_5.5_n']} ({gz['all_cold_hypoxic']['grey_zone_viable_side_5.0_to_5.5_pct']:.1f}%), "
              f">5.5={gz['all_cold_hypoxic']['confidently_viable_gt_5.5_n']} ({gz['all_cold_hypoxic']['confidently_viable_gt_5.5_pct']:.1f}%) | "
              f"R2(n={gz['regime_II']['n']}): <4.5={gz['regime_II']['confidently_excluded_lt_4.5_n']} ({gz['regime_II']['confidently_excluded_lt_4.5_pct']:.1f}%), "
              f"[4.5,5.0)={gz['regime_II']['grey_zone_excluded_side_4.5_to_5.0_n']} ({gz['regime_II']['grey_zone_excluded_side_4.5_to_5.0_pct']:.1f}%)")
        aa = ch["already_adequate"]
        hh = ch["all_cold_hypoxic"]
        print(f"[{p_nm}] Check 3 (contiguous T<=18 & DO>=5): "
              f"Adequate(n={aa['n']}): any={aa['any_layer_n']} ({aa['any_layer_pct']:.1f}%), contig>=10%={aa['contig_ge_10pct_n']} ({aa['contig_ge_10pct_pct']:.1f}%), contig>=20%={aa['contig_ge_20pct_n']} ({aa['contig_ge_20pct_pct']:.1f}%) | "
              f"Hyp(n={hh['n']}): any={hh['any_layer_n']} ({hh['any_layer_pct']:.1f}%), contig>=5%={hh['contig_ge_5pct_n']} ({hh['contig_ge_5pct_pct']:.1f}%), contig>=10%={hh['contig_ge_10pct_n']} ({hh['contig_ge_10pct_pct']:.1f}%)")

    cb = r2_mech["paraboloid_p1.0"]["crescent_bay_WA10032"]
    print(f"\n  Crescent Bay WA-10032 (p=1.0): O_loc*(18)={cb['O_loc_Tc']:.4f}, O_loc*(inf)={cb['O_loc_inf']:.4f}, O_lake={cb['O_lake']:.4f}, O_glob*(18)={cb['O_glob_Tc']:.4f}, T_plateau={cb['T_plateau_C']:.2f} C, {cb['subregime']}")
    print("  Top 3 cleanest NLA 2022 Sub-regime IIb (p=1.0):")
    for rec in r2_mech["paraboloid_p1.0"]["nla2022_IIb_top3_cleanest"]:
        print(f"    {rec['visit_key']} ({rec['unique_id']}, {rec['state']}, z={rec['z_max_m']:.1f}m, n={rec['n_depths']}): "
              f"O_B0={rec['O_B0']:.2f}, O_loc*(18)={rec['O_loc_Tc']:.2f}, O_loc*(inf)={rec['O_loc_inf']:.2f}, O_glob*(18)={rec['O_glob_Tc']:.2f}, T_cross_5={rec['T_cross_Oc_C']:.2f} C")

    out = {
        "runtime_sec": round(time.time() - t0, 2),
        "co_headline": co_headline,
        "vertical_interpolation_sensitivity": interp_sens,
        "breakdowns_paraboloid_p1": breakdowns_p1,
        "statistical_tests_p1": stat_tests,
        "emblematic_lakes": emblematic,
        "sensitivity_grid_summary": {
            "n_cells": len(grid_df),
            "pct_R2_min": float(grid_df["pct_R2"].min()),
            "pct_R2_max": float(grid_df["pct_R2"].max()),
            "pct_rev_of_glob_min": float(grid_df["pct_rev_of_glob"].min()),
            "pct_rev_of_glob_max": float(grid_df["pct_rev_of_glob"].max()),
            "pct_impossible_min": float(grid_df["pct_impossible"].min()),
            "pct_impossible_max": float(grid_df["pct_impossible"].max()),
        },
        "regime_II_mechanism_decomposition": r2_mech,
        "decision_gray_zone_summary": grey_zone,
        "contiguous_oxythermal_habitat_check": contig_hab,
    }
    out_path = os.path.join(RESULTS_DIR, "feasibility_analysis_results.json")
    with open(out_path, "w") as f:
        json.dump(_sanitize_json(out), f, indent=2, allow_nan=False)
    print(f"\nSaved complete feasibility analysis -> {out_path} ({time.time()-t0:.1f}s)")

    # Update diagnostic blocks in results/verified_metrics.json if present
    master_path = os.path.join(RESULTS_DIR, "verified_metrics.json")
    if os.path.exists(master_path):
        with open(master_path) as f:
            master = json.load(f)
        master["regime_II_mechanism_decomposition"] = r2_mech
        master["decision_gray_zone_summary"] = grey_zone
        master["contiguous_oxythermal_habitat_check"] = contig_hab
        with open(master_path, "w") as f:
            json.dump(_sanitize_json(master), f, indent=2, allow_nan=False)
        print(f"Updated diagnostic blocks in master metrics -> {master_path}")


if __name__ == "__main__":
    main()
