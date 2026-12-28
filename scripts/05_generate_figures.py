#!/usr/bin/env python3
"""
05_generate_figures.py
Generates 6 publication-quality quantitative figures
(pure-vector SVG + PDF + 300-DPI PNG triplets) for:
  "When Oxygen Is Present but Inaccessible: Can Mixing Restore Cold-Water
   Refuges in Stratified Lakes?"

Graphical Abstract is generated separately by scripts/06_draw_graphical_abstract.py.
"""

import importlib.util
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
import geopandas as gpd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.gridspec import GridSpec
from matplotlib.path import Path as MplPath

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = BASE_DIR / "data" / "processed"
EXT_DIR = BASE_DIR / "data" / "external"
RESULTS_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "figures"
SCRIPTS_DIR = BASE_DIR / "scripts"
os.makedirs(FIG_DIR, exist_ok=True)

sys.path.insert(0, str(SCRIPTS_DIR))
_spec = importlib.util.spec_from_file_location("feas", SCRIPTS_DIR / "02_compute_mixing_bounds.py")
feas = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(feas)

# ==============================================================================
# UNIFIED FIGURE TYPOGRAPHY AND COLOR PALETTE
# (Harmonized with figures/graphical_abstract.png)
# ==============================================================================
C_INK      = "#1F2D3A"   # Deep Slate Ink (titles, spines, primary text)
C_MUTED    = "#5A6B7C"   # Muted Slate Gray (secondary text, subtitles)
C_GRID     = "#DCE3E9"   # Whisper gridlines & hairlines
C_MIST     = "#F1F4F7"   # Cool Mist background surface
C_LAND     = "#F2F4F7"   # Map land fill
C_BORDER   = "#C3CDD7"   # State border stroke
C_COAST    = "#8A99A8"   # Coastline stroke
C_SAND     = "#E4DCC9"   # Warm Sand neutral context
C_SAND_LT  = "#F5F1E8"   # Soft Warm Sand tint
C_OCHRE    = "#C4913B"   # Muted Editorial Ochre (weighted / secondary highlight)
C_OCHRE_DK = "#8C631E"   # Deep Ochre text

# Semantic Regime Colors
C_R1       = "#3B7A9E"   # Steel Cerulean: Regime I (Not Locally Excluded / Mixable)
C_R1_LT    = "#DCEBF3"
C_R1_DK    = "#24536E"

C_R2       = "#C85A32"   # Terracotta / Burnt Sienna: Regime II (Inaccessible Reversal)
C_R2_LT    = "#F8E1D7"
C_R2_DK    = "#933A1A"

C_R3       = "#6E456E"   # Deep Plum / Aubergine: Regime III (Global Deficit)
C_R3_LT    = "#EAE0EA"
C_R3_DK    = "#4B2B4B"

C_ADEQ     = "#2A8C7C"   # Botanical Teal: Adequate Refuge / Target Zone
C_ADEQ_LT  = "#D7EFEA"
C_ADEQ_DK  = "#1B5E53"

C_WARM     = "#B8B0A0"   # Warm Stone Gray: Warm (No Cold Refuge)
C_WARM_LT  = "#ECE8DF"

# Custom Perceptual Editorial Colormaps (NO neon viridis, NO harsh YlOrRd)
CMAP_DEPTH = LinearSegmentedColormap.from_list(
    "editorial_depth",
    ["#B8DCE2", "#5D9AB4", "#316484", "#1B3447"],
)
CMAP_REV = LinearSegmentedColormap.from_list(
    "editorial_reversal",
    ["#F6F1E9", "#EBD0B9", "#D88961", "#C15530", "#823118"],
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
    "legend.fontsize": 7.6,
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


# ==============================================================================
# SHARED EDITORIAL HELPERS
# ==============================================================================

def style_axis(ax, grid_axis=None):
    """Apply restrained editorial spines and whisper grid."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(C_INK)
        ax.spines[sp].set_linewidth(0.8)
    ax.tick_params(colors=C_INK, width=0.75, length=3.2)
    if grid_axis is not None:
        ax.grid(True, axis=grid_axis, color=C_GRID, linewidth=0.65, linestyle="-", zorder=0)
        ax.set_axisbelow(True)


def panel_header(ax, tag, title, subtitle=None, y_title=1.075, y_sub=1.018, x=0.0):
    """Render bold panel tag + crisp takeaway title + optional muted subtitle."""
    ax.text(x, y_title, f"{tag}  {title}", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=9.8, fontweight="bold", color=C_INK,
            clip_on=False)
    if subtitle:
        ax.text(x, y_sub, subtitle, transform=ax.transAxes,
                ha="left", va="bottom", fontsize=7.6, color=C_MUTED, clip_on=False)


def make_vector_colorbar(fig, ax, cmap, vmin, vmax, label="", pad=0.025, fraction=0.036,
                         shrink=0.70, invert=False, n_strips=128, ticks=None, horizontal=False):
    """Pure-vector colorbar using Rectangle patches (zero <image> raster tags in SVG)."""
    pos = ax.get_position()
    if horizontal:
        cb_w = pos.width * shrink
        cb_x0 = pos.x0 + 0.5 * (pos.width - cb_w)
        cb_h = pos.height * fraction
        cb_y0 = pos.y0 - pad * pos.height - cb_h
        cax = fig.add_axes([cb_x0, cb_y0, cb_w, cb_h])
        edges = np.linspace(vmin, vmax, n_strips + 1)
        dx = (vmax - vmin) / n_strips
        for k in range(n_strips):
            val = 0.5 * (edges[k] + edges[k + 1])
            t = (val - vmin) / (vmax - vmin)
            cax.add_patch(patches.Rectangle((edges[k], 0.0), dx * 1.15, 1.0,
                                            facecolor=cmap(t), edgecolor="none", lw=0))
        cax.set_xlim(vmax if invert else vmin, vmin if invert else vmax)
        cax.set_ylim(0.0, 1.0)
        cax.set_yticks([])
        cax.set_xlabel(label, fontsize=7.4, color=C_INK, fontweight="bold", labelpad=2.5)
        if ticks is not None:
            cax.set_xticks(ticks)
        cax.tick_params(axis="x", labelsize=7.0, colors=C_INK, length=2.5, width=0.65)
    else:
        cb_h = pos.height * shrink
        cb_y0 = pos.y0 + 0.5 * (pos.height - cb_h)
        cb_w = pos.width * fraction
        cb_x0 = pos.x1 + pad * pos.width
        cax = fig.add_axes([cb_x0, cb_y0, cb_w, cb_h])
        edges = np.linspace(vmin, vmax, n_strips + 1)
        dy = (vmax - vmin) / n_strips
        for k in range(n_strips):
            val = 0.5 * (edges[k] + edges[k + 1])
            t = (val - vmin) / (vmax - vmin)
            cax.add_patch(patches.Rectangle((0.0, edges[k]), 1.0, dy * 1.15,
                                            facecolor=cmap(t), edgecolor="none", lw=0))
        cax.set_xlim(0.0, 1.0)
        cax.set_ylim(vmax if invert else vmin, vmin if invert else vmax)
        cax.set_xticks([])
        cax.yaxis.tick_right()
        cax.yaxis.set_label_position("right")
        cax.set_ylabel(label, fontsize=7.5, color=C_INK, fontweight="bold", labelpad=4.0)
        if ticks is not None:
            cax.set_yticks(ticks)
        cax.tick_params(axis="y", labelsize=7.2, colors=C_INK, length=2.5, width=0.65)
    for sp in cax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.65)
        sp.set_edgecolor(C_MUTED)
    return cax


def bezier_ribbon(ax, x0, y0_bot, y0_top, x1, y1_bot, y1_top, color, alpha=0.65, ec="none", lw=0.0, z=2):
    """Draw a smooth cubic Bezier alluvial/Sankey flow ribbon (pure vector PathPatch)."""
    xm = 0.5 * (x0 + x1)
    verts = [
        (x0, y0_top),
        (xm, y0_top), (xm, y1_top), (x1, y1_top),
        (x1, y1_bot),
        (xm, y1_bot), (xm, y0_bot), (x0, y0_bot),
        (x0, y0_top),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    patch = patches.PathPatch(MplPath(verts, codes), facecolor=color, alpha=alpha,
                              edgecolor=ec, linewidth=lw, zorder=z)
    ax.add_patch(patch)


def draw_basin_icon(ax, p_exp, color_fill=C_R1_LT, color_refuge=C_R1, color_wall=C_INK):
    """Draw a clean geometric basin cross-section silhouette A(z) ~ (1-z)^p -> r(z) ~ (1-z)^(p/2)."""
    zn = np.linspace(0.0, 1.0, 90)
    r = np.power(np.clip(1.0 - zn, 0.0, 1.0), 0.5 * p_exp) if p_exp > 0 else np.ones_like(zn)
    # Bottom 20% volume fraction: (1 - z_B)^(p+1) = 0.20
    z_B = 1.0 - 0.20 ** (1.0 / (p_exp + 1.0))

    # Earth exterior shell
    ax.add_patch(patches.Rectangle((-1.14, 0.0), 2.28, 1.07, facecolor="#E8ECEF", edgecolor="none", zorder=0))
    # Basin interior water
    x_poly = np.concatenate([-r, r[::-1]])
    y_poly = np.concatenate([zn, zn[::-1]])
    ax.fill(x_poly, y_poly, facecolor=color_fill, edgecolor="none", zorder=1)
    # Bottom 20% refuge tint
    mb = zn >= z_B
    xb = np.concatenate([-r[mb], r[mb][::-1]])
    yb = np.concatenate([zn[mb], zn[mb][::-1]])
    ax.fill(xb, yb, facecolor=color_refuge, alpha=0.45, edgecolor="none", zorder=2)
    # Interface line at z_B
    rb = np.interp(z_B, zn, r)
    ax.plot([-rb, rb], [z_B, z_B], color=C_INK, lw=0.75, ls="--", zorder=3)
    # Basin walls & water surface
    ax.plot([-1.0, 1.0], [0.0, 0.0], color=C_R1_DK, lw=1.0, zorder=4)
    ax.plot(-r, zn, color=color_wall, lw=1.25, zorder=4)
    ax.plot(r, zn, color=color_wall, lw=1.25, zorder=4)
    ax.plot([-r[-1], r[-1]], [1.0, 1.0], color=color_wall, lw=1.25, zorder=4)
    ax.set_xlim(-1.20, 1.20)
    ax.set_ylim(1.12, -0.06)
    ax.axis("off")


def save_fig(fig, name, dpi=300):
    png_path = os.path.join(FIG_DIR, f"{name}.png")
    svg_path = os.path.join(FIG_DIR, f"{name}.svg")
    pdf_path = os.path.join(FIG_DIR, f"{name}.pdf")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"  [SAVED] {name}.png, .svg & .pdf")


# ==============================================================================
# FIGURE 1: T-O PHASE ENVELOPE + BATHYMETRIC CROSS-SECTION BASIN PROFILES
# ==============================================================================

def make_fig1(prof, metrics):
    emb = metrics["emblematic_lakes"]
    fig = plt.figure(figsize=(14.4, 6.45))
    gs = GridSpec(1, 2, width_ratios=[1.22, 1.42], wspace=0.25, left=0.055, right=0.975, top=0.84, bottom=0.115)

    # --- Panel (a): (T, O) Phase Envelope for Crescent Bay (WA-10032) ---
    ax = fig.add_subplot(gs[0, 0])
    style_axis(ax)
    ax.grid(True, color=C_GRID, linewidth=0.6, linestyle="-", zorder=0)

    vk_r2 = emb["Regime_II"]["visit_key"]
    g2 = prof[prof["visit_key"] == vk_r2].sort_values("depth_m")
    z2, T2, O2 = g2["depth_m"].values, g2["temp_c"].values, g2["do_mgl"].values
    dv, Tb, Ob, V, m_idx = feas.build_volume_layers(z2, T2, O2, p=1.0, v_B=0.20)
    T_B0 = float(np.sum(dv[:m_idx + 1] * Tb[:m_idx + 1]) / 0.20)
    O_B0 = float(np.sum(dv[:m_idx + 1] * Ob[:m_idx + 1]) / 0.20)

    pts_T, pts_O = feas.get_local_polytope_vertices(dv, Tb, Ob, V, m_idx, 0.20)
    T_grid = np.linspace(max(T_B0, np.min(Tb)), np.max(Tb), 160)
    O_loc_curve = np.array([feas._upper_hull_eval(pts_T, pts_O, tc) for tc in T_grid])
    O_glob_curve = np.array([feas.solve_global_bound_lp(dv, Tb, Ob, 0.20, tc) for tc in T_grid])

    # Secondary Sub-regime IIb example: NLA 2022 WA-10015 (thermally blocked)
    r2_decomp = metrics["regime_II_mechanism_decomposition"]["paraboloid_p1.0"]
    iib_candidates = [r for r in r2_decomp["nla2022_IIb_top3_cleanest"] if "WA-10015" in r["visit_key"]]
    iib_meta = iib_candidates[0]
    vk_iib = iib_meta["visit_key"]
    giib = prof[prof["visit_key"] == vk_iib].sort_values("depth_m")
    ziib, Tiib, Oiib = giib["depth_m"].values, giib["temp_c"].values, giib["do_mgl"].values
    dv_b, Tb_b, Ob_b, V_b, m_idx_b = feas.build_volume_layers(ziib, Tiib, Oiib, p=1.0, v_B=0.20)
    T_B0_b = float(np.sum(dv_b[:m_idx_b + 1] * Tb_b[:m_idx_b + 1]) / 0.20)
    pts_Tb, pts_Ob = feas.get_local_polytope_vertices(dv_b, Tb_b, Ob_b, V_b, m_idx_b, 0.20)
    T_grid_b = np.linspace(max(T_B0_b, np.min(Tb_b)), np.max(Tb_b), 140)
    O_loc_curve_b = np.array([feas._upper_hull_eval(pts_Tb, pts_Ob, tc) for tc in T_grid_b])

    # Cold-Water Refuge Target Zone
    ax.add_patch(patches.Rectangle(
        (2.4, 5.0), 15.6, 7.1, facecolor=C_ADEQ_LT, edgecolor=C_ADEQ,
        linewidth=1.1, linestyle="--", alpha=0.62, zorder=1
    ))
    ax.text(3.2, 11.6, "Cold-water refuge target", fontsize=8.0,
            color=C_ADEQ_DK, fontweight="bold", va="top")
    ax.text(3.2, 10.9, "$T \\leq 18^\\circ$C  ·  DO $\\geq 5$ mg L$^{-1}$",
            fontsize=7.3, color=C_ADEQ_DK, va="top")

    # Inaccessible Oxygen Gap shading
    m_inacc = (T_grid <= 18.0) & np.isfinite(O_loc_curve) & np.isfinite(O_glob_curve)
    ax.fill_between(T_grid[m_inacc], O_loc_curve[m_inacc], O_glob_curve[m_inacc],
                    color=C_R2, alpha=0.17, edgecolor="none", zorder=2)

    # Observed profile line + depth-colored points
    ax.plot(T2, O2, color="#8A99A8", lw=1.0, ls=":", zorder=3, alpha=0.85)
    ax.scatter(T2, O2, c=z2, cmap=CMAP_DEPTH, vmin=float(np.min(z2)), vmax=float(np.max(z2)),
               s=32, edgecolor="white", linewidth=0.55, zorder=4)

    # Envelopes: Crescent Bay (IIa) + secondary WA-10015 (IIb)
    ax.plot(T_grid, O_glob_curve, color=C_INK, lw=1.9, ls="--", zorder=5)
    ax.plot(T_grid_b, O_loc_curve_b, color=C_OCHRE, lw=2.05, ls=(0, (4.2, 2.0)), zorder=5.4)
    ax.plot(T_grid, O_loc_curve, color=C_R2, lw=2.6, zorder=6)

    # Threshold guidelines
    ax.axvline(18.0, color=C_MUTED, lw=0.85, ls="-.", alpha=0.65, zorder=1)
    ax.axhline(5.0, color=C_ADEQ, lw=0.85, ls="-.", alpha=0.70, zorder=1)

    # Direct on-curve labels (minimal legend clutter!)
    ax.text(9.6, 8.70, "$O_{\\mathrm{glob}}^*(T)$  global blend", fontsize=7.6, fontweight="bold",
            color=C_INK, va="bottom", ha="center",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.84), zorder=7)
    ax.text(13.65, 3.08, "$O_{\\mathrm{loc}}^*(T)$  WA-10032", fontsize=6.9, fontweight="bold",
            color=C_R2_DK, va="top", ha="center",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.88), zorder=7)
    ax.text(14.5, 4.35, "Inaccessible\noxygen region", fontsize=6.9, style="italic",
            fontweight="bold", color=C_R2_DK, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.15", fc=C_R2_LT, ec="none", alpha=0.84), zorder=7)

    # Sub-regime IIa dilution plateau annotation at T_plateau = 10.85 C
    t_plat = float(r2_decomp["crescent_bay_WA10032"]["T_plateau_C"])
    o_loc_18 = emb["Regime_II"]["O_loc"]
    o_glob_18 = emb["Regime_II"]["O_glob"]
    pct_iia = float(r2_decomp["pct_IIa_of_R2"])
    pct_iib = float(r2_decomp["pct_IIb_of_R2"])
    t_cross_b = float(iib_meta["T_cross_Oc_C"])
    o_loc_b_18 = float(iib_meta["O_loc_Tc"])

    ax.scatter([t_plat], [o_loc_18], color=C_R2_DK, s=38, marker="o", edgecolor="white", lw=0.8, zorder=8)
    ax.annotate(f"Dilution plateau at {t_plat:.2f} °C\n(IIa · {pct_iia:.1f}% of R II)",
                xy=(t_plat, o_loc_18), xytext=(9.9, 1.62),
                fontsize=6.2, fontweight="bold", color=C_R2_DK, ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color=C_MUTED, lw=0.85, shrinkB=4),
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_R2, lw=0.65, alpha=0.95), zorder=9)

    # Sub-regime IIb thermal cutoff markers & inline annotation (WA-10015)
    ax.scatter([18.0], [o_loc_b_18], color=C_OCHRE, s=34, marker="o", edgecolor="white", lw=0.75, zorder=8.2)
    ax.scatter([t_cross_b], [5.0], color=C_OCHRE, s=50, marker="D", edgecolor="white", lw=0.85, zorder=8.5)
    ax.annotate(f"Thermal cutoff: WA-10015\ncrosses 5 at {t_cross_b:.1f} °C (IIb · {pct_iib:.1f}%)",
                xy=(t_cross_b, 5.0), xytext=(23.6, 3.85),
                fontsize=6.2, fontweight="bold", color=C_OCHRE_DK, ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color=C_MUTED, lw=0.85, shrinkB=4.5),
                bbox=dict(boxstyle="round,pad=0.20", fc="#FCF8F0", ec=C_OCHRE, lw=0.75, alpha=0.95), zorder=9)

    # Key markers at T_c = 18 C & initial refuge (lifted into clean upper-left pocket!)
    ax.scatter([T_B0], [O_B0], color=C_INK, s=66, marker="s", edgecolor="white", lw=0.9, zorder=8)
    ax.annotate(f"Initial refuge\n({T_B0:.1f}°C, {O_B0:.1f} mg L$^{{-1}}$)",
                xy=(T_B0, O_B0), xytext=(4.85, 2.85),
                fontsize=6.4, color=C_INK, fontweight="bold", ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color=C_INK, lw=0.85, shrinkB=4.5),
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_GRID, lw=0.7, alpha=0.95), zorder=9)

    ax.scatter([18.0], [o_loc_18], color=C_R2, s=78, edgecolor="white", lw=1.1, zorder=9)
    ax.scatter([18.0], [o_glob_18], color=C_INK, s=72, edgecolor="white", lw=1.1, zorder=9)

    # Vertical dimension arrow for ΔO = 5.13 mg/L (box shifted clear above WA-10015 plateau!)
    ax.annotate("", xy=(18.0, o_glob_18 - 0.12), xytext=(18.0, o_loc_18 + 0.12),
                arrowprops=dict(arrowstyle="<->", color=C_R2, lw=2.1), zorder=10)
    ax.plot([18.0, 18.75], [o_glob_18, o_glob_18], color=C_INK, lw=0.65, alpha=0.6)
    ax.plot([18.0, 18.75], [o_loc_18, o_loc_18], color=C_R2, lw=0.65, alpha=0.6)
    ax.text(19.05, 7.62,
            f"Inaccessible gap (IIa)\n$\\Delta O = {o_glob_18 - o_loc_18:.2f}$ mg L$^{{-1}}$\n"
            f"$O_{{\\mathrm{{glob}}}}^* = {o_glob_18:.2f}$ · $O_{{\\mathrm{{loc}}}}^* = {o_loc_18:.2f}$",
            fontsize=6.8, fontweight="bold", color=C_R2_DK, va="center", ha="left",
            bbox=dict(boxstyle="round,pad=0.26", fc=C_R2_LT, ec=C_R2, alpha=0.94, lw=0.8), zorder=10)

    # Clean key for observed points + IIb secondary curve
    h_obs = [
        plt.Line2D([0], [0], marker="o", color="#8A99A8", ls=":", lw=1.0, ms=5.0,
                   mfc="#5D9AB4", mec="white", label="Observed layers $z_i$ (WA-10032)"),
        plt.Line2D([0], [0], color=C_OCHRE, lw=2.0, ls=(0, (4.2, 2.0)),
                   label="$O_{\\mathrm{loc}}^*(T)$ WA-10015 (IIb)"),
    ]
    ax.legend(handles=h_obs, loc="lower right", fontsize=6.6, frameon=True,
              facecolor="white", edgecolor=C_GRID, framealpha=0.94, handlelength=2.1)

    ax.set_xlim(2.4, 27.8)
    ax.set_ylim(-0.45, 12.1)
    ax.set_xlabel("Temperature $T$ ($^\\circ$C)")
    ax.set_ylabel("Dissolved Oxygen $O$ (mg L$^{-1}$)")
    panel_header(ax, "(a)", "Phase envelope reveals both Regime II exclusion mechanisms",
                 "WA-10032 (IIa dilution-blocked, 42.1 m) & WA-10015 (IIb thermally blocked, 9.7 m) · $p = 1$, $v_B = 20\\%$",
                 y_title=1.065, y_sub=1.018)

    fig.canvas.draw()
    make_vector_colorbar(fig, ax, CMAP_DEPTH, float(np.min(z2)), float(np.max(z2)),
                         label="Depth (m)", pad=0.022, fraction=0.036, shrink=0.66, invert=True,
                         ticks=[0, 10, 20, 30, 40])

    # --- Panels (b)-(d): Bathymetric Basin Cross-Section Profiles + Ceiling Mini-Bars ---
    gs_right = gs[0, 1].subgridspec(2, 3, height_ratios=[4.25, 0.92], wspace=0.24, hspace=0.40)
    specs = [
        ("Regime_I",   "Regime I · Not Excluded",      "NV · NES22-10190",     C_R1, C_R1_LT, C_R1_DK, "(b)"),
        ("Regime_II",  "Regime II · Inaccessible Trap","WA · Crescent Bay",    C_R2, C_R2_LT, C_R2_DK, "(c)"),
        ("Regime_III", "Regime III · Global Deficit",  "TN · NES22-10014",     C_R3, C_R3_LT, C_R3_DK, "(d)"),
    ]

    for i, (rkey, badge_lbl, site_lbl, col, col_lt, col_dk, tag) in enumerate(specs):
        axp = fig.add_subplot(gs_right[0, i])
        vk = emb[rkey]["visit_key"]
        gp = prof[prof["visit_key"] == vk].sort_values("depth_m")
        zp, Tp, Op = gp["depth_m"].values, gp["temp_c"].values, gp["do_mgl"].values
        zmax = float(zp[-1])
        z_B = zmax * (1.0 - np.sqrt(0.20))

        # --- Soft Paraboloidal Basin Silhouette behind vertical profile ---
        # Draw in axes-x [0,1] mapped onto data-x [-0.5, 12.2] so basin narrows naturally with depth!
        x_lo, x_hi = -0.35, 12.35
        x_mid = 0.5 * (x_lo + x_hi)
        half_w = 0.48 * (x_hi - x_lo)
        zf = np.linspace(0.0, zmax, 120)
        rf = half_w * np.sqrt(np.clip(1.0 - zf / zmax, 0.0, 1.0))

        # Basin surrounding earth fill (soft warm-mist outside walls)
        axp.add_patch(patches.Rectangle((x_lo, 0.0), x_hi - x_lo, zmax * 1.04,
                                        facecolor="#EDF0F3", edgecolor="none", zorder=0))
        # Basin water interior
        axp.fill(np.concatenate([x_mid - rf, (x_mid + rf)[::-1]]),
                 np.concatenate([zf, zf[::-1]]),
                 facecolor="#FAFBFD", edgecolor="none", zorder=0.5)
        # Bottom-20% cold refuge band clipped inside basin silhouette
        mb = zf >= z_B
        axp.fill(np.concatenate([x_mid - rf[mb], (x_mid + rf[mb])[::-1]]),
                 np.concatenate([zf[mb], zf[mb][::-1]]),
                 facecolor=C_ADEQ_LT, alpha=0.72, edgecolor="none", zorder=0.8)
        # Basin walls & refuge interface line
        rb = half_w * np.sqrt(0.20)
        axp.plot([x_mid - rb, x_mid + rb], [z_B, z_B], color=C_MUTED, lw=0.85, ls="--", zorder=1.0)
        axp.plot(x_mid - rf, zf, color="#9AA8B5", lw=1.05, zorder=1.1)
        axp.plot(x_mid + rf, zf, color="#9AA8B5", lw=1.05, zorder=1.1)
        axp.plot([x_mid - rf[-1], x_mid + rf[-1]], [zmax, zmax], color="#9AA8B5", lw=1.05, zorder=1.1)

        # Label refuge band subtly with clean pill backing (clear of dashed temp curve)
        axp.text(x_mid, zmax * 0.90, "Bottom 20% vol.", fontsize=6.2, color=C_ADEQ_DK,
                 ha="center", va="center", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.14", fc=C_ADEQ_LT, ec="none", alpha=0.88), zorder=4.5)

        # DO profile (area fill to zero + crisp solid curve + dots)
        axp.fill_betweenx(zp, 0.0, Op, color=col, alpha=0.16, zorder=2.2)
        axp.plot(Op, zp, color=col, lw=2.3, zorder=3.5)
        axp.scatter(Op, zp, color=col, s=13, edgecolor="white", lw=0.35, zorder=3.8)
        axp.axvline(5.0, color=C_ADEQ, lw=0.9, ls=":", alpha=0.85, zorder=1.6)

        axp.set_xlim(x_lo, x_hi)
        axp.set_ylim(zmax * 1.04, -zmax * 0.025)
        axp.set_xticks([0, 3, 6, 9, 12])
        axp.set_xlabel("DO (mg L$^{-1}$)", color=col_dk, fontsize=8.0, labelpad=3)
        axp.tick_params(axis="x", colors=col_dk, labelsize=7.5)
        axp.tick_params(axis="y", labelsize=7.6)
        axp.spines["top"].set_visible(False)
        axp.spines["right"].set_visible(False)
        axp.spines["left"].set_color(C_INK)
        axp.spines["bottom"].set_color(col_dk)
        if i == 0:
            axp.set_ylabel("Depth $z$ (m)")
            axp.text(0.03, 0.02, "Basin shape\n($p = 1$)", transform=axp.transAxes,
                     fontsize=5.7, color=C_MUTED, va="bottom", ha="left", style="italic",
                     bbox=dict(boxstyle="round,pad=0.12", fc="#EDF0F3", ec="none", alpha=0.90), zorder=4.5)

        # Twin top axis: Temperature (dashed dark slate)
        axt = axp.twiny()
        axt.spines["top"].set_visible(True)
        axt.spines["top"].set_color(C_INK)
        axt.spines["top"].set_linewidth(0.75)
        axt.spines["right"].set_visible(False)
        axt.spines["left"].set_visible(False)
        axt.spines["bottom"].set_visible(False)
        axt.plot(Tp, zp, color=C_INK, lw=1.65, ls="--", zorder=3.2)
        axt.axvline(18.0, color=C_MUTED, lw=0.75, ls="-.", alpha=0.55, zorder=1.4)
        axt.set_xlim(2.0, 30.0)
        axt.set_xticks([5, 15, 25])
        axt.set_xlabel("Temp ($^\\circ$C)", color=C_INK, fontsize=7.6, labelpad=2.5)
        axt.tick_params(axis="x", colors=C_INK, labelsize=7.2, length=2.8)

        # Crisp top-of-panel colored pill badge + site caption
        axp.text(0.5, 1.195, f"{tag} {badge_lbl}", transform=axp.transAxes,
                 ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=col_dk,
                 bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.35", fc=col_lt, ec=col, lw=0.9),
                 clip_on=False)
        axp.text(0.5, 1.132, f"{site_lbl} ($z_{{\\max}}={zmax:.1f}$ m)", transform=axp.transAxes,
                 ha="center", va="bottom", fontsize=6.4, color=C_MUTED, clip_on=False)

        # --- Bottom inset mini-bar strip: O_loc* vs O_glob* vs O_c = 5 mg/L ---
        axm = fig.add_subplot(gs_right[1, i])
        style_axis(axm, grid_axis="x")
        ol = emb[rkey]["O_loc"]
        og = emb[rkey]["O_glob"]
        axm.barh([1.0], [og], height=0.46, color="#8D9BA8", alpha=0.80, edgecolor="none", zorder=2)
        axm.barh([0.0], [ol], height=0.46, color=col, alpha=0.95, edgecolor="none", zorder=2)
        axm.axvline(5.0, color=C_ADEQ, lw=1.25, ls="--", zorder=3)
        axm.text(og + 0.25, 1.0, f"{og:.2f}", va="center", ha="left", fontsize=6.8,
                 fontweight="bold", color=C_INK,
                 bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.86), zorder=5)
        axm.text(ol + 0.25, 0.0, f"{ol:.2f}", va="center", ha="left", fontsize=6.8,
                 fontweight="bold", color=col_dk,
                 bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.86), zorder=5)
        axm.set_yticks([0.0, 1.0])
        axm.set_yticklabels(["$O_{\\mathrm{loc}}^*$", "$O_{\\mathrm{glob}}^*$"], fontsize=7.0, fontweight="bold")
        axm.set_xlim(0.0, 11.2)
        axm.set_xticks([0, 5, 10])
        axm.set_ylim(-0.55, 1.55)
        axm.tick_params(axis="x", labelsize=6.8)
        axm.set_xlabel("mg L$^{-1}$ ($O_c = 5$)", fontsize=6.9, color=C_MUTED, labelpad=1.5)
        if i == 1:
            axm.text(5.0, 1.62, "Refuge target $O_c$", fontsize=6.0, color=C_ADEQ_DK,
                     ha="center", va="bottom", fontweight="bold", clip_on=False)

    # Complete shared legend for all 4 line/threshold elements below right profiles
    h_prof = [
        plt.Line2D([0], [0], color=C_MUTED, lw=2.2, label="DO (solid + tint)"),
        plt.Line2D([0], [0], color=C_INK, lw=1.6, ls="--", label="Temp (dashed)"),
        plt.Line2D([0], [0], color=C_ADEQ, lw=1.0, ls=":", label="$O_c = 5$ mg L$^{-1}$ (dotted)"),
        plt.Line2D([0], [0], color=C_MUTED, lw=0.95, ls="-.", label="$T_c = 18^\\circ$C (dash-dot)"),
    ]
    fig.legend(handles=h_prof, loc="lower right", bbox_to_anchor=(0.975, 0.004),
               ncol=4, fontsize=6.9, frameon=False, columnspacing=1.25, handletextpad=0.5)

    save_fig(fig, "fig1_theory_and_real_reversal_profile")


# ==============================================================================
# FIGURE 2: REAL U.S. MAP + MARGINAL KDES, 2-TRACK ECOREGIONS & ALLUVIAL FLOW
# ==============================================================================

def make_fig2(df_p1, metrics):
    hyp = df_p1[df_p1["regime"].isin([
        "Regime_I_Mixable", "Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"
    ])].copy()
    boot_eco = metrics["bootstrap_ci95_B1000"]["paraboloid_p1.0"]["by_ecoregion"]
    boot_cyc = metrics["bootstrap_ci95_B1000"]["paraboloid_p1.0"]["by_cycle"]
    eco_bd = metrics["breakdowns_paraboloid_p1"]["by_ecoregion"]
    cyc_bd = metrics["breakdowns_paraboloid_p1"]["by_cycle"]
    rep = metrics["feasibility_co_headline"]["paraboloid_p1.0"]["repeat_lakes"]
    tm = rep["transition_matrix"]  # indexed [to_state][from_state]

    # Sanity-check transition matrix orientation
    all_states = ["Already_Adequate", "Regime_I_Mixable", "Regime_II_Inaccessible_Reversal",
                  "Regime_III_Global_Deficit", "Warm_No_Refuge"]
    assert sum(tm[t][s] for t in all_states for s in all_states) == rep["n_consecutive_cycle_transitions"]
    assert sum(tm[t]["Regime_II_Inaccessible_Reversal"] for t in all_states) == rep["n_transitions_from_r2"]
    assert sum(tm[t]["Regime_III_Global_Deficit"] for t in all_states) == rep["n_transitions_from_r3"]

    us_geo = gpd.read_file(os.path.join(EXT_DIR, "us_states_contiguous.geojson"))

    fig = plt.figure(figsize=(14.4, 9.2))
    gs_outer = GridSpec(2, 1, height_ratios=[1.36, 1.02], hspace=0.31,
                        left=0.095, right=0.965, top=0.915, bottom=0.075)

    # --- Top row: Panel (a) Real US Map + Top Lon KDE + Right Lat KDE ---
    gs_top = gs_outer[0].subgridspec(2, 2, width_ratios=[5.6, 1.12], height_ratios=[1.05, 4.35],
                                     wspace=0.035, hspace=0.045)
    ax_lon = fig.add_subplot(gs_top[0, 0])
    ax_map = fig.add_subplot(gs_top[1, 0])
    ax_lat = fig.add_subplot(gs_top[1, 1])

    # Subtle US states base map
    us_geo.plot(ax=ax_map, facecolor=C_LAND, edgecolor=C_BORDER, linewidth=0.65, zorder=0)
    us_geo.dissolve().boundary.plot(ax=ax_map, edgecolor=C_COAST, linewidth=0.95, zorder=1)

    other = df_p1[~df_p1["visit_key"].isin(hyp["visit_key"])].dropna(subset=["lon", "lat"])
    other = other[(other["lon"] >= -125.5) & (other["lon"] <= -66.5) & (other["lat"] >= 24.5) & (other["lat"] <= 49.8)]
    ax_map.scatter(other["lon"], other["lat"], s=5.0, color="#CBD5DF", alpha=0.50, edgecolor="none",
                   zorder=2, label="Other NLA visits (adequate / warm, $n = 2,574$)")

    hyp_m = hyp.dropna(subset=["lon", "lat"])
    hyp_m = hyp_m[(hyp_m["lon"] >= -125.5) & (hyp_m["lon"] <= -66.5) & (hyp_m["lat"] >= 24.5) & (hyp_m["lat"] <= 49.8)]

    summ = metrics["feasibility_co_headline"]["paraboloid_p1.0"]["summary"]
    reg_specs = [
        ("Regime_I_Mixable",               C_R1, "o", 25, 3, f"Regime I · Not excluded ($n={summ['n_regime_I']}$, 44.8%)"),
        ("Regime_III_Global_Deficit",      C_R3, "^", 28, 4, f"Regime III · Global deficit ($n={summ['n_regime_III']}$, 36.6%)"),
        ("Regime_II_Inaccessible_Reversal",C_R2, "D", 34, 5, f"Regime II · Inaccessible reversal ($n={summ['n_regime_II']}$, 18.6%)"),
    ]
    for reg, col, mk, sz, zord, lab in reg_specs:
        sub = hyp_m[hyp_m["regime"] == reg]
        ax_map.scatter(sub["lon"], sub["lat"], s=sz, c=col, marker=mk, edgecolor="white",
                       linewidth=0.40, alpha=0.88, zorder=zord, label=lab)

    # Subtle northern cold-water belt band annotation
    ax_map.axhspan(41.5, 49.0, color=C_R1, alpha=0.045, zorder=0.5)
    ax_map.text(-124.2, 42.3, "Northern cold-water belt", fontsize=6.8, color=C_R1_DK,
                style="italic", fontweight="bold", va="bottom", ha="left")

    xlim = (-125.6, -66.2)
    ylim = (24.4, 50.0)
    ax_map.set_xlim(*xlim)
    ax_map.set_ylim(*ylim)
    ax_map.set_aspect("auto")
    ax_map.set_facecolor("white")
    for sp in ax_map.spines.values():
        sp.set_visible(True)
        sp.set_color(C_BORDER)
        sp.set_linewidth(0.75)
    ax_map.set_xticks([-120, -110, -100, -90, -80, -70])
    ax_map.set_xticklabels(["120°W", "110°W", "100°W", "90°W", "80°W", "70°W"], fontsize=7.6)
    ax_map.set_yticks([25, 30, 35, 40, 45])
    ax_map.set_yticklabels(["25°N", "30°N", "35°N", "40°N", "45°N"], fontsize=7.6)
    ax_map.grid(True, linestyle=":", color="#DCE3E9", linewidth=0.55, zorder=0.2)
    ax_map.legend(loc="lower left", bbox_to_anchor=(0.01, 0.01), ncol=2, fontsize=7.3,
                  frameon=True, facecolor="white", edgecolor=C_GRID, framealpha=0.95,
                  handletextpad=0.35, columnspacing=1.1)

    # Top marginal Longitude KDE
    xg = np.linspace(xlim[0], xlim[1], 300)
    for reg, col, lw in [
        ("Regime_I_Mixable", C_R1, 1.5),
        ("Regime_III_Global_Deficit", C_R3, 1.5),
        ("Regime_II_Inaccessible_Reversal", C_R2, 1.8),
    ]:
        vals = hyp_m.loc[hyp_m["regime"] == reg, "lon"].values
        kde = gaussian_kde(vals, bw_method=0.24)
        yg = kde(xg)
        ax_lon.fill_between(xg, 0, yg, color=col, alpha=0.14, zorder=1)
        ax_lon.plot(xg, yg, color=col, lw=lw, zorder=2)
    ax_lon.set_xlim(*xlim)
    ax_lon.set_ylim(0, None)
    ax_lon.axis("off")
    ax_lon.text(0.0, 1.18, "(a)  Local exclusion concentrates in the Upper Midwest and plains reservoirs",
                transform=ax_lon.transAxes, fontsize=9.8, fontweight="bold", color=C_INK, va="bottom", ha="left", clip_on=False)
    ax_lon.text(0.0, 0.90, "U.S. EPA NLA 2007–2022 ($N = 3,385$ visits; $n = 811$ hypoxic cold-water candidates, $p = 1$) with marginal longitudinal and latitudinal KDE densities",
                transform=ax_lon.transAxes, fontsize=7.6, color=C_MUTED, va="bottom", ha="left", clip_on=False)
    ax_lon.text(0.99, 0.62, "Longitude\ndensity", transform=ax_lon.transAxes,
                fontsize=6.4, color=C_MUTED, ha="right", va="center", style="italic")

    # Right marginal Latitude KDE
    yg_lat = np.linspace(ylim[0], ylim[1], 300)
    ax_lat.axhspan(41.5, 49.0, color=C_R1, alpha=0.06, zorder=0)
    for reg, col, lw in [
        ("Regime_I_Mixable", C_R1, 1.5),
        ("Regime_III_Global_Deficit", C_R3, 1.5),
        ("Regime_II_Inaccessible_Reversal", C_R2, 1.8),
    ]:
        vals = hyp_m.loc[hyp_m["regime"] == reg, "lat"].values
        kde = gaussian_kde(vals, bw_method=0.28)
        xg_d = kde(yg_lat)
        ax_lat.fill_betweenx(yg_lat, 0, xg_d, color=col, alpha=0.14, zorder=1)
        ax_lat.plot(xg_d, yg_lat, color=col, lw=lw, zorder=2)
    ax_lat.set_ylim(*ylim)
    ax_lat.set_xlim(0, None)
    ax_lat.axis("off")
    ax_lat.text(0.72, 0.06, "Latitude\ndensity", transform=ax_lat.transAxes,
                fontsize=6.6, color=C_MUTED, ha="center", va="bottom", style="italic")
    ax_lat.text(0.95, 43.2, "Peak\n42–47°N", fontsize=6.2, color=C_R1_DK, fontweight="bold",
                ha="right", va="center", transform=ax_lat.get_yaxis_transform(),
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.86), zorder=5)

    # Keep map aspect geographically faithful (~cos 39 deg)
    ax_map.set_box_aspect(0.415)

    # --- Bottom row: Left = (b) 2-Track Ecoregions; Right = (c) Multi-Cycle Stream + Alluvial ---
    gs_bot = gs_outer[1].subgridspec(1, 2, width_ratios=[1.14, 1.24], wspace=0.23)

    # Panel (b): 2-Track Paired Proportional Bars + Forest-Plot 95% Bootstrap CI Whiskers
    gs_eco = gs_bot[0].subgridspec(1, 2, width_ratios=[1.18, 1.05], wspace=0.07)
    ax_bar = fig.add_subplot(gs_eco[0])
    ax_for = fig.add_subplot(gs_eco[1], sharey=ax_bar)

    eco_names = {
        "UMW": "Upper Midwest", "NAP": "N. Appalachians",
        "WMT": "W. Mountains",  "SAP": "S. Appalachians",
        "TPL": "Temp. Plains",  "XER": "Xeric West",
        "CPL": "Coastal Plains","NPL": "N. Plains",
        "SPL": "S. Plains",
    }
    eco_order = sorted(eco_bd.keys(), key=lambda e: eco_bd[e]["pct_impossible"])
    y_pos = np.arange(len(eco_order))
    r3_v = np.array([eco_bd[e]["pct_R3"] for e in eco_order])
    r2_v = np.array([eco_bd[e]["pct_R2"] for e in eco_order])
    r1_v = np.array([eco_bd[e]["pct_R1"] for e in eco_order])
    imp_v = r3_v + r2_v
    ns = [eco_bd[e]["n_hyp"] for e in eco_order]

    # Left track: proportional regime composition
    ax_bar.barh(y_pos, r3_v, color=C_R3, height=0.62, edgecolor="white", lw=0.6, label="Regime III")
    ax_bar.barh(y_pos, r2_v, left=r3_v, color=C_R2, height=0.62, edgecolor="white", lw=0.6, label="Regime II")
    ax_bar.barh(y_pos, r1_v, left=r3_v + r2_v, color=C_R1, height=0.62, edgecolor="white", lw=0.6, label="Regime I")
    ax_bar.axvline(55.2, color="white", lw=1.0, ls="--", alpha=0.7, zorder=4)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([f"{eco_names.get(e, e)}  ($n={n}$)" for e, n in zip(eco_order, ns)], fontsize=7.6)
    ax_bar.set_xlim(0, 100)
    ax_bar.set_xticks([0, 50, 100])
    ax_bar.set_xlabel("Regime share (%)", fontsize=7.8)
    style_axis(ax_bar)
    panel_header(ax_bar, "(b)", "Ecoregional composition & exclusion CI",
                 "9 EPA ecoregions · sorted by locally excluded share", y_title=1.09, y_sub=1.02)
    ax_bar.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=3,
                  fontsize=6.9, frameon=False, handlelength=1.1, columnspacing=1.0)

    # Right track: Forest plot dot + 95% lake-cluster bootstrap CI whiskers (ZERO overlap!)
    style_axis(ax_for, grid_axis="x")
    ax_for.axvspan(summ["weighted_ci95_impossible"][0], summ["weighted_ci95_impossible"][1],
                   color=C_SAND, alpha=0.32, zorder=0, label="EPA-weighted 95% CI")
    ax_for.axvline(55.2, color=C_INK, lw=1.05, ls="--", zorder=1)
    ax_for.text(55.2, len(eco_order) - 0.35, "US mean\n55.2%", fontsize=6.4, color=C_INK,
                fontweight="bold", ha="center", va="bottom",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88))

    for i, e in enumerate(eco_order):
        ci_l, ci_h = boot_eco[e]["pct_impossible_ci95"]
        val = imp_v[i]
        dot_c = C_R2 if val >= 55.2 else C_R1
        ax_for.plot([ci_l, ci_h], [i, i], color=dot_c, lw=1.8, solid_capstyle="round", zorder=3)
        ax_for.scatter([val], [i], s=38, color=dot_c, edgecolor="white", lw=0.7, zorder=4)
        # Annotate N. Plains (0%, n=8) explicitly so absence of CI whisker is unambiguous
        if e == "NPL" and ci_l == 0.0 and ci_h == 0.0:
            ax_for.text(4.5, i, "0/8 excluded (CI [0, 0])", va="center", ha="left",
                        fontsize=6.2, color=C_R1_DK, style="italic",
                        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88))
        est_lbl = f"{val:.0f}%" if e != "NPL" else "0% (n=8)"
        ax_for.text(104.5, i, est_lbl, va="center", ha="left", fontsize=6.7 if e == "NPL" else 7.0,
                    fontweight="bold", color=dot_c)

    ax_for.set_xlim(-3, 102)
    ax_for.set_xticks([0, 25, 50, 75, 100])
    ax_for.set_xlabel("Excluded % (95% CI)", fontsize=7.8)
    ax_for.tick_params(axis="y", left=False, labelleft=False)
    ax_for.spines["left"].set_color(C_GRID)
    ax_for.text(104.5, len(eco_order) - 0.45, "Est.", fontsize=6.6, color=C_MUTED,
                fontweight="bold", ha="left", va="bottom")

    # Panel (c): Paired Multi-Cycle Stacked Area Ribbon + 2-Column Alluvial Flow
    gs_cyc = gs_bot[1].subgridspec(1, 2, width_ratios=[1.02, 1.32], wspace=0.22)
    ax_st = fig.add_subplot(gs_cyc[0])
    ax_al = fig.add_subplot(gs_cyc[1])

    # Left: Stacked area ribbon (2007 -> 2022)
    cycles = ["2007", "2012", "2017", "2022"]
    xc = np.arange(len(cycles))
    cr3 = np.array([cyc_bd[c]["pct_R3"] for c in cycles])
    cr2 = np.array([cyc_bd[c]["pct_R2"] for c in cycles])
    cr1 = np.array([cyc_bd[c]["pct_R1"] for c in cycles])
    c_imp = cr3 + cr2

    ax_st.fill_between(xc, 0, cr3, color=C_R3, alpha=0.86, edgecolor="white", lw=0.6)
    ax_st.fill_between(xc, cr3, c_imp, color=C_R2, alpha=0.86, edgecolor="white", lw=0.6)
    ax_st.fill_between(xc, c_imp, 100, color=C_R1, alpha=0.72, edgecolor="white", lw=0.6)

    # Highlight excluded boundary line with bootstrap 95% CIs
    ci_lo = np.array([c_imp[i] - boot_cyc[c]["pct_impossible_ci95"][0] for i, c in enumerate(cycles)])
    ci_hi = np.array([boot_cyc[c]["pct_impossible_ci95"][1] - c_imp[i] for i, c in enumerate(cycles)])
    ax_st.plot(xc, c_imp, color="white", lw=2.3, zorder=4)
    ax_st.errorbar(xc, c_imp, yerr=[np.maximum(0, ci_lo), np.maximum(0, ci_hi)],
                   fmt="o", color=C_INK, ecolor=C_INK, mfc="white", mew=1.4,
                   ms=5.2, elinewidth=1.1, capsize=2.8, zorder=5)
    for i, val in enumerate(c_imp):
        ax_st.text(xc[i], val + ci_hi[i] + 2.5, f"{val:.1f}%", ha="center", va="bottom",
                   fontsize=6.5, fontweight="bold", color=C_INK,
                   bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.78))

    # Direct band labels
    ax_st.text(1.5, 19.0, "Regime III\n(deficit)", ha="center", va="center", color="white",
               fontsize=7.2, fontweight="bold")
    ax_st.text(1.5, 46.8, "Regime II", ha="center", va="center", color="white",
               fontsize=7.0, fontweight="bold")
    ax_st.text(1.5, 81.5, "Regime I\n(not excluded)", ha="center", va="center", color="white",
               fontsize=7.0, fontweight="bold")

    ax_st.set_xticks(xc)
    ax_st.set_xticklabels([f"{c}\n($n={cyc_bd[c]['n_hyp']}$)" for c in cycles], fontsize=7.2)
    ax_st.set_xlim(-0.18, 3.18)
    ax_st.set_ylim(0, 100)
    ax_st.set_yticks([0, 25, 50, 75, 100])
    ax_st.set_ylabel("Share of candidates (%)", fontsize=7.8)
    style_axis(ax_st)
    panel_header(ax_st, "(c)", "Temporal persistence & repeat-lake transitions",
                 "Cycle share (2007–2022) and next-cycle flow ($N=464$ dynamic pairs; excl. 416 Warm→Warm)",
                 y_title=1.09, y_sub=1.02)

    # Right: 2-column Alluvial / Sankey Flow Diagram
    # Show all transitions excluding Warm->Warm (416), grouped cleanly:
    #   From: Excl_R3 (76), Excl_R2 (36), Regime_I (92), Adequate (175), Warm_enter (85) -> total = 464
    #   To:   Excl_R3, Excl_R2, Regime_I, Adequate, Warm_exit
    state_order_l = [
        ("Regime_III_Global_Deficit",       "R III\n(76)",     C_R3),
        ("Regime_II_Inaccessible_Reversal", "R II\n(36)",      C_R2),
        ("Regime_I_Mixable",                "R I\n(92)",       C_R1),
        ("Already_Adequate",                "Adeq.\n(175)",    C_ADEQ),
        ("Warm_No_Refuge",                  "Warm*\n(85)",     C_WARM),
    ]
    state_order_r = [
        ("Regime_III_Global_Deficit",       "R III",   C_R3),
        ("Regime_II_Inaccessible_Reversal", "R II",    C_R2),
        ("Regime_I_Mixable",                "R I",     C_R1),
        ("Already_Adequate",                "Adeq.",   C_ADEQ),
        ("Warm_No_Refuge",                  "Warm*",   C_WARM),
    ]

    def flow_val(s_from, s_to):
        if s_from == "Warm_No_Refuge" and s_to == "Warm_No_Refuge":
            return 0
        return int(tm[s_to][s_from])

    gap = 14.0
    l_totals = {s: sum(flow_val(s, t) for t, _, _ in state_order_r) for s, _, _ in state_order_l}
    r_totals = {t: sum(flow_val(s, t) for s, _, _ in state_order_l) for t, _, _ in state_order_r}
    total_dyn = sum(l_totals.values())
    assert total_dyn == 880 - 416

    # Position stacked nodes top-to-bottom
    max_h = total_dyn + gap * (len(state_order_l) - 1)
    y_l_nodes, cur = {}, max_h
    for s, _, _ in state_order_l:
        h = l_totals[s]
        y_l_nodes[s] = (cur - h, cur)
        cur -= (h + gap)
    y_r_nodes, cur = {}, max_h
    for t, _, _ in state_order_r:
        h = r_totals[t]
        y_r_nodes[t] = (cur - h, cur)
        cur -= (h + gap)

    x_l0, x_l1 = 0.08, 0.165
    x_r0, x_r1 = 0.835, 0.92

    # Offsets inside each node for ribbons (ordered top-to-bottom matching target order)
    l_cur = {s: y_l_nodes[s][1] for s, _, _ in state_order_l}
    r_cur = {t: y_r_nodes[t][1] for t, _, _ in state_order_r}
    excl_set = {"Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"}

    # Draw non-excluded ribbons first, then highlight Excluded persistence & inflows cleanly on top
    ribbon_list = []
    for s, _, col_s in state_order_l:
        for t, _, col_t in state_order_r:
            v = flow_val(s, t)
            if v <= 0:
                continue
            y0t = l_cur[s]; y0b = y0t - v; l_cur[s] = y0b
            y1t = r_cur[t]; y1b = y1t - v; r_cur[t] = y1b
            is_persist = (s in excl_set) and (t in excl_set)
            is_into = (s not in excl_set) and (t in excl_set)
            if is_persist:
                ribbon_list.append((3, y0b, y0t, y1b, y1t, col_s, 0.78))
            elif is_into:
                ribbon_list.append((2, y0b, y0t, y1b, y1t, col_t, 0.56))
            else:
                ribbon_list.append((1, y0b, y0t, y1b, y1t, col_s, 0.24))

    for prio, y0b, y0t, y1b, y1t, col, alp in sorted(ribbon_list, key=lambda r: r[0]):
        bezier_ribbon(ax_al, x_l1, y0b, y0t, x_r0, y1b, y1t, col, alpha=alp,
                      ec="white" if prio == 3 else "none", lw=0.25 if prio == 3 else 0.0, z=prio)

    # Draw left & right node bars + crisp labels (enlarged for effortless journal readability)
    for s, lbl, col in state_order_l:
        yb, yt = y_l_nodes[s]
        ax_al.add_patch(patches.Rectangle((x_l0, yb), x_l1 - x_l0, yt - yb,
                                          facecolor=col, edgecolor="white", lw=0.7, zorder=5))
        ax_al.text(x_l0 - 0.02, 0.5 * (yb + yt), lbl, ha="right", va="center",
                   fontsize=7.3, fontweight="bold", color=C_INK)
    for t, lbl, col in state_order_r:
        yb, yt = y_r_nodes[t]
        ax_al.add_patch(patches.Rectangle((x_r0, yb), x_r1 - x_r0, yt - yb,
                                          facecolor=col, edgecolor="white", lw=0.7, zorder=5))
        ax_al.text(x_r1 + 0.02, 0.5 * (yb + yt), f"{lbl}\n({r_totals[t]})", ha="left", va="center",
                   fontsize=7.3, fontweight="bold", color=C_INK)

    # Brackets & key quantitative callout: 62/112 = 55.4% persist in Excluded
    e_to_e = sum(flow_val(s, t) for s in excl_set for t in excl_set)
    e_from = sum(l_totals[s] for s in excl_set)
    into_e = sum(flow_val(s, t) for s in (set(all_states) - excl_set) for t in excl_set)
    ax_al.text(0.50, max_h + 62.0, f"Persist in Excluded: {e_to_e}/{e_from} ({100*e_to_e/e_from:.1f}%)",
               ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_R2_DK,
               bbox=dict(boxstyle="round,pad=0.24", fc=C_R2_LT, ec=C_R2, lw=0.8))
    ax_al.text(0.50, -20.0, f"New entries into Excluded: {into_e}  ·  *Excl. 416 Warm→Warm",
               ha="center", va="top", fontsize=6.7, color=C_MUTED)
    ax_al.text(0.12, max_h + 12.0, "Cycle $t$", ha="center", va="bottom", fontsize=7.3, color=C_MUTED, fontweight="bold")
    ax_al.text(0.88, max_h + 12.0, "Next cycle", ha="center", va="bottom", fontsize=7.3, color=C_MUTED, fontweight="bold")

    ax_al.set_xlim(-0.14, 1.16)
    ax_al.set_ylim(-54, max_h + 120)
    ax_al.axis("off")

    save_fig(fig, "fig2_continental_nla_map_and_regimes")


# ==============================================================================
# FIGURE 3: BASIN SILHOUETTES, BUBBLE-IN-TILE MATRIX & CLEVELAND DUMBBELL
# ==============================================================================

def make_fig3(grid_df, metrics):
    fig = plt.figure(figsize=(16.0, 5.55))
    gs = GridSpec(1, 3, width_ratios=[1.18, 1.18, 1.08], wspace=0.47,
                  left=0.048, right=0.975, top=0.80, bottom=0.14)

    # --- Panel (a): Stacked Ribbon + Reversal Curves + 4 Mini Basin Icons ---
    gs_a = gs[0].subgridspec(2, 1, height_ratios=[4.0, 0.95], hspace=0.20)
    ax = fig.add_subplot(gs_a[0])
    style_axis(ax, grid_axis="y")

    p_keys = [
        ("cylindrical_p0.0", 0.0, "Cylinder\n$p = 0$"),
        ("ellipsoid_p0.5",   0.5, "Ellipsoid\n$p = 0.5$"),
        ("paraboloid_p1.0",  1.0, "Paraboloid\n$p = 1$"),
        ("conical_p2.0",     2.0, "Cone\n$p = 2$"),
    ]
    x = np.arange(4, dtype=float)
    co = metrics["feasibility_co_headline"]
    r1 = np.array([co[k]["summary"]["pct_regime_I_of_hyp"] for k, _, _ in p_keys])
    r2 = np.array([co[k]["summary"]["pct_regime_II_of_hyp"] for k, _, _ in p_keys])
    r3 = np.array([co[k]["summary"]["pct_regime_III_of_hyp"] for k, _, _ in p_keys])
    rev_u = np.array([co[k]["summary"]["pct_reversal_among_globally_feasible"] for k, _, _ in p_keys])
    rev_w = np.array([co[k]["summary"]["weighted_pct_reversal_among_glob"] for k, _, _ in p_keys])

    # Soft stacked composition ribbon (adds to 100%)
    ax.fill_between(x, 0, r3, color=C_R3, alpha=0.24, edgecolor="white", lw=0.7, zorder=1)
    ax.fill_between(x, r3, r3 + r2, color=C_R2, alpha=0.26, edgecolor="white", lw=0.7, zorder=1)
    ax.fill_between(x, r3 + r2, 100, color=C_R1, alpha=0.20, edgecolor="white", lw=0.7, zorder=1)

    # Subtle composition zone labels cleanly inside right edge (clear of 20.6% label!)
    ax.text(3.10, 8.0, "R III", fontsize=6.8, color=C_R3_DK, fontweight="bold", va="center", ha="left")
    ax.text(3.10, r3[-1] + 0.5 * r2[-1], "R II", fontsize=6.8, color=C_R2_DK, fontweight="bold", va="center", ha="left")
    ax.text(3.10, 75.0, "R I", fontsize=6.8, color=C_R1_DK, fontweight="bold", va="center", ha="left")

    # Hero reversal slope curves
    ax.plot(x, rev_w, color=C_OCHRE, lw=2.0, ls="--", marker="s", ms=5.5,
            markeredgecolor="white", markeredgewidth=0.7, zorder=4, label="Reversal share (EPA-weighted)")
    ax.plot(x, rev_u, color=C_INK, lw=2.5, marker="o", ms=6.2,
            markeredgecolor="white", markeredgewidth=0.8, zorder=5, label="Reversal share (pooled)")

    for i in range(4):
        ax.text(x[i], rev_w[i] + 3.4, f"{rev_w[i]:.1f}%", ha="center", va="bottom",
                fontsize=6.9, color=C_OCHRE_DK, fontweight="bold")
        ax.text(x[i] - (0.04 if i == 3 else 0.0), rev_u[i] - 3.9, f"{rev_u[i]:.1f}%", ha="center", va="top",
                fontsize=7.0, color=C_INK, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.11", fc="white", ec="none", alpha=0.86))

    # Highlight baseline p=1 column
    ax.axvline(2.0, color=C_R2, lw=0.9, ls=":", alpha=0.65, zorder=2)

    ax.set_xlim(-0.22, 3.40)
    ax.set_ylim(0, 100)
    ax.set_xticks(x)
    ax.set_xticklabels([])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Composition / reversal share (%)")
    ax.legend(loc="upper right", bbox_to_anchor=(0.94, 0.99), fontsize=7.0,
              frameon=True, facecolor="white", edgecolor=C_GRID, framealpha=0.94)
    panel_header(ax, "(a)", "Steeper basins shrink reversal share",
                 "Pooled ($47.5\\% \\to 20.6\\%$) & EPA-weighted ($53.4\\% \\to 20.8\\%$), $v_B=20\\%$",
                 y_title=1.105, y_sub=1.042)

    # 4 mini basin cross-section silhouettes directly aligned under x = 0,1,2,3
    gs_icons = gs_a[1].subgridspec(1, 4, wspace=0.16)
    pos_a = ax.get_position()
    for i, (_, p_val, lbl) in enumerate(p_keys):
        axi = fig.add_subplot(gs_icons[i])
        col_ref = C_R2 if abs(p_val - 1.0) < 1e-6 else C_R1
        fill_ref = C_R2_LT if abs(p_val - 1.0) < 1e-6 else C_R1_LT
        draw_basin_icon(axi, p_val, color_fill=fill_ref, color_refuge=col_ref, color_wall=C_INK)
        axi.text(0.5, -0.05, lbl, transform=axi.transAxes, ha="center", va="top",
                 fontsize=7.0, fontweight="bold" if abs(p_val - 1.0) < 1e-6 else "normal",
                 color=C_R2_DK if abs(p_val - 1.0) < 1e-6 else C_INK, clip_on=False)

    # Align the 4 icon subplots precisely over x=0,1,2,3 data positions!
    fig.canvas.draw()
    pos_a = ax.get_position()
    pos_i0 = fig.axes[-4].get_position()
    y0_ic, h_ic = pos_i0.y0, pos_i0.height * 0.92
    ic_w = 0.044
    for i in range(4):
        x_disp, _ = ax.transData.transform((float(i), 0.0))
        x_fig, _ = fig.transFigure.inverted().transform((x_disp, 0.0))
        fig.axes[-4 + i].set_position([x_fig - 0.5 * ic_w, y0_ic + 0.008, ic_w, h_ic])

    # --- Panel (b): Nature-Style Proportional Bubble-in-Tile Matrix ---
    axb = fig.add_subplot(gs[1])
    sub20 = grid_df[grid_df["v_B"] == 0.20].copy()
    guild_order = [
        "Lake Trout (15C, 6 mg/L)",
        "Cold Salmonids (18C, 5 mg/L)",
        "Cool-Water Fish (22C, 5 mg/L)",
        "Cisco/Tullibee (20C, 3 mg/L)",
    ]
    guild_short = [
        "Lake Trout\n(15°C, 6 mg L$^{-1}$)",
        "Cold Salmonids\n(18°C, 5 mg L$^{-1}$)",
        "Cool-Water\n(22°C, 5 mg L$^{-1}$)",
        "Cisco / Tullibee\n(20°C, 3 mg L$^{-1}$)",
    ]
    p_vals = [0.0, 0.5, 1.0, 2.0]
    mat = np.zeros((4, 4))
    for i, g in enumerate(guild_order):
        for j, pv in enumerate(p_vals):
            mat[i, j] = sub20[(sub20["guild"] == g) & (sub20["p"] == pv)].iloc[0]["pct_rev_of_glob"]

    vmax_m = 56.0
    for i in range(4):
        for j in range(4):
            val = mat[i, j]
            t = np.clip(val / vmax_m, 0.0, 1.0)
            # Soft warm-tinted background tile
            bg_c = CMAP_REV(t * 0.28)
            tile = patches.FancyBboxPatch(
                (j - 0.45, i - 0.45), 0.90, 0.90,
                boxstyle="round,pad=0.0,rounding_size=0.08",
                facecolor=bg_c, edgecolor="#E5DDD2", linewidth=0.7, zorder=1
            )
            axb.add_patch(tile)
            # Proportional circle inside tile
            rad = 0.14 + 0.26 * np.sqrt(t)
            circ_c = CMAP_REV(0.18 + 0.82 * t)
            axb.add_patch(patches.Circle((j, i), radius=rad, facecolor=circ_c,
                                         edgecolor="white", linewidth=0.9, zorder=2))
            tc = "white" if t > 0.48 else C_INK
            axb.text(j, i, f"{val:.1f}", ha="center", va="center",
                     color=tc, fontsize=7.6, fontweight="bold", zorder=3)

    # Highlight baseline column p=1.0
    axb.add_patch(patches.Rectangle((1.51, -0.48), 0.98, 3.96, fill=False,
                                    edgecolor=C_INK, lw=1.25, ls="--", zorder=4))
    axb.text(2.0, -0.53, "baseline", ha="center", va="bottom", fontsize=6.4,
             fontweight="bold", color=C_INK)

    axb.set_xlim(-0.55, 3.55)
    axb.set_ylim(3.55, -0.55)
    axb.set_xticks(range(4))
    axb.set_xticklabels(["$p=0$", "$p=0.5$", "$p=1$", "$p=2$"], fontsize=8.0, fontweight="bold")
    axb.set_yticks(range(4))
    axb.set_yticklabels(guild_short, fontsize=7.5)
    axb.set_xlabel("Hypsographic exponent $p$", labelpad=5)
    axb.set_aspect("equal")
    for sp in axb.spines.values():
        sp.set_visible(False)
    axb.tick_params(length=0)
    panel_header(axb, "(b)", "Reversal persists across guilds",
                 "Bubble area & tint = $R_2 / (R_1 + R_2)$ (%), $v_B = 20\\%$",
                 y_title=1.105, y_sub=1.042)

    fig.canvas.draw()
    make_vector_colorbar(fig, axb, CMAP_REV, 0.0, vmax_m, label="Reversal share (%)",
                         pad=0.025, fraction=0.036, shrink=0.78, ticks=[0, 15, 30, 45])

    # --- Panel (c): Horizontal Cleveland Dumbbell / Range Strip Plot ---
    axc = fig.add_subplot(gs[2])
    style_axis(axc, grid_axis="x")
    sub_p1 = grid_df[grid_df["p"] == 1.0].copy()
    g_specs = [
        ("Cisco/Tullibee (20C, 3 mg/L)", "Cisco / Tullibee\n(20°C, 3 mg L$^{-1}$)", C_R1),
        ("Cool-Water Fish (22C, 5 mg/L)", "Cool-Water\n(22°C, 5 mg L$^{-1}$)",     C_OCHRE),
        ("Cold Salmonids (18C, 5 mg/L)",  "Cold Salmonids\n(18°C, 5 mg L$^{-1}$)", C_R2),
        ("Lake Trout (15C, 6 mg/L)",      "Lake Trout\n(15°C, 6 mg L$^{-1}$)",     C_R3),
    ]
    y_g = np.arange(len(g_specs))
    spreads = []
    med20s = []
    for i, (g_full, g_lbl, col) in enumerate(g_specs):
        sg = sub_p1[sub_p1["guild"] == g_full].sort_values("v_B")
        v10 = float(sg[sg["v_B"] == 0.10]["pct_impossible"].iloc[0])
        v20 = float(sg[sg["v_B"] == 0.20]["pct_impossible"].iloc[0])
        v30 = float(sg[sg["v_B"] == 0.30]["pct_impossible"].iloc[0])
        lo, hi = min(v10, v20, v30), max(v10, v20, v30)
        spreads.append(hi - lo)
        med20s.append(v20)

        # Whisper horizontal guide track
        axc.plot([0, 100], [i, i], color=C_GRID, lw=0.75, zorder=0)
        # Bold range bar between v_B = 10% and 30%
        axc.plot([lo, hi], [i, i], color=col, lw=4.5, alpha=0.35, solid_capstyle="round", zorder=2)
        axc.plot([v10, v30], [i, i], color=col, lw=2.0, zorder=3)
        # Endpoints & baseline diamond
        axc.scatter([v10], [i], s=52, facecolor="white", edgecolor=col, lw=1.6, marker="o", zorder=4,
                    label="$v_B = 10\\%$" if i == 0 else None)
        axc.scatter([v30], [i], s=52, facecolor=col, edgecolor="white", lw=0.7, marker="s", zorder=4,
                    label="$v_B = 30\\%$" if i == 0 else None)
        axc.scatter([v20], [i], s=68, facecolor=col, edgecolor=C_INK, lw=0.8, marker="D", zorder=5,
                    label="$v_B = 20\\%$ (base)" if i == 0 else None)
        # Concise direct value + range label
        axc.text(hi + 2.8, i, f"{v20:.1f}%", va="center", ha="left",
                 fontsize=7.6, fontweight="bold", color=C_INK)
        axc.text(lo - 2.6, i, f"$\\Delta${hi - lo:.1f} pp", va="center", ha="right",
                 fontsize=6.6, color=C_MUTED, style="italic")

    # Cross-guild spread dimension arrow at top
    g_spread = max(med20s) - min(med20s)
    max_within = max(spreads)
    axc.annotate("", xy=(max(med20s), 3.45), xytext=(min(med20s), 3.45),
                 arrowprops=dict(arrowstyle="<->", color=C_INK, lw=1.3), zorder=5)
    axc.text(0.5 * (max(med20s) + min(med20s)), 3.55,
             f"{g_spread:.1f} pp guild spread", ha="center", va="bottom",
             fontsize=6.9, fontweight="bold", color=C_INK)

    axc.text(0.97, 0.06,
             f"Guild target ($T_c, O_c$) dominates;\nrefuge volume shifts <{max_within:.1f} pp",
             transform=axc.transAxes, ha="right", va="bottom", fontsize=6.9, fontweight="bold",
             color=C_R2_DK, bbox=dict(boxstyle="round,pad=0.28", fc=C_R2_LT, ec=C_R2, lw=0.75))

    axc.set_yticks(y_g)
    axc.set_yticklabels([g[1] for g in g_specs], fontsize=7.5)
    axc.set_xlim(0, 96)
    axc.set_ylim(-0.55, 3.85)
    axc.set_xlabel("Locally excluded candidates (%)", labelpad=5)
    axc.legend(loc="upper left", bbox_to_anchor=(0.0, 0.90), fontsize=6.9, frameon=True,
               facecolor="white", edgecolor=C_GRID, framealpha=0.94)
    panel_header(axc, "(c)", "Ecological guild target dwarfs volume choice",
                 "Paraboloid $p = 1$, varying refuge volume $v_B \\in \\{10, 20, 30\\%\\}$",
                 y_title=1.105, y_sub=1.042)

    save_fig(fig, "fig3_hypsography_and_guild_sensitivity")


# ==============================================================================
# FIGURE 4: PARITY + TIGHTNESS INSET, VECTOR TRAJECTORIES & SPLIT VIOLINS
# ==============================================================================

def make_fig4(pde_df, sod_det, tight_df, metrics):
    fig = plt.figure(figsize=(15.6, 5.15))
    gs = GridSpec(1, 3, width_ratios=[1.14, 1.12, 1.12], wspace=0.28,
                  left=0.052, right=0.975, top=0.83, bottom=0.13)

    # --- Panel (a): 1:1 Parity Envelope + Embedded Half-Violin Tightness Inset ---
    ax = fig.add_subplot(gs[0])
    style_axis(ax, grid_axis=None)
    lim_max = max(float(pde_df["O_loc"].max()) + 0.45, 9.8)

    # Softly tinted terracotta Physically Forbidden Region
    ax.fill_between([0, lim_max], [0, lim_max], [lim_max, lim_max],
                    color=C_R2_LT, alpha=0.68, zorder=0)
    ax.text(0.04, 0.95, "Physically forbidden\n0 / 2,400 runs exceeded",
            transform=ax.transAxes, fontsize=7.6, fontweight="bold", color=C_R2_DK, va="top")

    ax.plot([0, lim_max], [0, lim_max], color=C_INK, lw=1.6, ls="--", zorder=2,
            label="Ceiling $O_{\\mathrm{loc}}^*$")

    for reg, col, lab in [
        ("Regime_I_Mixable",               C_R1, "Regime I"),
        ("Regime_II_Inaccessible_Reversal",C_R2, "Regime II"),
        ("Regime_III_Global_Deficit",      C_R3, "Regime III"),
    ]:
        sub = pde_df[pde_df["regime"] == reg]
        ax.scatter(sub["O_loc"], sub["O_pde_max"], s=11, c=col, alpha=0.40,
                   edgecolor="none", zorder=3, label=lab)

    # Tiny annotation of smallest gap
    ax.text(0.04, 0.80,
            f"Max exc.: {metrics['pde_verification']['max_exceedance_mgl']:.1e} mg L$^{{-1}}$",
            transform=ax.transAxes, fontsize=6.8, color=C_MUTED, va="top")

    ax.set_xlim(0, lim_max)
    ax.set_ylim(0, lim_max)
    ax.set_xlabel("Discrete local bound $O_{\\mathrm{loc}}^*$ (mg L$^{-1}$)")
    ax.set_ylabel("Max simulated $O_B(T_B \\leq 18^\\circ$C) (mg L$^{-1}$)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.74), fontsize=6.9, frameon=False,
              handletextpad=0.35, labelspacing=0.30)
    panel_header(ax, "(a)", "Zero violations across 2,400 closed FV runs",
                 "60 real lakes × 40 protocols; inset shows tightness (% of bound gap)",
                 y_title=1.065, y_sub=1.018)

    # Crisp padded white card halo behind inset axes so points never clutter border labels
    ax.add_patch(patches.FancyBboxPatch(
        (0.32, 0.04), 0.665, 0.525,
        boxstyle="round,pad=0.0,rounding_size=0.025",
        facecolor="white", edgecolor=C_BORDER, linewidth=0.75, alpha=0.96,
        transform=ax.transAxes, zorder=5
    ))
    # Embedded horizontal half-violin + strip tightness inset (pure vector!)
    ax_in = ax.inset_axes([0.425, 0.085, 0.54, 0.425], zorder=6)
    ax_in.set_facecolor("white")
    for sp in ax_in.spines.values():
        sp.set_visible(False)
    ax_in.spines["bottom"].set_visible(True)
    ax_in.spines["bottom"].set_color(C_MUTED)
    ax_in.spines["bottom"].set_linewidth(0.65)

    tiers = [
        ("tight_pulsed",          "Pulsed",  "#7F8E9B"),
        ("tight_two_cutoff_slab", "Slab",    C_R3),
        ("tight_uniform",         "Uniform", C_OCHRE),
        ("tight_localized_plume", "Plume",   C_R1),
        ("tight_best_all",        "Best",    C_R2),
    ]
    rng = np.random.default_rng(42)
    xg = np.linspace(15, 100, 120)
    for k, (colname, tlab, tcol) in enumerate(tiers):
        vals = np.clip(tight_df[colname].dropna().values * 100.0, 0, 100)
        med = float(np.median(vals))
        kde = gaussian_kde(vals, bw_method=0.35)
        dens = kde(xg)
        dens = dens / dens.max() * 0.42
        ax_in.fill_between(xg, k + 0.02, k + 0.02 + dens, color=tcol, alpha=0.45, edgecolor=tcol, lw=0.75, zorder=2)
        jy = k - 0.16 + rng.uniform(-0.08, 0.08, size=len(vals))
        ax_in.scatter(vals, jy, s=4.5, color=tcol, alpha=0.45, edgecolor="none", zorder=1)
        ax_in.plot([med, med], [k - 0.28, k + 0.42], color=C_INK, lw=1.4, zorder=4)
        ax_in.text(102.0, k + 0.06, f"{med:.1f}%", va="center", ha="left",
                   fontsize=6.2, fontweight="bold", color=C_INK)

    ax_in.set_yticks(range(len(tiers)))
    ax_in.set_yticklabels([t[1] for t in tiers], fontsize=6.5, fontweight="bold", color=C_INK)
    ax_in.set_xlim(18, 120)
    ax_in.set_xticks([25, 50, 75, 100])
    ax_in.set_xticklabels(["25", "50", "75", "100"], fontsize=6.1)
    ax_in.set_ylim(-0.55, 4.70)
    ax_in.set_title("Protocol tightness (median %)", fontsize=6.8, fontweight="bold",
                    color=C_INK, loc="left", pad=3)
    ax_in.tick_params(axis="y", length=0)
    ax_in.grid(True, axis="x", color=C_GRID, lw=0.5, zorder=0)

    # --- Panel (b): Directional Phase-Space Vector Trajectories ---
    axb = fig.add_subplot(gs[1])
    style_axis(axb, grid_axis=None)
    axb.grid(True, color=C_GRID, lw=0.55, zorder=0)

    axb.add_patch(patches.Rectangle((3.0, 5.0), 15.0, 5.4, facecolor=C_ADEQ_LT,
                                    edgecolor=C_ADEQ, lw=1.0, ls="--", alpha=0.55, zorder=0.5))
    axb.text(3.9, 10.05, "Cold-water refuge target", fontsize=7.4, fontweight="bold",
             color=C_ADEQ_DK, va="top")

    emb_tr = metrics["pde_verification"]["emblematic_trajectories"]
    emb_meta = metrics["emblematic_lakes"]
    proto_pretty = {
        "uniform": "uniform", "localized_plume": "plume",
        "two_cutoff_slab": "slab", "pulsed": "pulsed",
    }

    for rkey, col, col_dk, state_tag in [
        ("Regime_I",   C_R1, C_R1_DK, "NV"),
        ("Regime_II",  C_R2, C_R2_DK, "WA"),
        ("Regime_III", C_R3, C_R3_DK, "TN"),
    ]:
        vk = emb_meta[rkey]["visit_key"]
        tr = emb_tr[vk]
        t_arr = np.asarray(tr["best_localized_T"], dtype=float)
        o_arr = np.asarray(tr["best_localized_O"], dtype=float)
        pk_T = float(tr.get("best_peak_T", np.nan))
        pk_O = float(tr.get("best_peak_O", np.nan))
        oloc = float(tr["O_loc"])
        win_p = proto_pretty.get(tr.get("best_protocol", ""), tr.get("best_protocol", "best"))

        # Dotted uniform trajectory where distinct
        if tr.get("best_protocol") != "uniform":
            axb.plot(tr["best_uniform_T"], tr["best_uniform_O"], color=col, lw=1.2, ls=":", alpha=0.72, zorder=3)

        # Solid vector trajectory
        axb.plot(t_arr, o_arr, color=col, lw=2.3, zorder=5)

        # Add 2-3 sleek inline directional arrowheads along path arc length
        ds = np.hypot(np.diff(t_arr), np.diff(o_arr))
        cum_s = np.concatenate([[0.0], np.cumsum(ds)])
        tot_s = cum_s[-1]
        if tot_s > 1.0:
            for frac in (0.32, 0.66):
                idx = int(np.searchsorted(cum_s, frac * tot_s))
                idx = np.clip(idx, 1, len(t_arr) - 1)
                axb.annotate("", xy=(t_arr[idx], o_arr[idx]),
                             xytext=(t_arr[idx - 1], o_arr[idx - 1]),
                             arrowprops=dict(arrowstyle="-|>", color=col, lw=0.0,
                                             mutation_scale=13.5, shrinkA=0, shrinkB=0), zorder=6)

        # Initial hypoxia square & peak DO circle
        axb.scatter([t_arr[0]], [o_arr[0]], color=col, s=50, marker="s", edgecolor="white", lw=0.8, zorder=7)
        if np.isfinite(pk_T) and np.isfinite(pk_O):
            axb.scatter([pk_T], [pk_O], color=col, s=58, marker="o", edgecolor=C_INK, lw=0.9, zorder=8)

        # Horizontal ceiling line O_loc*
        axb.hlines(oloc, 3.5, 18.0, colors=col, linestyles="--", lw=1.25, alpha=0.82, zorder=3)
        axb.text(3.75, oloc + 0.14, f"{state_tag} $O_{{\\mathrm{{loc}}}}^*={oloc:.2f}$",
                 fontsize=6.2, fontweight="bold", color=col_dk, va="bottom", ha="left")

    axb.axvline(18.0, color=C_MUTED, lw=0.9, ls="-.", alpha=0.65, zorder=1)
    axb.axhline(5.0, color=C_ADEQ, lw=0.9, ls="-.", alpha=0.70, zorder=1)

    # Clean direct callouts
    tr_nv = emb_tr[emb_meta["Regime_I"]["visit_key"]]
    tr_wa = emb_tr[emb_meta["Regime_II"]["visit_key"]]
    tr_tn = emb_tr[emb_meta["Regime_III"]["visit_key"]]

    axb.annotate(f"NV ({proto_pretty.get(tr_nv['best_protocol'], '')})\npeaks {tr_nv['best_peak_O']:.2f}",
                 xy=(tr_nv["best_peak_T"], tr_nv["best_peak_O"]), xytext=(19.2, 7.6),
                 fontsize=6.6, fontweight="bold", color=C_R1_DK,
                 arrowprops=dict(arrowstyle="->", color=C_R1, lw=1.0),
                 bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_R1, lw=0.7, alpha=0.94))

    axb.annotate(f"WA ({proto_pretty.get(tr_wa['best_protocol'], '')})\npeaks {tr_wa['best_peak_O']:.2f} < 5",
                 xy=(tr_wa["best_peak_T"], tr_wa["best_peak_O"]), xytext=(5.5, 7.85),
                 fontsize=6.6, fontweight="bold", color=C_R2_DK,
                 arrowprops=dict(arrowstyle="->", color=C_MUTED, lw=0.9, connectionstyle="arc3,rad=-0.06"),
                 bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_R2, lw=0.7, alpha=0.94))

    axb.annotate(f"TN ({proto_pretty.get(tr_tn['best_protocol'], '')})\npeaks {tr_tn['best_peak_O']:.2f}, heats >18°C",
                 xy=(tr_tn["best_peak_T"], tr_tn["best_peak_O"]), xytext=(19.2, 0.72),
                 fontsize=6.5, fontweight="bold", color=C_R3_DK,
                 arrowprops=dict(arrowstyle="->", color=C_R3, lw=1.0, connectionstyle="arc3,rad=-0.12"),
                 bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_R3, lw=0.7, alpha=0.94))

    h_tr = [
        plt.Line2D([0], [0], marker="s", ls="none", color=C_MUTED, ms=5.5, mec="white", label="Initial"),
        plt.Line2D([0], [0], marker="o", ls="none", color=C_MUTED, ms=5.8, mec=C_INK, label="Peak DO"),
        plt.Line2D([0], [0], color=C_MUTED, lw=1.2, ls="--", label="$O_{\\mathrm{loc}}^*$"),
        plt.Line2D([0], [0], color=C_MUTED, lw=1.2, ls=":", label="Uniform"),
    ]
    axb.legend(handles=h_tr, loc="upper right", ncol=2, fontsize=6.4, frameon=True,
               facecolor="white", edgecolor=C_GRID, framealpha=0.94, columnspacing=0.8)

    axb.set_xlim(3.4, 28.5)
    axb.set_ylim(-0.35, 10.45)
    axb.set_xlabel("Refuge mean temperature $T_B(t)$ ($^\\circ$C)")
    axb.set_ylabel("Refuge mean DO $O_B(t)$ (mg L$^{-1}$)")
    panel_header(axb, "(b)", "Trajectories climb to—never past—$O_{\\mathrm{loc}}^*$",
                 "Directional heating–oxygenation paths on 3 emblematic lakes",
                 y_title=1.065, y_sub=1.018)

    # --- Panel (c): Paired Half-Violin + Box-Strip Plots (30-Day SOD Stress) ---
    axc = fig.add_subplot(gs[2])
    style_axis(axc, grid_axis="y")
    s30_c = sod_det[(sod_det["days"] == 30) & (sod_det["mode"] == "Closed_SOD_Only")]
    s30_o = sod_det[(sod_det["days"] == 30) & (sod_det["mode"] == "Open_Reaeration_Plus_Heating")]
    sods = [0.0, 0.5, 1.0, 2.0]
    xpos = np.arange(len(sods), dtype=float)
    rng2 = np.random.default_rng(7)

    axc.axhline(0.0, color=C_INK, lw=1.3, ls="--", zorder=1)
    med_c_list, med_o_list = [], []

    for i, s in enumerate(sods):
        vc = s30_c[s30_c["sod"] == s]["diff_vs_loc"].dropna().values
        vo = s30_o[s30_o["sod"] == s]["diff_vs_loc"].dropna().values
        med_c_list.append(float(np.median(vc)))
        med_o_list.append(float(np.median(vo)))

        # Left half-violin: Closed + SOD (terracotta)
        ylo, yhi = max(-2.6, np.min(vc) - 0.15), min(3.4, np.max(vc) + 0.15)
        yg = np.linspace(ylo, yhi, 100)
        kc = gaussian_kde(vc, bw_method=0.45)(yg)
        kc = kc / kc.max() * 0.34
        axc.fill_betweenx(yg, i - 0.03 - kc, i - 0.03, color=C_R2, alpha=0.42, edgecolor=C_R2, lw=0.75, zorder=2)
        q25, q75 = np.percentile(vc, [25, 75])
        axc.plot([i - 0.08, i - 0.08], [q25, q75], color=C_R2_DK, lw=3.0, solid_capstyle="round", zorder=4)
        axc.scatter(i - 0.09 + rng2.uniform(-0.08, 0.02, len(vc)), vc, s=5.0,
                    color=C_R2, alpha=0.28, edgecolor="none", zorder=1.5)

        # Right half-violin: Open Reaeration + Heating (cerulean)
        ylo_o, yhi_o = max(-3.05, np.min(vo) - 0.15), min(3.75, np.max(vo) + 0.15)
        yg_o = np.linspace(ylo_o, yhi_o, 110)
        ko = gaussian_kde(vo, bw_method=0.45)(yg_o)
        ko = ko / ko.max() * 0.34
        axc.fill_betweenx(yg_o, i + 0.03, i + 0.03 + ko, color=C_R1, alpha=0.40, edgecolor=C_R1, lw=0.75, zorder=2)
        q25o, q75o = np.percentile(vo, [25, 75])
        axc.plot([i + 0.08, i + 0.08], [q25o, q75o], color=C_R1_DK, lw=3.0, solid_capstyle="round", zorder=4)
        vo_in = vo[vo <= 3.75]
        axc.scatter(i + 0.09 + rng2.uniform(-0.02, 0.08, len(vo_in)), vo_in, s=5.0,
                    color=C_R1, alpha=0.28, edgecolor="none", zorder=1.5)
        n_hi = int(np.sum(vo > 3.75))
        if n_hi > 0:
            axc.text(i + 0.16, 3.82, f"↑{n_hi} to +{np.max(vo):.1f}", fontsize=5.6,
                     color=C_R1_DK, fontweight="bold", ha="center", va="bottom")

    # Bold median trend lines connecting the 4 SOD levels
    axc.plot(xpos - 0.08, med_c_list, color=C_R2_DK, lw=2.0, marker="o", ms=5.8,
             mfc=C_R2, mec="white", mew=0.8, zorder=6, label="Closed + SOD (100% < 5 mg L$^{-1}$)")
    axc.plot(xpos + 0.08, med_o_list, color=C_R1_DK, lw=2.0, ls="--", marker="s", ms=5.5,
             mfc=C_R1, mec="white", mew=0.8, zorder=6, label="Open reaeration + heat (30 d: 72.5–77.5% < 5)")

    ob_n = metrics["open_reaeration_bound_verification"]["total_protocol_simulations_checked"]
    axc.text(0.03, 0.03,
             f"Eq. (10): 0 / {ob_n:,} forced runs exceeded",
             transform=axc.transAxes, fontsize=6.5, fontweight="bold", color=C_R2_DK,
             va="bottom", ha="left",
             bbox=dict(boxstyle="round,pad=0.24", fc=C_R2_LT, ec=C_R2, lw=0.75), zorder=7)

    axc.set_xticks(xpos)
    axc.set_xticklabels([f"{s:.1f}" for s in sods], fontsize=8.0, fontweight="bold")
    axc.set_xlim(-0.52, 3.55)
    axc.set_ylim(-3.60, 5.45)
    axc.set_xlabel("Sediment oxygen demand (g O$_2$ m$^{-2}$ d$^{-1}$)")
    axc.set_ylabel("Shift vs. local bound $O_{\\mathrm{FV}} - O_{\\mathrm{loc}}^*$ (mg L$^{-1}$)")
    axc.legend(loc="upper center", bbox_to_anchor=(0.50, 0.995), fontsize=6.4, frameon=True,
               facecolor="white", edgecolor=C_GRID, framealpha=0.96, ncol=1)
    panel_header(axc, "(c)", "SOD deepens deficit; open bound holds",
                 "30-day split-violin distributions ($n = 60$ lakes per condition)",
                 y_title=1.065, y_sub=1.018)

    save_fig(fig, "fig4_pde_verification_and_sod_stress")


# ==============================================================================
# FIGURE 5: 2-PANEL MANAGEMENT IMPACT (DIVERGING LOLLIPOP + O2 BUDGET RIDGES)
# ==============================================================================

def make_fig5(df_p1, metrics):
    fig = plt.figure(figsize=(12.4, 4.9))
    gs = GridSpec(1, 2, width_ratios=[1.08, 1.10], wspace=0.33,
                  left=0.105, right=0.975, top=0.815, bottom=0.145)

    # --- Panel (a): Diverging Mirror Lollipop Chart (Rule disagrees | Omitted) ---
    axb = fig.add_subplot(gs[0])
    nb = metrics["feasibility_co_headline"]["paraboloid_p1.0"]["null_benchmarks"]
    rules = [
        ("Osgood Index Heuristic (OI < 6)",             "Osgood Index\n(OI < 6)"),
        ("Whole-Lake Oxygen Only (O_lake>=Oc)",         "Whole-Lake DO\n($\\bar{O}_{\\mathrm{lake}} \\geq 5$)"),
        ("Whole-Lake Mean (T_lake<=Tc & O_lake>=Oc)",   "Whole-Lake Mean\n($\\bar{T}\\leq 18, \\bar{O}\\geq 5$)"),
        ("Unconstrained Global Mixing (O_glob*>=Oc)",   "Global Blend\n($O_{\\mathrm{glob}}^* \\geq 5$)"),
    ]
    yp = np.arange(len(rules), dtype=float)

    # Subtle opposing tinted halves
    axb.axvspan(-104, 0, color=C_R2_LT, alpha=0.35, zorder=0)
    axb.axvspan(0, 108, color=C_R1_LT, alpha=0.35, zorder=0)
    axb.axvline(0.0, color=C_INK, lw=1.4, zorder=3)
    for gx in (-75, -50, -25, 25, 50, 75):
        axb.axvline(gx, color="white", lw=0.75, zorder=0.5)

    for i, (k, lbl) in enumerate(rules):
        fdr = float(nb[k]["FDR_pct_of_approved_that_fail"])
        fnr = float(nb[k]["FNR_pct_of_mixable_missed"])
        # Left arm: Rule approves, locally excluded (FDR)
        if fdr > 0:
            axb.plot([0, -fdr], [i, i], color=C_R2, lw=2.9, solid_capstyle="round", zorder=4)
        axb.scatter([-fdr], [i], s=110, color=C_R2, edgecolor="white", lw=1.0, zorder=5)
        axb.text(-fdr - 3.6, i, f"{fdr:.1f}%", va="center", ha="right",
                 fontsize=7.8, fontweight="bold", color=C_R2_DK)
        # Right arm: Regime I viable profiles omitted (FNR)
        if fnr > 0:
            axb.plot([0, fnr], [i, i], color=C_R1, lw=2.9, solid_capstyle="round", zorder=4)
        axb.scatter([fnr], [i], s=110, color=C_R1, edgecolor="white", lw=1.0, zorder=5)
        axb.text(fnr + 3.6, i, f"{fnr:.1f}%", va="center", ha="left",
                 fontsize=7.8, fontweight="bold", color=C_R1_DK)

    # Top column directive labels (precision wording)
    axb.text(-52, 3.56, "← Rule approves,\nlocally excluded (%)", ha="center", va="bottom",
             fontsize=7.2, fontweight="bold", color=C_R2_DK)
    axb.text(54, 3.56, "Regime I viable\nprofiles omitted (%) →", ha="center", va="bottom",
             fontsize=7.2, fontweight="bold", color=C_R1_DK)

    axb.set_yticks(yp)
    axb.set_yticklabels([r[1] for r in rules], fontsize=7.9, fontweight="bold")
    axb.set_xlim(-104, 108)
    axb.set_ylim(-0.62, 4.18)
    axb.set_xticks([-75, -50, -25, 0, 25, 50, 75])
    axb.set_xticklabels(["75", "50", "25", "0%", "25", "50", "75"], fontsize=7.8)
    axb.spines["top"].set_visible(False)
    axb.spines["right"].set_visible(False)
    axb.spines["left"].set_visible(False)
    axb.tick_params(axis="y", length=0, pad=6)
    axb.set_xlabel("Disagreement rate vs. local bound (%)")
    panel_header(axb, "(a)", "Conventional rules miss local exclusions or viable lakes",
                 "Conventional screening rules vs. local bound $O_{\\mathrm{loc}}^*$ ($n = 811$ profiles)",
                 y_title=1.080, y_sub=1.022)

    # --- Panel (b): Log-Scale O2 Inventory Floor Density Ridges + Lorenz Inset ---
    axc = fig.add_subplot(gs[1])
    style_axis(axc)
    o2_meta = metrics["feasibility_co_headline"]["paraboloid_p1.0"]["oxygen_budget"]
    infeas = df_p1[df_p1["regime"].isin(["Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"])].dropna(subset=["M_O2_min_kg"])
    r2_l = np.log10(np.maximum(infeas.loc[infeas["regime"] == "Regime_II_Inaccessible_Reversal", "M_O2_min_kg"].values, 1.0))
    r3_l = np.log10(np.maximum(infeas.loc[infeas["regime"] == "Regime_III_Global_Deficit", "M_O2_min_kg"].values, 1.0))

    xg = np.linspace(0.5, 6.3, 260)
    d2 = gaussian_kde(r2_l, bw_method=0.30)(xg)
    d3 = gaussian_kde(r3_l, bw_method=0.30)(xg)
    d2_n = d2 / d2.max() * 0.90
    d3_n = d3 / d3.max() * 0.90
    base_r3, base_r2 = 0.0, 0.56

    axc.axhline(base_r3, color=C_GRID, lw=0.7, zorder=0)
    axc.axhline(base_r2, color=C_GRID, lw=0.7, zorder=0)

    axc.fill_between(xg, base_r2, base_r2 + d2_n, color=C_R2, alpha=0.45, zorder=2)
    axc.plot(xg, base_r2 + d2_n, color=C_R2, lw=1.9, zorder=3)
    axc.fill_between(xg, base_r3, base_r3 + d3_n, color=C_R3, alpha=0.48, zorder=4)
    axc.plot(xg, base_r3 + d3_n, color=C_R3, lw=1.9, zorder=5)

    med2 = o2_meta["median_M_O2_min_kg_R2"]
    med3 = o2_meta["median_M_O2_min_kg_R3"]
    med_all = o2_meta["median_M_O2_min_kg_all_infeas"]
    med_kgha = o2_meta["median_M_O2_kgha_all_infeas"]

    axc.plot([np.log10(med2), np.log10(med2)], [base_r2, base_r2 + np.interp(np.log10(med2), xg, d2_n)],
             color=C_R2_DK, lw=1.6, ls="-", zorder=6)
    axc.plot([np.log10(med3), np.log10(med3)], [base_r3, base_r3 + np.interp(np.log10(med3), xg, d3_n)],
             color=C_R3_DK, lw=1.6, ls="-", zorder=6)
    axc.axvline(np.log10(med_all), color=C_INK, lw=1.25, ls="--", zorder=1)

    axc.text(0.56, base_r2 + 0.62, f"Regime II ($n={len(r2_l)}$)\nmedian {med2:,.0f} kg",
             fontsize=7.0, fontweight="bold", color=C_R2_DK, va="center",
             bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.76), zorder=7)
    axc.text(0.56, base_r3 + 0.25, f"Regime III ($n={len(r3_l)}$)\nmedian {med3:,.0f} kg",
             fontsize=7.0, fontweight="bold", color=C_R3_DK, va="center",
             bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.76), zorder=7)
    axc.text(np.log10(med_all), 1.63, f"All visits med.\n{med_all:,.0f} kg ({med_kgha:.1f} kg ha$^{{-1}}$)",
             fontsize=6.6, fontweight="bold", color=C_INK, ha="center", va="bottom",
             bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C_GRID, lw=0.65), zorder=7)

    axc.set_xticks([1, 2, 3, 4, 5, 6])
    axc.set_xticklabels(["10 kg", "100 kg", "1 t", "10 t", "100 t", "1 kt"], fontsize=7.8)
    axc.set_yticks([])
    axc.spines["left"].set_color(C_MUTED)
    axc.spines["left"].set_linewidth(0.7)
    axc.set_ylabel("Relative density", fontsize=8.4, labelpad=6)
    axc.set_xlim(0.45, 6.35)
    axc.set_ylim(-0.04, 1.98)
    axc.set_xlabel("Ideal net DO inventory floor $M_{\\mathrm{O_2,min}}$ (log scale)")
    panel_header(axc, "(b)", "A few large reservoirs dominate O$_2$ demand",
                 f"Offset log-density ridges ($N = {o2_meta['n_infeasible_visits_with_area']}$ excluded visits) & Lorenz inset",
                 y_title=1.080, y_sub=1.022)

    # Inset Lorenz / Pareto Concentration Curve on 309 unique latest-visit excluded lakes
    df_u = df_p1.sort_values(["unique_id", "cycle", "visit_no"]).drop_duplicates(subset=["unique_id"], keep="last")
    ex_u = df_u[df_u["regime"].isin(["Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"])].dropna(subset=["M_O2_min_kg"])
    vals_u = np.sort(ex_u["M_O2_min_kg"].values)[::-1]
    cum_o2 = np.concatenate([[0.0], np.cumsum(vals_u) / vals_u.sum() * 100.0])
    cum_lk = np.linspace(0.0, 100.0, len(cum_o2))
    top5_pct = float(cum_o2[5])
    top5_x = float(cum_lk[5])
    tot_t = float(vals_u.sum() / 1000.0)

    ax_lz = axc.inset_axes([0.565, 0.545, 0.425, 0.41])
    ax_lz.set_facecolor("white")
    ax_lz.fill_between(cum_lk, cum_lk, cum_o2, color=C_R3, alpha=0.16, zorder=1)
    ax_lz.plot([0, 100], [0, 100], color=C_BORDER, lw=0.9, ls="--", zorder=1)
    ax_lz.plot(cum_lk, cum_o2, color=C_R3, lw=2.0, zorder=3)
    ax_lz.scatter([top5_x], [top5_pct], s=36, color=C_R2, edgecolor="white", lw=0.8, zorder=4)
    ax_lz.annotate(f"Top 5 lakes\n= {top5_pct:.1f}%",
                   xy=(top5_x, top5_pct), xytext=(22, 60),
                   fontsize=6.3, fontweight="bold", color=C_R2_DK,
                   arrowprops=dict(arrowstyle="->", color=C_R2, lw=0.9, shrinkB=2))
    ax_lz.set_xlim(0, 100)
    ax_lz.set_ylim(0, 104)
    ax_lz.set_xticks([0, 50, 100])
    ax_lz.set_yticks([0, 50, 100])
    ax_lz.tick_params(labelsize=6.0, length=2.0, width=0.6)
    ax_lz.set_xlabel("% of lakes (ranked)", fontsize=6.1, labelpad=1.5)
    ax_lz.set_ylabel("% of O$_2$", fontsize=6.1, labelpad=1.0)
    ax_lz.set_title(f"Lorenz ($n={len(ex_u)}$, {tot_t:,.0f} t)", fontsize=6.5, fontweight="bold",
                    color=C_INK, pad=2.5)
    for sp in ("left", "bottom"):
        ax_lz.spines[sp].set_color(C_MUTED)
        ax_lz.spines[sp].set_linewidth(0.65)
    ax_lz.spines["top"].set_visible(False)
    ax_lz.spines["right"].set_visible(False)

    save_fig(fig, "fig5_climate_warming_and_oxygen_budget")


# ==============================================================================
# SI FIGURE S1: CLIMATE WARMING SENSITIVITY (STANDALONE)
# ==============================================================================

def make_figS1(metrics):
    fig, ax = plt.subplots(figsize=(7.9, 5.15))
    fig.subplots_adjust(left=0.10, right=0.88, top=0.82, bottom=0.20)
    style_axis(ax)

    w_unif = metrics["climate_warming_counterfactuals"]["uniform"]
    w_unif_fix = metrics["climate_warming_counterfactuals"]["uniform_fixed_do"]
    w_epi_fix = metrics["climate_warming_counterfactuals"]["epilimnion_amplified_fixed_do"]
    dTs = np.array([r["delta_T_C"] for r in w_unif], dtype=float)

    adeq = np.array([r["Already_Adequate"] for r in w_unif], dtype=float)
    r1 = np.array([r["Regime_I_Mixable"] for r in w_unif], dtype=float)
    r2 = np.array([r["Regime_II_Inaccessible_Reversal"] for r in w_unif], dtype=float)
    r3 = np.array([r["Regime_III_Global_Deficit"] for r in w_unif], dtype=float)
    tot = adeq + r1 + r2 + r3

    h_a1 = ax.fill_between(dTs, 0, adeq, color=C_ADEQ, alpha=0.62, edgecolor="white", lw=0.7, label="Adequate refuge")
    h_a2 = ax.fill_between(dTs, adeq, adeq + r1, color=C_R1, alpha=0.66, edgecolor="white", lw=0.7, label="Regime I (not excluded)")
    h_a3 = ax.fill_between(dTs, adeq + r1, adeq + r1 + r2, color=C_R2, alpha=0.72, edgecolor="white", lw=0.7, label="Regime II (reversal)")
    h_a4 = ax.fill_between(dTs, adeq + r1 + r2, tot, color=C_R3, alpha=0.78, edgecolor="white", lw=0.7, label="Regime III (deficit)")

    for dt in dTs:
        ax.axvline(dt, color="white", lw=0.75, alpha=0.55, zorder=2)

    # Vertical dimension bracket showing -27.9% total cold-water refuge visits (shifted clear of right-side endpoint labels)
    pct_drop = 100.0 * (tot[-1] - tot[0]) / tot[0]
    ax.plot([dTs[-1], dTs[-1] + 0.44], [tot[0], tot[0]], color=C_INK, lw=0.85, ls=":")
    ax.plot([dTs[-1], dTs[-1] + 0.44], [tot[-1], tot[-1]], color=C_INK, lw=0.85, ls=":")
    ax.annotate("", xy=(dTs[-1] + 0.40, tot[-1]), xytext=(dTs[-1] + 0.40, tot[0]),
                arrowprops=dict(arrowstyle="<->", color=C_INK, lw=1.35))
    ax.text(dTs[-1] + 0.46, 0.5 * (tot[0] + tot[-1]), f"{pct_drop:.1f}%\nvisits",
            fontsize=7.3, fontweight="bold", color=C_INK, va="center", ha="left")

    # Right axis: all 3 excluded-share sensitivity curves with crystal-clear legend + endpoint values
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(C_MUTED)
    ax2.spines["right"].set_linewidth(0.75)

    imp_u = [r["pct_impossible_of_hyp"] for r in w_unif]
    imp_uf = [r["pct_impossible_of_hyp"] for r in w_unif_fix]
    imp_ef = [r["pct_impossible_of_hyp"] for r in w_epi_fix]

    l1, = ax2.plot(dTs, imp_u, color=C_INK, lw=2.3, marker="o", ms=5.8, mec="white", mew=0.75, zorder=6,
                   label=f"Uniform + sol.-scaled DO: {imp_u[-1]:.1f}%")
    l2, = ax2.plot(dTs, imp_uf, color=C_OCHRE, lw=1.95, ls="--", marker="s", ms=5.3, mec="white", mew=0.75, zorder=5,
                   label=f"Uniform fixed-DO: {imp_uf[-1]:.1f}%")
    l3, = ax2.plot(dTs, imp_ef, color="#556677", lw=1.7, ls=":", marker="^", ms=5.6, mec="white", mew=0.7, zorder=4,
                   label=f"Epi-amplified fixed-DO: {imp_ef[-1]:.1f}%")

    # Baseline and crisp right-of-marker endpoint tags (ZERO line overlap!)
    ax2.text(dTs[0] + 0.05, imp_u[0] + 1.05, f"{imp_u[0]:.1f}%", fontsize=7.0, fontweight="bold",
             color=C_INK, va="bottom",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90), zorder=8)
    ax2.text(dTs[-1] + 0.07, imp_u[-1], f"{imp_u[-1]:.1f}%", fontsize=6.9, fontweight="bold",
             color=C_INK, ha="left", va="center",
             bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.94), zorder=8)
    ax2.text(dTs[-1] + 0.07, imp_uf[-1], f"{imp_uf[-1]:.1f}%", fontsize=6.8, fontweight="bold",
             color=C_OCHRE_DK, ha="left", va="center",
             bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.94), zorder=8)
    ax2.text(dTs[-1] + 0.07, imp_ef[-1] - 0.12, f"{imp_ef[-1]:.1f}%", fontsize=6.8, fontweight="bold",
             color="#425261", ha="left", va="center",
             bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.94), zorder=8)

    # Direct band labels
    ax.text(0.10, 290, "Adequate", fontsize=7.4, fontweight="bold", color="white", va="center")
    ax.text(0.10, 810, "R I", fontsize=7.4, fontweight="bold", color="white", va="center")
    ax.text(0.10, 1068, "R II", fontsize=7.1, fontweight="bold", color="white", va="center")
    ax.text(0.10, 1295, "R III", fontsize=7.4, fontweight="bold", color="white", va="center")

    ax.set_xticks(dTs)
    ax.set_xticklabels([f"+{int(d)}°C" for d in dTs], fontsize=8.4, fontweight="bold")
    ax.set_xlim(-0.08, 3.80)
    ax.set_ylim(0, 1880)
    ax2.set_ylim(49, 73.5)
    ax2.set_yticks([50, 55, 60, 65, 70])
    ax2.tick_params(axis="y", colors=C_INK, labelsize=7.9)
    ax.set_xlabel("Warming perturbation ($\\Delta T$)", fontsize=9.0)
    ax.set_ylabel("Cold-water refuge lake visits ($N$)", fontsize=9.0)
    ax2.set_ylabel("Excluded share of hypoxic (%)", color=C_INK, fontsize=8.8)

    # Crystal-clear legend for all 3 excluded-share lines inside upper-left open area
    ax2.legend(handles=[l1, l2, l3], loc="upper left", bbox_to_anchor=(0.015, 0.99),
               fontsize=7.3, frameon=True, facecolor="white", edgecolor=C_GRID,
               framealpha=0.95, title="Excluded share at +3 °C (lines)",
               title_fontproperties={"size": 7.1, "weight": "bold"})

    # Clean horizontal area-band legend below x-axis
    fig.legend(handles=[h_a1, h_a2, h_a3, h_a4], loc="lower center",
               bbox_to_anchor=(0.49, 0.02), ncol=4, fontsize=7.5, frameon=False,
               columnspacing=1.4, handlelength=1.4)

    panel_header(ax, "Fig. S1", "Warming shrinks cold-water refuges and raises local exclusion",
                 "Area streams = count (uniform + sol.-scaled DO); lines = 3 counterfactual warming scenarios ($p = 1$, $v_B = 20\\%$)",
                 y_title=1.080, y_sub=1.022)

    save_fig(fig, "figS1_climate_warming_sensitivity")


# ==============================================================================
# FIGURE 6: 2D KDE CONTOUR DECISION MAP + NATURE-GRADE RAINCLOUD PLOTS
# ==============================================================================

def make_fig6(df_p1, metrics):
    hyp = df_p1[df_p1["regime"].isin([
        "Regime_I_Mixable", "Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"
    ])].copy()
    hyp["x_loc"] = hyp["O_loc"] - 5.0
    hyp["y_glob"] = hyp["O_glob"] - 5.0

    fig = plt.figure(figsize=(15.4, 5.85))
    gs = GridSpec(1, 2, width_ratios=[1.20, 1.22], wspace=0.25,
                  left=0.052, right=0.975, top=0.84, bottom=0.125)

    # --- Panel (a): 2D Pre-Engineering Triage Phase Map + KDE Contours ---
    ax = fig.add_subplot(gs[0])

    # Soft quadrant tints
    ax.fill_between([0, 10.6], [0, 10.6], [16.0, 16.0], color=C_R1_LT, alpha=0.58, zorder=0)
    ax.fill_between([-5.6, 0], [0, 0], [16.0, 16.0], color=C_R2_LT, alpha=0.62, zorder=0)
    ax.fill_between([-5.6, 0], [-7.2, 0], [0, 0], color=C_R3_LT, alpha=0.62, zorder=0)
    ax.fill_between([-5.6, 10.6], [-7.2, -7.2], [-5.6, 10.6],
                    color="#EEF1F4", hatch="///", edgecolor="#CFD7DF", alpha=0.72, zorder=0)

    ax.plot([-5.6, 10.6], [-5.6, 10.6], color=C_MUTED, lw=0.9, ls=":", zorder=1)
    # ±0.5 mg/L operational bathymetry decision grey zone
    gz_pct = metrics["decision_gray_zone_summary"]["paraboloid_p1.0"]["all_cold_hypoxic"]["grey_zone_total_4.5_to_5.5_pct"]
    ax.axvspan(-0.5, 0.5, color=C_SAND, alpha=0.52, zorder=0.8)
    ax.axvline(-0.5, color="#B29668", lw=0.75, ls="--", alpha=0.82, zorder=1.6)
    ax.axvline(0.5, color="#B29668", lw=0.75, ls="--", alpha=0.82, zorder=1.6)
    ax.axvline(0.0, color=C_INK, lw=1.35, ls="--", zorder=2)
    ax.axhline(0.0, color=C_INK, lw=1.35, ls="--", zorder=2)

    # 2D KDE contour isolines around each regime cloud (pure vector contours, gently smoothed)
    gx = np.linspace(-5.2, 10.2, 95)
    gy = np.linspace(-6.5, 15.6, 95)
    GX, GY = np.meshgrid(gx, gy)
    grid_pts = np.vstack([GX.ravel(), GY.ravel()])

    for reg, col, mk, sz, lab in [
        ("Regime_I_Mixable",               C_R1, "o", 17, "Regime I · Not excluded ($n=363$)"),
        ("Regime_II_Inaccessible_Reversal",C_R2, "D", 22, "Regime II · Reversal ($n=151$)"),
        ("Regime_III_Global_Deficit",      C_R3, "^", 19, "Regime III · Deficit ($n=297$)"),
    ]:
        sub = hyp[hyp["regime"] == reg]
        xs, ys = sub["x_loc"].values, sub["y_glob"].values
        kde = gaussian_kde(np.vstack([xs, ys]), bw_method=0.48)
        Z = kde(grid_pts).reshape(GX.shape)
        # Compute 42% & 78% highest-density contour levels
        zf_sort = np.sort(Z.ravel())[::-1]
        csum = np.cumsum(zf_sort) / zf_sort.sum()
        levs = sorted([
            float(zf_sort[np.searchsorted(csum, 0.78)]),
            float(zf_sort[np.searchsorted(csum, 0.42)]),
        ])
        ax.contour(GX, GY, Z, levels=levs, colors=[col], linewidths=[0.80, 1.20],
                   alpha=0.58, zorder=3)
        ax.scatter(xs, ys, s=sz, c=col, marker=mk, edgecolor="white", lw=0.28,
                   alpha=0.72, zorder=4, label=lab)

    # Ringed emblematic NV / WA / TN anchors
    emb = metrics["emblematic_lakes"]
    for rk, col, txt, dx, dy in [
        ("Regime_I",   C_R1_DK, "NV", 1.25, -1.25),
        ("Regime_II",  C_R2_DK, "WA", -1.55, 1.15),
        ("Regime_III", C_R3_DK, "TN", 1.00, -1.35),
    ]:
        ex = emb[rk]["O_loc"] - 5.0
        ey = emb[rk]["O_glob"] - 5.0
        ax.scatter([ex], [ey], s=110, facecolors="none", edgecolors=C_INK, lw=1.6, zorder=6)
        ax.annotate(txt, xy=(ex, ey), xytext=(ex + dx, ey + dy), fontsize=7.8,
                    fontweight="bold", color=C_INK,
                    arrowprops=dict(arrowstyle="->", color=C_INK, lw=1.0), zorder=7)

    # Clean decision directive banners + Grey Zone callout
    ax.text(0.85, 15.40, "REGIME I · NOT EXCLUDED\nRetain partial mixing for appraisal",
            ha="left", va="top", fontsize=6.6, fontweight="bold", color=C_R1_DK,
            bbox=dict(boxstyle="round,pad=0.26", fc="white", ec=C_R1, alpha=0.95, lw=0.9))
    ax.text(-5.30, 15.40, "REGIME II · EXCLUSION FLAG\nEvaluate bypass or pure-O$_2$ HOx",
            ha="left", va="top", fontsize=6.5, fontweight="bold", color=C_R2_DK,
            bbox=dict(boxstyle="round,pad=0.26", fc="white", ec=C_R2, alpha=0.95, lw=0.9))
    ax.text(-5.30, -6.70, "REGIME III · GLOBAL DEFICIT\nHOx ($M_{\\mathrm{O_2,min}}$) + load control",
            ha="left", va="bottom", fontsize=6.5, fontweight="bold", color=C_R3_DK,
            bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=C_R3, alpha=0.95, lw=0.9))
    ax.annotate(f"Gray Zone ($\\pm 0.5$ mg L$^{{-1}}$)\nRe-survey bathymetry ({gz_pct:.1f}%)",
                xy=(0.0, 8.6), xytext=(0.0, 11.45),
                ha="center", va="center", fontsize=6.2, fontweight="bold", color=C_OCHRE_DK,
                arrowprops=dict(arrowstyle="->", color="#9D7D47", lw=0.85),
                bbox=dict(boxstyle="round,pad=0.24", fc=C_SAND_LT, ec="#B29668", lw=0.85, alpha=0.96), zorder=7)
    ax.text(6.6, -1.8, "Unattainable\n($O_{\\mathrm{glob}}^* < O_{\\mathrm{loc}}^*$)",
            ha="center", va="center", fontsize=7.7, color=C_MUTED, style="italic")

    ax.set_xlim(-5.6, 10.4)
    ax.set_ylim(-7.2, 16.0)
    ax.set_xlabel("Local mixing margin $O_{\\mathrm{loc}}^* - O_c$ (mg L$^{-1}$)")
    ax.set_ylabel("Global mixing margin $O_{\\mathrm{glob}}^* - O_c$ (mg L$^{-1}$)")
    ax.legend(loc="lower right", fontsize=7.0, frameon=True, facecolor="white",
              edgecolor=C_GRID, framealpha=0.96)
    style_axis(ax)
    panel_header(ax, "(a)", "Operational pre-engineering triage phase map",
                 "811 hypoxic cold-water visits with 42% & 78% 2D KDE contour isolines",
                 y_title=1.065, y_sub=1.018)

    # --- Panels (b)-(d): Nature-Grade Raincloud Plots ---
    gs_r = gs[1].subgridspec(1, 3, wspace=0.40)
    st = metrics["statistical_tests_p1"]
    driver_specs = [
        ("profile_max_depth_m", "Max depth $z_{\\max}$ (m)",     True,  "(b)"),
        ("delta_t",             "Stratification $\\Delta T$ ($^\\circ$C)", False, "(c)"),
        ("ptl_ugl",             "Total P ($\\mu$g L$^{-1}$)",    True,  "(d)"),
    ]
    regs_ord = ["Regime_I_Mixable", "Regime_II_Inaccessible_Reversal", "Regime_III_Global_Deficit"]
    cols_ord = [C_R1, C_R2, C_R3]
    cols_dk  = [C_R1_DK, C_R2_DK, C_R3_DK]
    short_ord = ["I", "II", "III"]
    rng = np.random.default_rng(12)

    for idx_d, (col_name, ylab, use_log, tag) in enumerate(driver_specs):
        axd = fig.add_subplot(gs_r[idx_d])
        style_axis(axd, grid_axis="y")

        for k, (r_key, col, col_dk) in enumerate(zip(regs_ord, cols_ord, cols_dk)):
            vals = hyp.loc[hyp["regime"] == r_key, col_name].dropna().values
            if use_log:
                vals = vals[vals > 0]
                tvals = np.log10(vals)
            else:
                tvals = vals

            # 1) Right half-violin KDE (drawn in log10 space if log axis!)
            lo, hi = np.percentile(tvals, [0.5, 99.5])
            pad = 0.08 * (hi - lo)
            tg = np.linspace(lo - pad, hi + pad, 140)
            dens = gaussian_kde(tvals, bw_method=0.32)(tg)
            dens = dens / dens.max() * 0.34
            yg_plot = 10.0 ** tg if use_log else tg
            axd.fill_betweenx(yg_plot, k + 0.06, k + 0.06 + dens,
                              color=col, alpha=0.45, edgecolor=col, lw=0.85, zorder=2)

            # 2) Whiskers (10th–90th), slim IQR box, median dot & line
            p10, q25, q50, q75, p90 = np.percentile(vals, [10, 25, 50, 75, 90])
            axd.plot([k, k], [p10, p90], color=col_dk, lw=1.1, zorder=3)
            box_h = q75 - q25
            axd.add_patch(patches.Rectangle((k - 0.055, q25), 0.11, box_h,
                                            facecolor="white", edgecolor=col_dk, lw=1.0, zorder=4))
            axd.plot([k - 0.055, k + 0.055], [q50, q50], color=C_INK, lw=1.8, zorder=5)
            axd.scatter([k], [q50], s=18, color=col_dk, edgecolor="white", lw=0.5, zorder=6)

            # 3) Jittered raindrop points on left side
            xj = k - 0.22 + rng.uniform(-0.12, 0.10, size=len(vals))
            axd.scatter(xj, vals, s=5.5, color=col, alpha=0.30, edgecolor="none", zorder=1)

        if use_log:
            axd.set_yscale("log")
            if col_name == "profile_max_depth_m":
                axd.set_yticks([5, 10, 20, 40, 80])
                axd.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
                axd.set_ylim(2.3, 98)
            else:
                axd.set_yticks([5, 10, 25, 50, 100, 250])
                axd.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
                axd.set_ylim(1.75, 480)
        else:
            axd.set_ylim(2.6, 29.0)

        pval = st[col_name]["kruskal_p"]
        p_txt = "$p < 10^{-4}$" if pval < 1e-4 else f"$p = {pval:.3f}$"
        short_titles = {"profile_max_depth_m": "Max depth", "delta_t": "Stratification", "ptl_ugl": "Total P"}
        axd.set_xticks([0, 1, 2])
        axd.set_xticklabels(short_ord, fontweight="bold", fontsize=8.4)
        axd.set_xlim(-0.50, 2.52)
        axd.set_xlabel("Regime", fontsize=8.0)
        axd.set_ylabel(ylab, fontsize=8.2)
        panel_header(axd, tag, short_titles[col_name], f"Kruskal–Wallis · {p_txt}",
                     y_title=1.065, y_sub=1.018)

    save_fig(fig, "fig6_operational_jem_decision_chart")


def main():
    prof = pd.read_csv(os.path.join(PROC_DIR, "nla_profiles_clean.csv"))
    df_p1 = pd.read_csv(os.path.join(RESULTS_DIR, "nla_feasibility_paraboloid_p1.0.csv"))
    grid_df = pd.read_csv(os.path.join(RESULTS_DIR, "sensitivity_grid_48cells.csv"))
    pde_df = pd.read_csv(os.path.join(RESULTS_DIR, "pde_verification_runs.csv"))
    sod_det = pd.read_csv(os.path.join(RESULTS_DIR, "sod_stress_details.csv"))
    tight_df = pd.read_csv(os.path.join(RESULTS_DIR, "pde_lake_tightness_by_protocol.csv"))
    with open(os.path.join(RESULTS_DIR, "verified_metrics.json")) as f:
        metrics = json.load(f)

    print("Generating 6 main editorial figures + SI Fig. S1 (PNG + SVG + PDF triplets)...")
    make_fig1(prof, metrics)
    make_fig2(df_p1, metrics)
    make_fig3(grid_df, metrics)
    make_fig4(pde_df, sod_det, tight_df, metrics)
    make_fig5(df_p1, metrics)
    make_fig6(df_p1, metrics)
    make_figS1(metrics)
    print("All 7 quantitative figure triplets generated successfully!")


if __name__ == "__main__":
    main()
