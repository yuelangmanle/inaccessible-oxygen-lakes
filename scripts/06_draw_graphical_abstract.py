#!/usr/bin/env python3
"""
06_draw_graphical_abstract.py
Programmatically generates the vector Graphical Abstract (1680 x 680) using
native SVG geometry (<path>, <rect>, <circle>, <line>, <polygon>, <text>).

Exports:
  - figures/graphical_abstract.svg  (editable vector SVG, viewBox 0 0 1680 680)
  - figures/graphical_abstract.pdf  (vector PDF, when LibreOffice is installed)
  - figures/graphical_abstract.png  (300 DPI PNG, when Poppler is installed)
"""

import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = BASE_DIR / "figures"
os.makedirs(FIG_DIR, exist_ok=True)

# Flat editorial color palette
C = {
    "bg":        "#FFFFFF",
    "ink":       "#263541",  # crisp slate-ink strokes & primary text
    "muted":     "#526370",  # muted secondary slate text
    "rule":      "#D3DAE0",  # subtle panel dividers
    "foot_rule": "#DFE4E8",  # subtle footer rule
    "card_fill": "#F5F7F9",  # callout box tint
    "card_line": "#D8DFE5",  # callout box border
    "coral":     "#E0907A",  # warm, O2-rich surface
    "sand":      "#E6DEC8",  # warm, O2-poor barrier
    "blue":      "#4A7D9B",  # cold hypoxic refuge
    "teal":      "#3B8595",  # oxygenated teal refuge
    "rose":      "#BC7D7C",  # warm/diluted failed-mix refuge
    "rock":      "#D7DCE0",  # basin rock wall
    "pipe_fill": "#EEF2F5",  # bypass pipe interior
    "alert":     "#C85A32",  # terracotta alert / Regime II / X mark
    "check":     "#2A8C7C",  # teal checkmark / Regime III
    "r1_blue":   "#356585",  # Regime I heading blue
    "bubble_lt": "#D2EAEE",  # pale-teal micro-bubble
}

FONT = "Helvetica, Arial, 'Liberation Sans', 'DejaVu Sans', sans-serif"


def parabola_hw(y, y_surf, y_bed, hw_surf):
    """Exact paraboloidal cross-section half-width at depth y."""
    frac = max(0.0, (y_bed - y) / (y_bed - y_surf))
    return hw_surf * math.sqrt(frac)


def parabola_band_path(cx, y_surf, y_bed, hw_surf, y0, y1, n=36):
    """Closed SVG polygon path for the horizontal slice [y0, y1] inside a parabola."""
    pts = []
    # Left wall descending from y0 to y1
    for i in range(n + 1):
        y = y0 + (y1 - y0) * (i / n)
        pts.append((cx - parabola_hw(y, y_surf, y_bed, hw_surf), y))
    # Right wall ascending from y1 to y0
    for i in range(n, -1, -1):
        y = y0 + (y1 - y0) * (i / n)
        pts.append((cx + parabola_hw(y, y_surf, y_bed, hw_surf), y))
    d = f"M {pts[0][0]:.2f},{pts[0][1]:.2f} " + " ".join(
        f"L {x:.2f},{y:.2f}" for x, y in pts[1:]
    ) + " Z"
    return d


def basin_wall_path(cx, x_left, x_right, y_wall_top, y_wall_bot, y_surf, y_bed, hw_surf):
    """Rock basin cross-section around a paraboloidal lake cavity."""
    # Exact single quadratic Bezier parabola from right rim to left rim:
    # control point (cx, 2*y_bed - y_surf) passes exactly through (cx, y_bed).
    q_cy = 2.0 * y_bed - y_surf
    return (
        f"M {x_left:.2f},{y_wall_top:.2f} "
        f"L {cx - hw_surf:.2f},{y_wall_top:.2f} "
        f"L {cx - hw_surf:.2f},{y_surf:.2f} "
        f"Q {cx:.2f},{q_cy:.2f} {cx + hw_surf:.2f},{y_surf:.2f} "
        f"L {cx + hw_surf:.2f},{y_wall_top:.2f} "
        f"L {x_right:.2f},{y_wall_top:.2f} "
        f"L {x_right:.2f},{y_wall_bot:.2f} "
        f"L {x_left:.2f},{y_wall_bot:.2f} Z"
    )


def arrow_head_polygon(x_tip, y_tip, angle_rad, length=10.0, half_width=5.0, fill="#263541"):
    """Crisp triangular arrowhead polygon pointing along angle_rad toward (x_tip, y_tip)."""
    bx = x_tip - length * math.cos(angle_rad)
    by = y_tip - length * math.sin(angle_rad)
    px = -math.sin(angle_rad) * half_width
    py = math.cos(angle_rad) * half_width
    return (
        f'<polygon points="{x_tip:.2f},{y_tip:.2f} '
        f'{bx + px:.2f},{by + py:.2f} {bx - px:.2f},{by - py:.2f}" '
        f'fill="{fill}" stroke="none"/>'
    )


def straight_arrow(x0, y0, x1, y1, color="#263541", width=2.8, head_len=10.0, head_hw=5.2,
                   halo=None, halo_width=None):
    """Straight arrow with explicit polygon arrowhead and optional under-stroke halo."""
    ang = math.atan2(y1 - y0, x1 - x0)
    # Shorten shaft slightly so flat cap sits cleanly inside arrowhead base
    sx1 = x1 - (head_len * 0.72) * math.cos(ang)
    sy1 = y1 - (head_len * 0.72) * math.sin(ang)
    parts = []
    if halo:
        hw = halo_width if halo_width is not None else width + 2.6
        hx0 = x0 - 1.0 * math.cos(ang)
        hy0 = y0 - 1.0 * math.sin(ang)
        parts.append(
            f'<line x1="{hx0:.2f}" y1="{hy0:.2f}" x2="{sx1:.2f}" y2="{sy1:.2f}" '
            f'stroke="{halo}" stroke-width="{hw:.2f}" stroke-linecap="round"/>'
        )
        # Halo triangle behind arrowhead
        bx = x1 - (head_len + 1.2) * math.cos(ang)
        by = y1 - (head_len + 1.2) * math.sin(ang)
        px = -math.sin(ang) * (head_hw + 1.3)
        py = math.cos(ang) * (head_hw + 1.3)
        tx = x1 + 1.4 * math.cos(ang)
        ty = y1 + 1.4 * math.sin(ang)
        parts.append(
            f'<polygon points="{tx:.2f},{ty:.2f} {bx + px:.2f},{by + py:.2f} '
            f'{bx - px:.2f},{by - py:.2f}" fill="{halo}" stroke="none"/>'
        )
    parts.append(
        f'<line x1="{x0:.2f}" y1="{y0:.2f}" x2="{sx1:.2f}" y2="{sy1:.2f}" '
        f'stroke="{color}" stroke-width="{width:.2f}" stroke-linecap="round"/>'
    )
    parts.append(arrow_head_polygon(x1, y1, ang, length=head_len, half_width=head_hw, fill=color))
    return "\n  ".join(parts)


def quad_curved_arrow(x0, y0, qx, qy, x1, y1, color="#263541", width=2.4, head_len=8.5, head_hw=4.4):
    """Quadratic Bezier arrow with exact tangent-aligned polygon arrowhead."""
    # Tangent at t=1 is along P2 - P1 = (x1 - qx, y1 - qy)
    ang = math.atan2(y1 - qy, x1 - qx)
    # Draw curve stopping slightly short of tip (trim endpoint back linearly)
    sx1 = x1 - (head_len * 0.65) * math.cos(ang)
    sy1 = y1 - (head_len * 0.65) * math.sin(ang)
    path = (
        f'<path d="M {x0:.2f},{y0:.2f} Q {qx:.2f},{qy:.2f} {sx1:.2f},{sy1:.2f}" '
        f'fill="none" stroke="{color}" stroke-width="{width:.2f}" stroke-linecap="round"/>'
    )
    head = arrow_head_polygon(x1, y1, ang, length=head_len, half_width=head_hw, fill=color)
    return path + "\n  " + head


def draw_stratified_basin(cx, x_left, x_right, y_wall_top, y_wall_bot, y_surf, y_bed, hw_surf,
                          y_mid1, y_mid2, layer_colors, stroke_w=2.1, wall_stroke_w=2.1):
    """Render rock wall + 3 exact paraboloidal water layers + crisp slate outlines."""
    c_top, c_mid, c_bot = layer_colors
    q_cy = 2.0 * y_bed - y_surf
    w1 = parabola_hw(y_mid1, y_surf, y_bed, hw_surf)
    w2 = parabola_hw(y_mid2, y_surf, y_bed, hw_surf)

    out = [
        # Rock basin background
        f'<path d="{basin_wall_path(cx, x_left, x_right, y_wall_top, y_wall_bot, y_surf, y_bed, hw_surf)}" '
        f'fill="{C["rock"]}" stroke="{C["ink"]}" stroke-width="{wall_stroke_w:.2f}" stroke-linejoin="round"/>',
        # Exact water layer polygons
        f'<path d="{parabola_band_path(cx, y_surf, y_bed, hw_surf, y_surf, y_mid1)}" fill="{c_top}" stroke="none"/>',
        f'<path d="{parabola_band_path(cx, y_surf, y_bed, hw_surf, y_mid1, y_mid2)}" fill="{c_mid}" stroke="none"/>',
        f'<path d="{parabola_band_path(cx, y_surf, y_bed, hw_surf, y_mid2, y_bed)}" fill="{c_bot}" stroke="none"/>',
        # Crisp interface lines
        f'<line x1="{cx - hw_surf:.2f}" y1="{y_surf:.2f}" x2="{cx + hw_surf:.2f}" y2="{y_surf:.2f}" '
        f'stroke="{C["ink"]}" stroke-width="{stroke_w:.2f}"/>',
        f'<line x1="{cx - w1:.2f}" y1="{y_mid1:.2f}" x2="{cx + w1:.2f}" y2="{y_mid1:.2f}" '
        f'stroke="{C["ink"]}" stroke-width="{stroke_w * 0.85:.2f}"/>',
        f'<line x1="{cx - w2:.2f}" y1="{y_mid2:.2f}" x2="{cx + w2:.2f}" y2="{y_mid2:.2f}" '
        f'stroke="{C["ink"]}" stroke-width="{stroke_w * 0.85:.2f}"/>',
        # Crisp paraboloidal inner boundary re-stroked over fills
        f'<path d="M {cx - hw_surf:.2f},{y_surf:.2f} Q {cx:.2f},{q_cy:.2f} {cx + hw_surf:.2f},{y_surf:.2f}" '
        f'fill="none" stroke="{C["ink"]}" stroke-width="{stroke_w:.2f}" stroke-linecap="round"/>',
    ]
    return "\n  ".join(out)


def draw_fish_silhouette(cx, cy, scale=1.0, fill="#263541", eye_color="#4A7D9B"):
    """Minimalist editorial salmonid silhouette facing right, centered at (cx, cy)."""
    # Body + dorsal fin + forked tail + subtle ventral fin + eye dot
    body_d = (
        "M -22,-3 "
        "C -15,-11 -2,-12 11,-8 "
        "C 19,-6 25,-3 29,0 "
        "C 25,4 18,8 8,9 "
        "C -5,11 -16,9 -22,3 "
        "L -32,9 C -29,4 -28,1 -28,0 C -28,-1 -29,-4 -32,-9 Z"
    )
    dorsal_d = "M -6,-10 L 0,-17 L 7,-9 Z"
    pelvic_d = "M -2,9 L -7,14 L 4,9 Z"
    return (
        f'<g transform="translate({cx:.2f},{cy:.2f}) scale({scale:.3f})">'
        f'<path d="{body_d}" fill="{fill}" stroke="none"/>'
        f'<path d="{dorsal_d}" fill="{fill}" stroke="none"/>'
        f'<path d="{pelvic_d}" fill="{fill}" stroke="none"/>'
        f'<circle cx="19.5" cy="-1.6" r="1.8" fill="{eye_color}"/>'
        f'</g>'
    )


def draw_bypass_pipe(x_intake, y_in, x_vert, y_out, x_discharge, pipe_w=9.5, border_w=1.8,
                     bell_h=15.0, bell_w=8.5, show_flow=True, flow_dir_arrow=True):
    """
    Physically correct submerged bypass intake pipe:
    - Bellmouth intake opening strictly submerged inside the coral O2-rich surface layer.
    - Routes horizontally into the right rock wall, straight down past the sand barrier,
      and discharges horizontally leftward into the oxygenated teal bottom refuge.
    """
    # Centerline path with crisp rounded elbows
    r = 7.0
    center_d = (
        f"M {x_intake:.2f},{y_in:.2f} "
        f"L {x_vert - r:.2f},{y_in:.2f} "
        f"Q {x_vert:.2f},{y_in:.2f} {x_vert:.2f},{y_in + r:.2f} "
        f"L {x_vert:.2f},{y_out - r:.2f} "
        f"Q {x_vert:.2f},{y_out:.2f} {x_vert - r:.2f},{y_out:.2f} "
        f"L {x_discharge:.2f},{y_out:.2f}"
    )
    outer_w = pipe_w + 2.0 * border_w

    # Flared intake bellmouth pointing left into coral surface water
    bx_right = x_intake + bell_w
    bell_pts = (
        f"{x_intake:.2f},{y_in - bell_h * 0.5:.2f} "
        f"{bx_right:.2f},{y_in - pipe_w * 0.5 - 0.6:.2f} "
        f"{bx_right:.2f},{y_in + pipe_w * 0.5 + 0.6:.2f} "
        f"{x_intake:.2f},{y_in + bell_h * 0.5:.2f}"
    )

    parts = [
        # Pipe casing stroke + hollow interior
        f'<path d="{center_d}" fill="none" stroke="{C["ink"]}" stroke-width="{outer_w:.2f}" '
        f'stroke-linecap="butt" stroke-linejoin="round"/>',
        f'<path d="{center_d}" fill="none" stroke="{C["pipe_fill"]}" stroke-width="{pipe_w:.2f}" '
        f'stroke-linecap="butt" stroke-linejoin="round"/>',
        # Submerged flared intake bellmouth + vertical intake screen bars
        f'<polygon points="{bell_pts}" fill="{C["pipe_fill"]}" stroke="{C["ink"]}" '
        f'stroke-width="{border_w:.2f}" stroke-linejoin="round"/>',
        f'<line x1="{x_intake + 1.0:.2f}" y1="{y_in - bell_h * 0.30:.2f}" '
        f'x2="{x_intake + 1.0:.2f}" y2="{y_in + bell_h * 0.30:.2f}" '
        f'stroke="{C["ink"]}" stroke-width="{max(1.0, border_w * 0.65):.2f}"/>',
        f'<line x1="{x_intake + 3.4:.2f}" y1="{y_in - bell_h * 0.22:.2f}" '
        f'x2="{x_intake + 3.4:.2f}" y2="{y_in + bell_h * 0.22:.2f}" '
        f'stroke="{C["ink"]}" stroke-width="{max(0.9, border_w * 0.55):.2f}"/>',
        # Clean rim caps at discharge mouth
        f'<line x1="{x_discharge:.2f}" y1="{y_out - outer_w * 0.5:.2f}" '
        f'x2="{x_discharge:.2f}" y2="{y_out + outer_w * 0.5:.2f}" '
        f'stroke="{C["ink"]}" stroke-width="{border_w * 0.9:.2f}"/>',
        f'<line x1="{x_discharge:.2f}" y1="{y_out - pipe_w * 0.5:.2f}" '
        f'x2="{x_discharge:.2f}" y2="{y_out + pipe_w * 0.5:.2f}" '
        f'stroke="{C["pipe_fill"]}" stroke-width="{border_w * 1.1:.2f}"/>',
    ]

    if show_flow:
        # Subtle downward flow chevron inside vertical pipe shaft
        ym = 0.5 * (y_in + y_out)
        cs = max(2.8, pipe_w * 0.34)
        parts.append(
            f'<polyline points="{x_vert - cs:.2f},{ym - cs * 0.7:.2f} '
            f'{x_vert:.2f},{ym + cs * 0.65:.2f} {x_vert + cs:.2f},{ym - cs * 0.7:.2f}" '
            f'fill="none" stroke="{C["teal"]}" stroke-width="{max(1.4, pipe_w * 0.20):.2f}" '
            f'stroke-linecap="round" stroke-linejoin="round"/>'
        )
    if flow_dir_arrow:
        # Crisp white discharge arrow & intake arrow scaled neatly to pipe width
        out_len = max(14.0, pipe_w * 2.0)
        in_len = max(11.5, pipe_w * 1.65)
        hl_o = max(5.8, pipe_w * 0.78)
        hw_o = max(3.0, pipe_w * 0.40)
        parts.append(straight_arrow(
            x_discharge - 2.5, y_out, x_discharge - out_len, y_out,
            color="#FFFFFF", width=max(1.8, pipe_w * 0.23), head_len=hl_o, head_hw=hw_o
        ))
        parts.append(straight_arrow(
            x_intake - in_len, y_in, x_intake - 2.0, y_in,
            color="#FFFFFF", width=max(1.6, pipe_w * 0.21), head_len=hl_o * 0.90, head_hw=hw_o * 0.90
        ))

    return "\n  ".join(parts)


def build_svg():
    # ==================== PANEL 1: STRATIFIED LAKE & LOCAL TRANSPORT ====================
    # Panel 1 spans x = 36..524 (center 280)
    p1_cx = 280.0
    p1_basin = draw_stratified_basin(
        cx=p1_cx, x_left=88.0, x_right=472.0,
        y_wall_top=124.0, y_wall_bot=366.0,
        y_surf=148.0, y_bed=338.0, hw_surf=156.0,
        y_mid1=196.0, y_mid2=254.0,
        layer_colors=(C["coral"], C["sand"], C["blue"]),
        stroke_w=2.2, wall_stroke_w=2.2,
    )
    # Staggered adjacent-layer bidirectional exchange arrows:
    # Pair A (left) and Pair B (right): Surface <-> Barrier (crossing y=196, strictly above y=254!)
    p1_arrows_upper = "\n  ".join([
        # Left pair (x=200 down, x=220 up)
        straight_arrow(200, 166, 200, 219, color=C["ink"], width=2.4, head_len=8.8, head_hw=4.5,
                       halo="#FFFFFF", halo_width=3.6),
        straight_arrow(220, 219, 220, 166, color=C["ink"], width=2.4, head_len=8.8, head_hw=4.5,
                       halo="#FFFFFF", halo_width=3.6),
        # Right pair (x=340 up, x=360 down)
        straight_arrow(340, 219, 340, 166, color=C["ink"], width=2.4, head_len=8.8, head_hw=4.5,
                       halo="#FFFFFF", halo_width=3.6),
        straight_arrow(360, 166, 360, 219, color=C["ink"], width=2.4, head_len=8.8, head_hw=4.5,
                       halo="#FFFFFF", halo_width=3.6),
    ])
    # Pair C (left-inner) and Pair D (right-inner): Barrier <-> Cold bottom (crossing y=254, strictly below y=196!)
    p1_arrows_lower = "\n  ".join([
        # Left pair (x=234 down, x=254 up), leaving clear 15 px gap inside barrier between y=219 and y=234!
        straight_arrow(234, 234, 234, 276, color=C["ink"], width=2.4, head_len=8.8, head_hw=4.5,
                       halo="#FFFFFF", halo_width=3.6),
        straight_arrow(254, 276, 254, 234, color=C["ink"], width=2.4, head_len=8.8, head_hw=4.5,
                       halo="#FFFFFF", halo_width=3.6),
        # Right pair (x=306 up, x=326 down)
        straight_arrow(306, 276, 306, 234, color=C["ink"], width=2.4, head_len=8.8, head_hw=4.5,
                       halo="#FFFFFF", halo_width=3.6),
        straight_arrow(326, 234, 326, 276, color=C["ink"], width=2.4, head_len=8.8, head_hw=4.5,
                       halo="#FFFFFF", halo_width=3.6),
    ])
    p1_fish = draw_fish_silhouette(p1_cx, 306.0, scale=1.08, fill=C["ink"], eye_color=C["blue"])

    # ==================== PANEL 2: INACCESSIBLE OXYGEN TRAP ====================
    # Panel 2 spans x = 524..1152 (center 838)
    # Top basin: Local Mixing Fails
    p2_cx = 670.0
    p2_top_basin = draw_stratified_basin(
        cx=p2_cx, x_left=540.0, x_right=802.0,
        y_wall_top=132.0, y_wall_bot=302.0,
        y_surf=152.0, y_bed=280.0, hw_surf=100.0,
        y_mid1=188.0, y_mid2=224.0,
        layer_colors=(C["coral"], C["sand"], C["rose"]),
        stroke_w=2.0, wall_stroke_w=2.0,
    )
    # Downward terracotta arrows passing through the warm O2-poor barrier into failed rose refuge
    p2_top_arrows = "\n  ".join([
        straight_arrow(p2_cx - 28, 160, p2_cx - 28, 255, color=C["alert"], width=3.2,
                       head_len=10.5, head_hw=5.6, halo="#FFFFFF", halo_width=5.2),
        straight_arrow(p2_cx + 28, 160, p2_cx + 28, 255, color=C["alert"], width=3.2,
                       head_len=10.5, head_hw=5.6, halo="#FFFFFF", halo_width=5.2),
    ])
    # Crisp terracotta X mark
    x_cx, x_cy, x_r = 838.0, 214.0, 15.0
    p2_x_mark = (
        f'<line x1="{x_cx - x_r:.2f}" y1="{x_cy - x_r:.2f}" x2="{x_cx + x_r:.2f}" y2="{x_cy + x_r:.2f}" '
        f'stroke="{C["alert"]}" stroke-width="7.5" stroke-linecap="round"/>\n  '
        f'<line x1="{x_cx - x_r:.2f}" y1="{x_cy + x_r:.2f}" x2="{x_cx + x_r:.2f}" y2="{x_cy - x_r:.2f}" '
        f'stroke="{C["alert"]}" stroke-width="7.5" stroke-linecap="round"/>'
    )

    # Bottom basin: Nonlocal Bypass or Direct HOx
    p2_bot_basin = draw_stratified_basin(
        cx=p2_cx, x_left=540.0, x_right=802.0,
        y_wall_top=382.0, y_wall_bot=552.0,
        y_surf=402.0, y_bed=530.0, hw_surf=100.0,
        y_mid1=438.0, y_mid2=474.0,
        layer_colors=(C["coral"], C["sand"], C["teal"]),
        stroke_w=2.0, wall_stroke_w=2.0,
    )
    # Submerged intake at (736, 420) strictly inside coral surface (right rim at y=420 is x=762.6).
    # Pipe routes through right rock wall at x=784 (rock spans x=770..802) bypassing sand barrier,
    # discharging cleanly into teal refuge at (704, 500) (cavity edge at y=500 is x=718.5).
    p2_pipe = draw_bypass_pipe(
        x_intake=736.0, y_in=420.0, x_vert=785.0, y_out=500.0, x_discharge=702.0,
        pipe_w=9.5, border_w=1.8, bell_h=15.0, bell_w=8.5, show_flow=True, flow_dir_arrow=True,
    )
    # Crisp teal checkmark
    p2_check = (
        f'<polyline points="821,467 833,480 855,452" fill="none" stroke="{C["check"]}" '
        f'stroke-width="7.5" stroke-linecap="round" stroke-linejoin="round"/>'
    )

    # ==================== PANEL 3: PRE-ENGINEERING TRIAGE ====================
    # Panel 3 spans x = 1152..1644 (center 1398)
    r_cx = 1270.0
    rx_l, rx_r = 1178.0, 1364.0
    r_hw = 70.0  # water spans 1200..1340; right rock wall width = 24 px

    # Row 1 — Regime I: Partial / subsurface-to-bottom circulation arrows inside lower column
    r1_basin = draw_stratified_basin(
        cx=r_cx, x_left=rx_l, x_right=rx_r,
        y_wall_top=134.0, y_wall_bot=242.0,
        y_surf=148.0, y_bed=226.0, hw_surf=r_hw,
        y_mid1=170.0, y_mid2=196.0,
        layer_colors=(C["coral"], C["sand"], C["blue"]),
        stroke_w=1.8, wall_stroke_w=1.8,
    )
    # Closed circulation loop strictly inside lower water column (barrier <-> bottom, y=177..216; coral stops at y=170!)
    r1_arrows = "\n  ".join([
        quad_curved_arrow(1253, 179, 1236, 198, 1255, 214, color=C["ink"], width=2.2, head_len=7.2, head_hw=3.8),
        quad_curved_arrow(1287, 214, 1304, 196, 1285, 179, color=C["ink"], width=2.2, head_len=7.2, head_hw=3.8),
    ])

    # Row 2 — Regime II: Clean submerged surface-to-bottom bypass pipe along right wall (NO stray T-pipe!)
    r2_basin = draw_stratified_basin(
        cx=r_cx, x_left=rx_l, x_right=rx_r,
        y_wall_top=290.0, y_wall_bot=398.0,
        y_surf=304.0, y_bed=382.0, hw_surf=r_hw,
        y_mid1=326.0, y_mid2=352.0,
        layer_colors=(C["coral"], C["sand"], C["teal"]),
        stroke_w=1.8, wall_stroke_w=1.8,
    )
    # At y=315, parabola right wall = 1270 + 70*sqrt(67/78) = 1334.9 -> intake at 1314 strictly submerged in coral!
    # Vertical shaft at x=1352 centered inside right rock wall (1340..1364).
    # At y=365, parabola right wall = 1270 + 70*sqrt(17/78) = 1302.7 -> discharge at 1290 inside teal refuge!
    r2_pipe = draw_bypass_pipe(
        x_intake=1314.0, y_in=315.0, x_vert=1352.0, y_out=365.0, x_discharge=1290.0,
        pipe_w=6.5, border_w=1.5, bell_h=11.0, bell_w=6.0, show_flow=True, flow_dir_arrow=True,
    )

    # Row 3 — Regime III: Compact teal oxygenated basin with horizontal bottom diffuser sparger + micro-bubbles
    r3_ys, r3_yb = 460.0, 538.0
    r3_qcy = 2.0 * r3_yb - r3_ys
    r3_wall = basin_wall_path(r_cx, rx_l, rx_r, 446.0, 554.0, r3_ys, r3_yb, r_hw)
    r3_water = parabola_band_path(r_cx, r3_ys, r3_yb, r_hw, r3_ys, r3_yb)
    # Diffuser bar sits cleanly above the curved bed on two short anchored legs, fed flush from the left bank
    sparger_y = 515.0
    sparger_x0, sparger_x1 = 1242.0, 1298.0
    nozzles = "".join(
        f'<rect x="{nx - 1.8:.2f}" y="{sparger_y - 5.6:.2f}" width="3.6" height="3.6" '
        f'rx="0.7" fill="{C["pipe_fill"]}" stroke="{C["ink"]}" stroke-width="1.1"/>'
        for nx in (1249, 1259.5, 1270, 1280.5, 1291)
    )
    # Two subtle vertical anchor legs down to the parabolic bed
    leg_l_y = r3_yb - 78.0 * ((1250.0 - r_cx) / r_hw) ** 2
    leg_r_y = r3_yb - 78.0 * ((1290.0 - r_cx) / r_hw) ** 2
    legs_xml = (
        f'<line x1="1250" y1="{sparger_y + 3.0:.2f}" x2="1250" y2="{leg_l_y:.2f}" '
        f'stroke="{C["ink"]}" stroke-width="1.8"/>\n  '
        f'<line x1="1290" y1="{sparger_y + 3.0:.2f}" x2="1290" y2="{leg_r_y:.2f}" '
        f'stroke="{C["ink"]}" stroke-width="1.8"/>'
    )
    # Crisp rising fan of white & pale-teal micro-bubbles above the 5 diffuser nozzles
    bubbles_spec = [
        (1248, 504, 1.7, "#FFFFFF"), (1245, 495, 2.1, C["bubble_lt"]), (1242, 485, 1.5, "#FFFFFF"),
        (1249, 477, 1.4, C["bubble_lt"]), (1241, 469, 1.7, "#FFFFFF"),
        (1259, 505, 1.6, C["bubble_lt"]), (1257, 496, 2.2, "#FFFFFF"), (1261, 487, 1.7, "#FFFFFF"),
        (1254, 478, 1.9, C["bubble_lt"]), (1260, 468, 1.5, "#FFFFFF"),
        (1270, 503, 2.1, "#FFFFFF"), (1268, 494, 1.6, C["bubble_lt"]), (1273, 485, 2.3, "#FFFFFF"),
        (1267, 475, 1.8, "#FFFFFF"), (1272, 466, 1.4, C["bubble_lt"]),
        (1281, 504, 1.8, C["bubble_lt"]), (1283, 495, 2.1, "#FFFFFF"), (1279, 486, 1.6, "#FFFFFF"),
        (1285, 476, 2.0, C["bubble_lt"]), (1281, 468, 1.6, "#FFFFFF"),
        (1291, 503, 1.7, "#FFFFFF"), (1294, 494, 2.0, C["bubble_lt"]), (1290, 484, 1.6, "#FFFFFF"),
        (1297, 476, 1.4, "#FFFFFF"), (1293, 468, 1.3, C["bubble_lt"]),
    ]
    bubbles_xml = "\n  ".join(
        f'<circle cx="{bx}" cy="{by}" r="{br}" fill="{bf}" opacity="0.95"/>'
        for bx, by, br, bf in bubbles_spec
    )
    r3_basin = (
        f'<path d="{r3_wall}" fill="{C["rock"]}" stroke="{C["ink"]}" stroke-width="1.8" stroke-linejoin="round"/>\n  '
        f'<path d="{r3_water}" fill="{C["teal"]}" stroke="none"/>\n  '
        f'<line x1="{r_cx - r_hw:.2f}" y1="{r3_ys:.2f}" x2="{r_cx + r_hw:.2f}" y2="{r3_ys:.2f}" '
        f'stroke="{C["ink"]}" stroke-width="1.8"/>\n  '
        f'<path d="M {r_cx - r_hw:.2f},{r3_ys:.2f} Q {r_cx:.2f},{r3_qcy:.2f} {r_cx + r_hw:.2f},{r3_ys:.2f}" '
        f'fill="none" stroke="{C["ink"]}" stroke-width="1.8" stroke-linecap="round"/>\n  '
        # Left bank oxygen feed line flush from outer wall (1178) into diffuser bar
        f'<line x1="{rx_l:.2f}" y1="{sparger_y:.2f}" x2="{sparger_x0 + 2:.2f}" y2="{sparger_y:.2f}" '
        f'stroke="{C["ink"]}" stroke-width="5.8" stroke-linecap="butt"/>\n  '
        f'<line x1="{rx_l:.2f}" y1="{sparger_y:.2f}" x2="{sparger_x0 + 2:.2f}" y2="{sparger_y:.2f}" '
        f'stroke="{C["pipe_fill"]}" stroke-width="2.8" stroke-linecap="butt"/>\n  '
        f'{legs_xml}\n  '
        # Horizontal diffuser sparger header bar
        f'<rect x="{sparger_x0:.2f}" y="{sparger_y - 3.0:.2f}" width="{sparger_x1 - sparger_x0:.2f}" height="6.0" '
        f'rx="2.4" fill="{C["pipe_fill"]}" stroke="{C["ink"]}" stroke-width="1.5"/>\n  '
        f'{nozzles}\n  '
        f'{bubbles_xml}'
    )

    svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1680 680" width="1680" height="680">
  <title>When Oxygen Is Present but Inaccessible: Graphical Abstract</title>
  <desc>Pure-vector three-panel schematic illustrating adjacent-layer heat-oxygen co-transport, the inaccessible oxygen trap, and pre-engineering triage across 3,385 U.S. EPA National Lakes Assessment profiles (2007–2022).</desc>
  <style>
    .hdr   {{ font-family: {FONT}; font-size: 22px; font-weight: 700; fill: {C["ink"]}; }}
    .sub   {{ font-family: {FONT}; font-size: 15.5px; font-weight: 400; fill: {C["ink"]}; }}
    .subm  {{ font-family: {FONT}; font-size: 15px; font-weight: 400; fill: {C["ink"]}; }}
    .muted {{ font-family: {FONT}; font-size: 13.8px; font-weight: 400; fill: {C["muted"]}; }}
    .note  {{ font-family: {FONT}; font-size: 15.2px; font-weight: 700; fill: {C["ink"]}; }}
    .notep {{ font-family: {FONT}; font-size: 13.8px; font-weight: 400; fill: {C["muted"]}; }}
    .alert {{ font-family: {FONT}; font-size: 18px; font-weight: 700; fill: {C["alert"]}; }}
    .alsm  {{ font-family: {FONT}; font-size: 14.5px; font-weight: 700; fill: {C["alert"]}; }}
    .teal  {{ font-family: {FONT}; font-size: 17.5px; font-weight: 700; fill: {C["check"]}; }}
    .r1h   {{ font-family: {FONT}; font-size: 18px; font-weight: 700; fill: {C["r1_blue"]}; }}
    .r2h   {{ font-family: {FONT}; font-size: 18px; font-weight: 700; fill: {C["alert"]}; }}
    .r3h   {{ font-family: {FONT}; font-size: 18px; font-weight: 700; fill: {C["check"]}; }}
    .foot  {{ font-family: {FONT}; font-size: 15.5px; font-weight: 600; fill: {C["ink"]}; }}
  </style>

  <!-- Pure white canvas -->
  <rect x="0" y="0" width="1680" height="680" fill="{C["bg"]}"/>

  <!-- Panel dividers & footer rule -->
  <line x1="524" y1="34" x2="524" y2="592" stroke="{C["rule"]}" stroke-width="1.4"/>
  <line x1="1152" y1="34" x2="1152" y2="592" stroke="{C["rule"]}" stroke-width="1.4"/>
  <line x1="36" y1="608" x2="1644" y2="608" stroke="{C["foot_rule"]}" stroke-width="1.4"/>

  <!-- ==================== PANEL 1: STRATIFIED LAKE & LOCAL TRANSPORT ==================== -->
  <text x="280" y="66" text-anchor="middle" class="hdr">1. Stratified Lake &amp; Local Transport</text>

  <g id="panel1-basin">
  {p1_basin}
  {p1_arrows_upper}
  {p1_arrows_lower}
  {p1_fish}
  </g>

  <!-- Three-swatch layer legend -->
  <rect x="88" y="396" width="18" height="18" rx="3" fill="{C["coral"]}" stroke="{C["ink"]}" stroke-width="1.1"/>
  <text x="116" y="411" class="sub">Warm, O<tspan dy="3" font-size="11.5">2</tspan><tspan dy="-3">-rich surface</tspan></text>

  <rect x="88" y="430" width="18" height="18" rx="3" fill="{C["sand"]}" stroke="{C["ink"]}" stroke-width="1.1"/>
  <text x="116" y="445" class="sub">Warm, O<tspan dy="3" font-size="11.5">2</tspan><tspan dy="-3">-poor barrier</tspan></text>

  <rect x="88" y="464" width="18" height="18" rx="3" fill="{C["blue"]}" stroke="{C["ink"]}" stroke-width="1.1"/>
  <text x="116" y="479" class="sub">Cold refuge (T &#8804; 18 &#176;C, O<tspan dy="3" font-size="11.5">2</tspan><tspan dy="-3"> &lt; 5 mg L</tspan><tspan dy="-5.5" font-size="10.5">&#8722;1</tspan><tspan dy="5.5">)</tspan></text>

  <!-- Bottom transport principle callout -->
  <rect x="60" y="514" width="440" height="62" rx="7" fill="{C["card_fill"]}" stroke="{C["card_line"]}" stroke-width="1.2"/>
  <text x="280" y="540" text-anchor="middle" class="note">Adjacent mixing co-transports heat &amp; O<tspan dy="3" font-size="11">2</tspan></text>
  <text x="280" y="562" text-anchor="middle" class="notep">Upper O<tspan dy="3" font-size="10.5">2</tspan><tspan dy="-3"> cannot bypass O</tspan><tspan dy="3" font-size="10.5">2</tspan><tspan dy="-3">-poor mid-layers</tspan></text>

  <!-- ==================== PANEL 2: INACCESSIBLE OXYGEN TRAP ==================== -->
  <text x="838" y="66" text-anchor="middle" class="hdr">2. Inaccessible Oxygen Trap</text>

  <!-- Top row: Local Mixing Fails -->
  <g id="panel2-local-fails">
  {p2_top_basin}
  {p2_top_arrows}
  {p2_x_mark}
  </g>
  <text x="876" y="168" class="alert">Local Mixing Fails</text>
  <text x="876" y="200" class="subm">O<tspan dy="3.5" font-size="10.8">loc</tspan><tspan dy="-7" font-size="11.5">*</tspan><tspan dy="3.5"> &lt; 5 mg L</tspan><tspan dy="-5.5" font-size="10.2">&#8722;1</tspan></text>
  <text x="876" y="234" class="alsm">151/514 (29.4%) of blend-approved</text>
  <text x="876" y="255" class="alsm">profiles excluded</text>
  <text x="876" y="281" class="muted">67.5% dilution  &#183;  32.5% thermal</text>

  <!-- Dashed horizontal divider -->
  <line x1="552" y1="342" x2="1122" y2="342" stroke="{C["rule"]}" stroke-width="1.3" stroke-dasharray="5,5"/>

  <!-- Bottom row: Nonlocal Bypass or Direct HOx -->
  <g id="panel2-nonlocal-bypass">
  {p2_bot_basin}
  {p2_pipe}
  {p2_check}
  </g>
  <text x="876" y="438" class="teal">Nonlocal Bypass</text>
  <text x="876" y="461" class="teal">or Direct HOx</text>
  <text x="876" y="492" class="subm">Bypass barrier;</text>
  <text x="876" y="514" class="subm">verify T &#8804; 18 &#176;C</text>

  <!-- ==================== PANEL 3: PRE-ENGINEERING TRIAGE ==================== -->
  <text x="1398" y="66" text-anchor="middle" class="hdr">3. Pre-Engineering Triage</text>
  <text x="1398" y="92" text-anchor="middle" class="muted">Share of n = 811 cold, hypoxic profiles</text>

  <!-- Row 1: Regime I -->
  <g id="panel3-regime1">
  {r1_basin}
  {r1_arrows}
  </g>
  <text x="1390" y="181" class="r1h">Regime I (44.8%)</text>
  <text x="1390" y="209" class="subm">Evaluate partial mixing</text>

  <!-- Row 2: Regime II -->
  <g id="panel3-regime2">
  {r2_basin}
  {r2_pipe}
  </g>
  <text x="1390" y="335" class="r2h">Regime II (18.6%)</text>
  <text x="1390" y="362" class="subm">Evaluate bypass</text>
  <text x="1390" y="383" class="subm">or direct HOx</text>

  <!-- Row 3: Regime III -->
  <g id="panel3-regime3">
  {r3_basin}
  </g>
  <text x="1390" y="491" class="r3h">Regime III (36.6%)</text>
  <text x="1390" y="518" class="subm">Evaluate HOx +</text>
  <text x="1390" y="539" class="subm">load control</text>

  <!-- ==================== FOOTER ==================== -->
  <text x="840" y="646" text-anchor="middle" class="foot">3,385 U.S. EPA lake profiles (2007&#8211;2022)  &#183;  &#177;0.5 mg L<tspan dy="-5" font-size="11">&#8722;1</tspan><tspan dy="5"> bathymetry gray zone  &#183;  56/60 multi-guild basin consistency</tspan></text>
</svg>
'''

    svg_out = os.path.join(FIG_DIR, "graphical_abstract.svg")
    with open(svg_out, "w", encoding="utf-8") as f:
        f.write(svg)

    assert "<image" not in svg.lower(), "Unexpected raster <image> tag in graphical_abstract.svg!"
    print(f"  [SAVED] {svg_out} ({os.path.getsize(svg_out):,} bytes, 0 <image> tags)")

    # Export vector PDF + 300 DPI PNG when LibreOffice and Poppler are available
    if shutil.which("soffice") is None:
        print("  [SKIP] soffice not found; SVG saved, skipping PDF/PNG export.")
        return
    pdf_out = FIG_DIR / "graphical_abstract.pdf"
    png_out = FIG_DIR / "graphical_abstract.png"
    conv_dir = tempfile.mkdtemp(prefix="ga_render_")
    try:
        subprocess.run(
            ["soffice", "--headless", "--convert-to", "pdf", "--outdir", conv_dir, str(svg_out)],
            check=True,
        )
        gen_pdf = Path(conv_dir) / "graphical_abstract.pdf"
        shutil.copy2(gen_pdf, pdf_out)
        print(f"  [SAVED] {pdf_out} ({os.path.getsize(pdf_out):,} bytes)")

        if shutil.which("pdftoppm") is None:
            print("  [SKIP] pdftoppm not found; PDF saved, skipping PNG rasterization.")
            return
        prefix = os.path.join(conv_dir, "ga_page")
        subprocess.run(
            ["pdftoppm", "-png", "-scale-to-x", "2627", "-scale-to-y", "1065",
             "-singlefile", str(pdf_out), prefix],
            check=True,
        )
        im = Image.open(prefix + ".png").convert("RGB")
        im.save(png_out, format="PNG", dpi=(300, 300))
        ratio = im.width / im.height
        print(f"  [SAVED] {png_out} ({im.width} x {im.height} px @ 300 DPI, ratio {ratio:.4f}:1, {os.path.getsize(png_out):,} bytes)")
    finally:
        shutil.rmtree(conv_dir, ignore_errors=True)


if __name__ == "__main__":
    build_svg()
