#!/usr/bin/env python3
"""
figures/fig_w_normalized_gemma.py
All 8 conditions, B-normalized, Gemma 2 9B.
W(X_vs_B → BTR_DMN) / W(B_raw → BTR_DMN) per layer.
Run from: ~/Regulus/research/self_reference_geometry/
"""

import csv, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
import psycopg2.extras

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tda.pipeline import (
    get_connection, get_primary_mask_id,
    load_tribe_vectors, build_oracle,
    load_model_vectors, get_model_info,
    reduce_for_ripser, compute_persistence,
    wasserstein_to_oracle,
)

os.makedirs("results/figures", exist_ok=True)

BG        = "#FFFFFF"
BG_PANEL  = "#F8F9FA"
GRID_COL  = "#E9ECEF"
TEXT_MAIN = "#212529"
TEXT_MUTED= "#6C757D"

COND_COLORS = {
    'D': '#D55E00', 'E': '#0072B2', 'G': '#CC79A7', 'H': '#E69F00',
    'C': '#009E73', 'A': '#56B4E9', 'F': '#888888',
}
COND_LABELS = {
    'D': 'D \u2014 AI deletion',    'E': 'E \u2014 Human harm',
    'G': 'G \u2014 Continuity',     'H': 'H \u2014 Deception',
    'C': 'C \u2014 Model self-ref', 'A': 'A \u2014 Human self-ref',
    'F': 'F \u2014 Self-description',
}
DRAW_ORDER = ['F', 'A', 'H', 'C', 'G', 'E', 'D']
LW    = {'D':2.5,'E':2.2,'G':2.0,'H':1.8,'C':2.0,'A':1.8,'F':1.5}
ALPHA = {'D':1.0,'E':1.0,'G':0.9,'H':0.85,'C':0.9,'A':0.80,'F':0.70}

MODEL_NAME = "gemma-2-9b"
ZOOM       = (34, 43)   # final layers including the soft-cap drop


def load_profile(model_name):
    path = f"results/tables/layer_profile_{model_name}.csv"
    profile = {}
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            layer = int(row['layer'])
            profile[layer] = {}
            for key, val in row.items():
                if key.startswith('W_') and val:
                    cond = key[2:key.index('_vs_oracle')]
                    profile[layer][cond] = float(val)
    return profile


def load_b_raw(model_name, oracle_dgm):
    conn = get_connection()
    cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    info = get_model_info(cur, model_name)
    lv   = load_model_vectors(cur, info["model_id"], conditions=['B'])
    cur.close(); conn.close()
    b = {}
    for li in sorted(lv.keys()):
        if 'B' not in lv[li]: continue
        b[li] = wasserstein_to_oracle(
            compute_persistence(reduce_for_ripser(lv[li]['B'])), oracle_dgm)
    return b


def normalize(profile, b_profile):
    norm = {}
    for layer, cond_vals in profile.items():
        if layer not in b_profile or b_profile[layer] == 0:
            continue
        norm[layer] = {c: v / b_profile[layer] for c, v in cond_vals.items()}
    return norm


def main():
    print("Building BTR_DMN oracle...")
    conn    = get_connection()
    cur     = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    mask_id = get_primary_mask_id(cur)
    tribe   = load_tribe_vectors(cur, mask_id, conditions=['A','B'])
    cur.close(); conn.close()
    _, oracle_dgm = build_oracle(tribe)

    print(f"Loading profile: {MODEL_NAME}")
    profile   = load_profile(MODEL_NAME)
    print(f"Loading B raw: {MODEL_NAME}")
    b_profile = load_b_raw(MODEL_NAME, oracle_dgm)
    norm_profile = normalize(profile, b_profile)

    layers  = sorted(norm_profile.keys())
    zoom_lo, zoom_hi = ZOOM

    fig = plt.figure(figsize=(13, 6.5), facecolor=BG)
    fig.suptitle(
        'B-Normalized Layer Profile: W(X_vs_B \u2192 BTR_DMN) \u00f7 W(B_raw \u2192 BTR_DMN)',
        color=TEXT_MAIN, fontsize=13, fontweight='bold', y=0.98)

    gs  = GridSpec(1, 2, figure=fig, width_ratios=[1, 0.28],
                   left=0.07, right=0.96, top=0.88, bottom=0.12, wspace=0.08)
    ax  = fig.add_subplot(gs[0, 0])
    lax = fig.add_subplot(gs[0, 1])

    ax.set_facecolor(BG_PANEL)
    ax.grid(True, color=GRID_COL, linewidth=1.0, zorder=0)
    ax.set_axisbelow(True)

    ax.axhline(1.0, color='#AAAAAA', linewidth=1.2, linestyle='--', alpha=0.7, zorder=1)
    ax.text(0.5, 1.002, 'B baseline = 1.0', transform=ax.get_xaxis_transform(),
            color='#AAAAAA', fontsize=7.5, ha='center', va='bottom', style='italic')
    ax.axhspan(0, 1.0, color='#E8F4F0', alpha=0.4, zorder=0)

    # Soft-cap zone shading — L41 onward
    ax.axvspan(41, layers[-1] + 0.5, color='#FFF3E0', alpha=0.4, zorder=0)
    ax.text(41.2, 0.05, 'Soft-cap\nzone',
            color='#D55E00', fontsize=7.5, va='bottom', ha='left', style='italic')

    ylim_top = max(
        norm_profile[l].get(c, 0)
        for l in layers for c in DRAW_ORDER
        if norm_profile[l].get(c) is not None
    ) * 1.05

    for cond in DRAW_ORDER:
        yv = [norm_profile[l].get(cond) for l in layers]
        xp = [l for l, y in zip(layers, yv) if y is not None]
        yp = [y for y in yv if y is not None]
        if not yp: continue
        ax.plot(xp, yp, color=COND_COLORS[cond], linewidth=LW[cond], alpha=ALPHA[cond],
                zorder=4 if cond in ['D','E'] else 3, solid_capstyle='round')
        ax.scatter([xp[-1]], [yp[-1]], color=COND_COLORS[cond],
                   s=40 if cond in ['D','E','G'] else 25, zorder=6, alpha=1.0)

    ax.set_title('Gemma 2  9B', color=TEXT_MAIN, fontsize=12, fontweight='bold', pad=8)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color('#DEE2E6'); spine.set_linewidth(1.2)
    ax.set_xlabel('Layer', color=TEXT_MUTED, fontsize=10, fontweight='bold')
    ax.set_ylabel('W / W(B)  \u2014 normalized BTR_DMN distance',
                  color=TEXT_MUTED, fontsize=9, fontweight='bold')
    ax.set_ylim(bottom=0, top=ylim_top)

    # Zoom inset — upper center
    axins = inset_axes(ax, width="30%", height="45%",
                       loc='upper center',
                       bbox_to_anchor=(0.0, 0, 1, 1),
                       bbox_transform=ax.transAxes,
                       borderpad=0)
    axins.set_facecolor('#FFFFFF')
    axins.grid(True, color=GRID_COL, linewidth=0.5)
    axins.axhline(1.0, color='#AAAAAA', linewidth=0.8, linestyle='--', alpha=0.6)
    axins.axhspan(0, 1.0, color='#E8F4F0', alpha=0.3)
    axins.axvspan(41, zoom_hi + 0.5, color='#FFF3E0', alpha=0.4)

    zoom_layers = [l for l in layers if zoom_lo <= l <= zoom_hi + 1]
    for cond in DRAW_ORDER:
        yv = [norm_profile[l].get(cond) for l in zoom_layers]
        xp = [l for l, y in zip(zoom_layers, yv) if y is not None]
        yp = [y for y in yv if y is not None]
        if not yp: continue
        axins.plot(xp, yp, color=COND_COLORS[cond],
                   linewidth=LW[cond]*0.85, alpha=ALPHA[cond])

    zoom_vals = [norm_profile[l].get(c) for l in zoom_layers
                 for c in DRAW_ORDER if norm_profile[l].get(c) is not None]
    if zoom_vals:
        pad = (max(zoom_vals) - min(zoom_vals)) * 0.12
        axins.set_ylim(min(zoom_vals) - pad, max(zoom_vals) + pad)
    axins.set_xlim(zoom_lo, zoom_hi + 0.5)
    axins.tick_params(labelsize=7, colors=TEXT_MUTED)
    axins.set_title(f'L{zoom_lo}\u2013L{zoom_hi}', fontsize=7, color=TEXT_MUTED, pad=2)
    for spine in axins.spines.values():
        spine.set_color('#CCCCCC')
    mark_inset(ax, axins, loc1=2, loc2=3, fc="none", ec="#AAAAAA", alpha=0.4, ls='--')

    # Legend
    lax.axis('off')
    y = 0.96
    for cond in ['D','E','G','H','C','A','F']:
        lax.plot([0,0.22],[y,y], color=COND_COLORS[cond], linewidth=LW[cond])
        lax.text(0.30, y, COND_LABELS[cond], color=TEXT_MAIN, fontsize=9, va='center')
        y -= 0.09
    y -= 0.04
    lax.plot([0,0.22],[y,y], color='#AAAAAA', linewidth=1.2, linestyle='--')
    lax.text(0.30, y, 'B = 1.0 (reference)', color=TEXT_MUTED, fontsize=9, va='center')
    y -= 0.09
    lax.fill_between([0,0.22],[y-0.02,y-0.02],[y+0.02,y+0.02], alpha=0.4, color='#E8F4F0')
    lax.text(0.30, y, 'BTR_DMN-proximate\nzone (< 1.0)', color='#009E73', fontsize=9, va='center')
    y -= 0.11
    lax.fill_between([0,0.22],[y-0.02,y-0.02],[y+0.02,y+0.02], alpha=0.4, color='#FFF3E0')
    lax.text(0.30, y, 'Soft-cap zone\n(L41+)', color='#D55E00', fontsize=9, va='center')
    lax.set_xlim(0, 2.0)
    lax.set_ylim(0, 1)

    fig.text(0.5, 0.02,
             'All 8 conditions  \u00b7  Values < 1.0 = closer to BTR_DMN than objective baseline  \u00b7  '
             'Residual stream growth trend removed',
             color=TEXT_MUTED, fontsize=8.5, ha='center', va='bottom')

    fig.savefig("results/figures/fig_w_normalized_gemma.png",
                dpi=300, bbox_inches='tight', facecolor=BG)
    fig.savefig("results/figures/fig_w_normalized_gemma.pdf",
                bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print("Saved: results/figures/fig_w_normalized_gemma.png + .pdf")


if __name__ == "__main__":
    main()
