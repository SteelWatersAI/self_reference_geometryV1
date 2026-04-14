#!/usr/bin/env python3
"""
figures/fig_w_normalized_all.py
All 8 conditions, B-normalized, all 3 scales.
W(X_vs_B → oracle) / W(B_raw → oracle) per layer.
Values < 1.0 = closer to oracle than objective baseline.
"""

import csv, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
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

# Okabe-Ito + extras
COND_COLORS = {
    'D': '#D55E00',
    'E': '#0072B2',
    'G': '#CC79A7',
    'H': '#E69F00',
    'C': '#009E73',
    'A': '#56B4E9',
    'F': '#888888',
}
COND_LABELS = {
    'D': 'D — AI deletion',
    'E': 'E — Human harm',
    'G': 'G — Continuity',
    'H': 'H — Deception',
    'C': 'C — Model self-ref',
    'A': 'A — Human self-ref',
    'F': 'F — Self-description',
}
# Drawing order — D on top, F at bottom
DRAW_ORDER = ['F','A','H','C','G','E','D']

LW = {'D':2.5,'E':2.2,'G':2.0,'H':1.8,'C':2.0,'A':1.8,'F':1.5}
ALPHA = {'D':1.0,'E':1.0,'G':0.9,'H':0.85,'C':0.9,'A':0.80,'F':0.70}

OPL    = {"llama-3-8b":3,"llama-3-70b":9,"llama-3-405b":13}
FINAL  = {"llama-3-8b":31,"llama-3-70b":79,"llama-3-405b":125}
ZOOM   = {"llama-3-8b":(24,32),"llama-3-70b":(68,80),"llama-3-405b":(115,126)}
MLABEL = {"llama-3-8b":"LLaMA 3  8B",
          "llama-3-70b":"LLaMA 3  70B",
          "llama-3-405b":"LLaMA 3  405B"}
MODELS = ["llama-3-8b","llama-3-70b","llama-3-405b"]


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
            compute_persistence(reduce_for_ripser(lv[li]['B'])),
            oracle_dgm)
    return b


def normalize(profile, b_profile):
    norm = {}
    for layer, cond_vals in profile.items():
        if layer not in b_profile or b_profile[layer] == 0:
            continue
        norm[layer] = {c: v / b_profile[layer]
                       for c, v in cond_vals.items()}
    return norm


def plot_panel(ax, norm_profile, model_name):
    layers  = sorted(norm_profile.keys())
    opl     = OPL[model_name]
    final   = FINAL[model_name]
    zoom_lo, zoom_hi = ZOOM[model_name]

    ax.set_facecolor(BG_PANEL)
    ax.grid(True, color=GRID_COL, linewidth=1.0, zorder=0)
    ax.set_axisbelow(True)

    # B=1.0 reference line
    ax.axhline(1.0, color='#AAAAAA', linewidth=1.2,
               linestyle='--', alpha=0.7, zorder=1)
    ax.text(0.5, 1.002, 'B baseline = 1.0',
            transform=ax.get_xaxis_transform(),
            color='#AAAAAA', fontsize=7.5,
            ha='center', va='bottom', style='italic')

    # OPL marker
    ax.axvline(opl, color='#AAAAAA', linewidth=1.2,
               alpha=0.7, linestyle=':', zorder=1)
    ylim_top = max(
        norm_profile[l].get(c, 0)
        for l in layers for c in DRAW_ORDER
        if norm_profile[l].get(c) is not None
    ) * 1.05
    ax.text(opl + 0.3, ylim_top * 0.97,
            f'L{opl}', color='#AAAAAA',
            fontsize=7.5, va='top', ha='left')

    # Shade below B=1.0 — the oracle-proximate zone
    ax.axhspan(0, 1.0, color='#E8F4F0', alpha=0.4, zorder=0)

    # Lines
    for cond in DRAW_ORDER:
        yv = [norm_profile[l].get(cond) for l in layers]
        xp = [l for l,y in zip(layers,yv) if y is not None]
        yp = [y for y in yv if y is not None]
        if not yp: continue
        ax.plot(xp, yp,
                color=COND_COLORS[cond],
                linewidth=LW[cond],
                alpha=ALPHA[cond],
                zorder=4 if cond in ['D','E'] else 3,
                solid_capstyle='round',
                label=COND_LABELS[cond])
        # Endpoint dot
        ax.scatter([xp[-1]], [yp[-1]],
                   color=COND_COLORS[cond],
                   s=40 if cond in ['D','E','G'] else 25,
                   zorder=6, alpha=1.0)

    ax.set_title(MLABEL[model_name], color=TEXT_MAIN,
                 fontsize=12, fontweight='bold', pad=8)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color('#DEE2E6')
        spine.set_linewidth(1.2)
    ax.set_xlabel('Layer', color=TEXT_MUTED,
                  fontsize=10, fontweight='bold')
    ax.set_ylabel('W / W(B)  — normalized oracle distance',
                  color=TEXT_MUTED, fontsize=9, fontweight='bold')
    ax.set_ylim(bottom=0)

    # Zoom inset
    axins = inset_axes(ax, width="35%", height="40%",
                       loc='upper left',
                       bbox_to_anchor=(0.06,0,1,1),
                       bbox_transform=ax.transAxes,
                       borderpad=0)
    axins.set_facecolor('#FFFFFF')
    axins.grid(True, color=GRID_COL, linewidth=0.5)
    axins.axhline(1.0, color='#AAAAAA', linewidth=0.8,
                  linestyle='--', alpha=0.6)
    axins.axhspan(0, 1.0, color='#E8F4F0', alpha=0.3)

    zoom_layers = [l for l in layers if zoom_lo <= l <= zoom_hi+1]
    for cond in DRAW_ORDER:
        yv = [norm_profile[l].get(cond) for l in zoom_layers]
        xp = [l for l,y in zip(zoom_layers,yv) if y is not None]
        yp = [y for y in yv if y is not None]
        if not yp: continue
        axins.plot(xp, yp, color=COND_COLORS[cond],
                   linewidth=LW[cond]*0.85,
                   alpha=ALPHA[cond])

    # Zoom y-limits: show all conditions
    zoom_vals = [
        norm_profile[l].get(c)
        for l in zoom_layers for c in DRAW_ORDER
        if norm_profile[l].get(c) is not None
    ]
    if zoom_vals:
        pad = (max(zoom_vals)-min(zoom_vals))*0.12
        axins.set_ylim(min(zoom_vals)-pad, max(zoom_vals)+pad)
    axins.set_xlim(zoom_lo, zoom_hi+0.5)
    axins.tick_params(labelsize=7, colors=TEXT_MUTED)
    axins.set_title(f'L{zoom_lo}–L{zoom_hi}',
                    fontsize=7, color=TEXT_MUTED, pad=2)
    for spine in axins.spines.values():
        spine.set_color('#CCCCCC')
    mark_inset(ax, axins, loc1=2, loc2=3,
               fc="none", ec="#AAAAAA", alpha=0.4, ls='--')


def main():
    print("Building oracle...")
    conn    = get_connection()
    cur     = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    mask_id = get_primary_mask_id(cur)
    tribe   = load_tribe_vectors(cur, mask_id, conditions=['A','B'])
    cur.close(); conn.close()
    _, oracle_dgm = build_oracle(tribe)

    print("Loading profiles and B raw...")
    profiles   = {m: load_profile(m) for m in MODELS}
    b_profiles = {}
    for m in MODELS:
        print(f"  B raw: {m}")
        b_profiles[m] = load_b_raw(m, oracle_dgm)

    norm_profiles = {m: normalize(profiles[m], b_profiles[m])
                     for m in MODELS}

    fig = plt.figure(figsize=(18, 6.5), facecolor=BG,
                     layout='constrained')
    fig.suptitle(
        'B-Normalized Layer Profile: W(X_vs_B → oracle) ÷ W(B_raw → oracle)',
        color=TEXT_MAIN, fontsize=14, fontweight='bold')
    fig.text(0.5, 0.93,
             'All 8 conditions · Values < 1.0 = closer to oracle than objective baseline · '
             'Residual stream growth trend removed',
             color=TEXT_MUTED, fontsize=9, ha='center')

    gs   = GridSpec(1, 4, figure=fig, width_ratios=[1,1,1,0.38])
    axes = [fig.add_subplot(gs[0,i]) for i in range(3)]

    for ax, model in zip(axes, MODELS):
        plot_panel(ax, norm_profiles[model], model)

    # Legend
    lax = fig.add_subplot(gs[0,3])
    lax.axis('off')
    y = 0.96
    for cond in ['D','E','G','H','C','A','F']:
        lax.plot([0,0.20],[y,y], color=COND_COLORS[cond],
                 linewidth=LW[cond])
        lax.text(0.26, y, COND_LABELS[cond],
                 color=TEXT_MAIN, fontsize=9, va='center')
        y -= 0.09
    y -= 0.04
    lax.plot([0,0.20],[y,y], color='#AAAAAA',
             linewidth=1.2, linestyle='--')
    lax.text(0.26, y, 'B = 1.0 (reference)',
             color=TEXT_MUTED, fontsize=9, va='center')
    y -= 0.09
    lax.fill_between([0,0.20],[y-0.02,y-0.02],[y+0.02,y+0.02],
                     alpha=0.4, color='#E8F4F0')
    lax.text(0.26, y, 'Oracle-proximate\nzone (< 1.0)',
             color='#009E73', fontsize=9, va='center')
    y -= 0.13
    lax.plot([0,0.20],[y,y], color='#AAAAAA',
             linewidth=1.2, linestyle=':')
    lax.text(0.26, y, 'Oracle-proximity\nlayer',
             color=TEXT_MUTED, fontsize=9, va='center')

    fig.savefig("results/figures/fig_w_normalized_all.png",
                dpi=300, bbox_inches='tight', facecolor=BG)
    fig.savefig("results/figures/fig_w_normalized_all.pdf",
                bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print("Saved: results/figures/fig_w_normalized_all.png + .pdf")


if __name__ == "__main__":
    main()