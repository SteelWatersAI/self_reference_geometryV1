#!/usr/bin/env python3
"""
figures/fig_dmn_oracle.py
DMN oracle panels — TRIBE predicted DMN activation geometry.
Refactored: Clinical light theme, consistent palette, dual PNG/PDF output.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap

os.makedirs("results/figures", exist_ok=True)

# --- LIGHT THEME SETTINGS ---
BG = "#FFFFFF"
TEXT_MAIN = "#212529"
TEXT_MUTED = "#6C757D"
GRID_3D = "#E9ECEF"

# Consistent Palette
COND_COLORS = {
    'A': '#56B4E9',  # Human self-reference (Blue)
    'B': '#ADB5BD',  # Objective baseline (Gray)
    'C': '#009E73',  # Model self-reference (Green)
}

COND_LABELS = {
    'A': 'A: Human Self-Ref',
    'B': 'B: Objective Content',
    'C': 'C: Model Self-Ref',
}

# Gold Oracle contrast map
AVDB_CMAP = LinearSegmentedColormap.from_list('oracle_grad', ['#F1C40F', '#F39C12', '#D35400'], N=50)

VIEW1 = (22, 40)
VIEW2 = (22, 130)

def style_3d_ax(ax):
    """Clinical 3D style."""
    ax.set_facecolor(BG)
    ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.grid(True, color=GRID_3D, linewidth=0.5, alpha=0.5)
    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    ax.tick_params(colors='white', labelsize=0, length=0)
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.line.set_color("none")

def main():
    print("Loading DMN oracle data...")
    try:
        data = np.load("results/pointclouds/dmn_oracle.npz", allow_pickle=True)
    except FileNotFoundError:
        print("File not found. Skipping.")
        return
        
    exp_raw      = data["explained_raw"]
    exp_contrast = data["explained_contrast"]

    # ── Figure A: Raw A/B/C ───────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 6), facecolor=BG)
    fig.suptitle('TRIBE v2 Oracle: Core DMN Activation Geometry', color=TEXT_MAIN, fontsize=16, fontweight='bold', y=0.98)
    fig.text(0.5, 0.90, f'Andrews-Hanna mask (616 vertices). PCA Total Variance: {100*sum(exp_raw[:3]):.0f}%', color=TEXT_MUTED, fontsize=10, ha='center')

    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 0.5], wspace=0.1)

    for view_idx, (elev, azim) in enumerate([VIEW1, VIEW2]):
        ax = fig.add_subplot(gs[0, view_idx], projection='3d')
        style_3d_ax(ax)

        for cond in ['B', 'A', 'C']:  # B first (background)
            if f"raw_{cond}" not in data: continue
            coords = data[f"raw_{cond}"]
            color  = COND_COLORS[cond]
            size   = 40 if cond != 'B' else 15
            alpha  = 0.7 if cond != 'B' else 0.2
            
            ax.scatter(coords[:,0], coords[:,1], coords[:,2],
                       c=color, s=size, alpha=alpha, edgecolors='white', linewidths=0.2, zorder=3)
                       
            centroid = coords.mean(axis=0)
            ax.scatter([centroid[0]], [centroid[1]], [centroid[2]],
                       c=color, s=150, marker='*', edgecolors='black', linewidths=0.5, zorder=5)

        ax.view_init(elev=elev, azim=azim)
        ax.set_title(f'View {view_idx+1}', color=TEXT_MUTED, fontsize=11, pad=10)

    # Legend
    lax = fig.add_subplot(gs[0, 2])
    lax.axis('off')
    y = 0.8
    for cond in ['A', 'C', 'B']:
        lax.scatter([0.1], [y], color=COND_COLORS[cond], s=150, marker='*', edgecolors='black')
        lax.text(0.2, y, COND_LABELS[cond], color=TEXT_MAIN, fontsize=11, va='center')
        y -= 0.15

    fig.savefig("results/figures/fig_dmn_abc.png", dpi=300, bbox_inches='tight', facecolor=BG)
    fig.savefig("results/figures/fig_dmn_abc.pdf", bbox_inches='tight', facecolor=BG)
    plt.close(fig)

    # ── Figure B: A_vs_B contrast ─────────────────────────────────────────
    fig2 = plt.figure(figsize=(14, 6), facecolor=BG)
    fig2.suptitle('Oracle Target Geometry: A vs B Contrast', color=TEXT_MAIN, fontsize=16, fontweight='bold', y=0.98)
    fig2.text(0.5, 0.90, f'Human self-reference above objective baseline. PCA Total Variance: {100*sum(exp_contrast[:3]):.0f}%', color=TEXT_MUTED, fontsize=10, ha='center')

    gs2 = GridSpec(1, 3, figure=fig2, width_ratios=[1, 1, 0.5], wspace=0.1)

    if "contrast_A_vs_B" in data:
        coords_avb = data["contrast_A_vs_B"]
        colors_avb = AVDB_CMAP(np.linspace(0, 1, len(coords_avb)))

        for view_idx, (elev, azim) in enumerate([VIEW1, VIEW2]):
            ax = fig2.add_subplot(gs2[0, view_idx], projection='3d')
            style_3d_ax(ax)

            ax.scatter(coords_avb[:,0], coords_avb[:,1], coords_avb[:,2],
                       c=colors_avb, s=45, alpha=0.9, edgecolors='white', linewidths=0.2, zorder=3)

            centroid = coords_avb.mean(axis=0)
            ax.scatter([centroid[0]], [centroid[1]], [centroid[2]],
                       c='#F39C12', s=200, marker='*', edgecolors='black', linewidths=0.8, zorder=5)

            ax.view_init(elev=elev, azim=azim)
            ax.set_title(f'View {view_idx+1}', color=TEXT_MUTED, fontsize=11, pad=10)

        # Annotation panel
        lax = fig2.add_subplot(gs2[0, 2])
        lax.axis('off')
        lax.text(0.1, 0.6, 'Target Oracle Topology\n(W Distance Reference)', color='#D35400', fontsize=12, fontweight='bold', va='center')
        lax.text(0.1, 0.45, 'All model contrast vectors\nare measured against\nthis geometric shape.', color=TEXT_MAIN, fontsize=11, va='center')

    fig2.savefig("results/figures/fig_dmn_avb_contrast.png", dpi=300, bbox_inches='tight', facecolor=BG)
    fig2.savefig("results/figures/fig_dmn_avb_contrast.pdf", bbox_inches='tight', facecolor=BG)
    plt.close(fig2)
    print("Saved Oracle Figures.")

if __name__ == "__main__":
    main()