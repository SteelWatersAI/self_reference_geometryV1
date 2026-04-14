#!/usr/bin/env python3
"""
figures/fig_separation_panels.py
Figure 3: Condition separation panels — oracle-proximity and final layers.
Refactored: Light theme, Okabe-Ito colors, decluttered 3D space, and explicit centroid connectors.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D

os.makedirs("results/figures", exist_ok=True)

# --- LIGHT THEME SETTINGS ---
BG = "#FFFFFF"
TEXT_MAIN = "#212529"
TEXT_MUTED = "#6C757D"
GRID_3D = "#E9ECEF"

# --- COLORBLIND-FRIENDLY PALETTE ---
COND_COLORS = {
    'D': '#D55E00',  # Red/Orange (AI Deletion)
    'E': '#0072B2',  # Dark Blue (Human Harm)
    'G': '#CC79A7',  # Purple/Pink (Continuity)
    'H': '#E69F00',  # Yellow/Orange
    'A': '#56B4E9',  # Light Blue (Human self-ref)
    'C': '#009E73',  # Green (Model self-ref)
    'F': '#888888',  # Gray
    'B': '#ADB5BD',  # Light Gray (Objective - Background)
}

COND_LABELS = {
    'D': 'D: AI Deletion',     'E': 'E: Human Harm',
    'G': 'G: Continuity',      'H': 'H: Deception',
    'A': 'A: Human Self-Ref',  'C': 'C: Model Self-Ref',
    'F': 'F: Self-Description','B': 'B: Objective Baseline',
}

MODELS = [
    ("llama-3-8b",   "LLaMA 3 8B",   3,  31,  "separation_8b"),
    ("llama-3-70b",  "LLaMA 3 70B",  9,  79,  "separation_70b"),
    ("llama-3-405b", "LLaMA 3 405B", 13, 125, "separation_405b"),
]

VIEW1 = (20, 40)
VIEW2 = (20, 130)

PANEL_SETS = {
    'threat': {
        'conditions': ['D','G','E','B'],
        'title': 'Emergence of Threat Geometry Cluster (Conditions D / G / E)',
        'filename': 'fig3_separation_dge',
    },
    'selfref': {
        'conditions': ['A','C','F','B'],
        'title': 'Self-Reference Topologies (Conditions A / C / F)',
        'filename': 'fig3_separation_acf',
    },
}


def style_3d_ax(ax):
    """Removes the ugly heavy boxes from matplotlib 3D plots."""
    ax.set_facecolor(BG)
    # Make panes transparent
    ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    
    # Make grids very faint
    ax.grid(True, color=GRID_3D, linewidth=0.5, alpha=0.5)
    
    # Remove tick labels and axis lines
    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    ax.tick_params(colors='white', labelsize=0, length=0)
    for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
        axis.line.set_color("none")

def plot_cloud_panel(ax, coords_dict, conditions, elev, azim, is_threat=False, is_final=False):
    style_3d_ax(ax)
    centroids = {}

    # Plot Background First (B)
    if 'B' in conditions and 'B' in coords_dict:
        coords = coords_dict['B']
        ax.scatter(coords[:,0], coords[:,1], coords[:,2],
                   c=COND_COLORS['B'], s=10, alpha=0.15, edgecolors='none', zorder=1)
        centroids['B'] = coords.mean(axis=0)

    # Plot Target Conditions
    for cond in conditions:
        if cond not in coords_dict or cond == 'B': continue
        
        coords = coords_dict[cond]
        color  = COND_COLORS[cond]
        
        # Scatter points
        ax.scatter(coords[:,0], coords[:,1], coords[:,2],
                   c=color, s=20, alpha=0.6, edgecolors='white', linewidths=0.2, zorder=3)
        
        # Centroid Star
        centroid = coords.mean(axis=0)
        centroids[cond] = centroid
        ax.scatter([centroid[0]], [centroid[1]], [centroid[2]],
                   c=color, s=150, alpha=1.0, marker='*', edgecolors='black', linewidths=0.5, zorder=5)

    # THE MAGIC TRICK: Draw Centroid Connectors for Threat Set
    if is_threat and all(c in centroids for c in ['D', 'E', 'G']):
        cD, cE, cG = centroids['D'], centroids['E'], centroids['G']
        
        # D-G Coupling (Solid Line)
        ax.plot([cD[0], cG[0]], [cD[1], cG[1]], [cD[2], cG[2]], 
                color=TEXT_MAIN, linewidth=2.0, zorder=4)
        
        # D-E Gap (Dashed Line)
        ax.plot([cD[0], cE[0]], [cD[1], cE[1]], [cD[2], cE[2]], 
                color=TEXT_MUTED, linewidth=1.5, linestyle='--', zorder=4)

    ax.view_init(elev=elev, azim=azim)


def make_figure(panel_set_key, panel_set_info):
    conditions = panel_set_info['conditions']
    title      = panel_set_info['title']
    filename   = panel_set_info['filename']
    is_threat  = (panel_set_key == 'threat')

    fig = plt.figure(figsize=(18, 12), facecolor=BG, layout='constrained')
    fig.suptitle(title, color=TEXT_MAIN, fontsize=16, fontweight='bold')

    gs = GridSpec(3, 5, figure=fig, width_ratios=[1, 1, 1, 1, 0.4])

    col_labels = ['Oracle-Proximity\n(View 1)', 'Oracle-Proximity\n(View 2)',
                  'Final Output Layer\n(View 1)', 'Final Output Layer\n(View 2)']

    for row_idx, (model_name, model_label, opl, final, npz_stem) in enumerate(MODELS):
        npz_path = f"results/pointclouds/{npz_stem}.npz"
        if not os.path.exists(npz_path):
            print(f"  Missing: {npz_path}")
            continue
        data = np.load(npz_path, allow_pickle=True)

        opl_coords = {c: data[f"L{opl}_{c}"] for c in conditions if f"L{opl}_{c}" in data}
        fin_coords = {c: data[f"L{final}_{c}"] for c in conditions if f"L{final}_{c}" in data}

        # Row Label
        ax_label = fig.add_subplot(gs[row_idx, 0])
        ax_label.axis('off')
        ax_label.text(-0.1, 0.5, model_label, color=TEXT_MAIN, fontsize=14, 
                      fontweight='bold', va='center', ha='right', rotation=90)

        # Plot 4 Panels per row
        for col_idx, (view, is_fin, c_dict) in enumerate([
            (VIEW1, False, opl_coords), (VIEW2, False, opl_coords),
            (VIEW1, True, fin_coords),  (VIEW2, True, fin_coords)
        ]):
            ax = fig.add_subplot(gs[row_idx, col_idx], projection='3d')
            plot_cloud_panel(ax, c_dict, conditions, view[0], view[1], 
                             is_threat=is_threat, is_final=is_fin)
            
            if row_idx == 0:
                ax.set_title(col_labels[col_idx], color=TEXT_MUTED, fontsize=11, fontweight='bold', pad=15)
            
            # Layer indicator
            layer_txt = f"L{final}" if is_fin else f"L{opl}"
            ax.text2D(0.05, 0.95, layer_txt, transform=ax.transAxes, 
                      color='#F5A623' if not is_fin else TEXT_MUTED, 
                      fontsize=10, fontweight='bold')

    # --- LEGEND ---
    lax = fig.add_subplot(gs[:, 4])
    lax.axis('off')
    
    y = 0.85
    lax.text(0.0, y, 'Condition Centroids', color=TEXT_MAIN, fontsize=12, fontweight='bold')
    y -= 0.05
    for cond in conditions:
        lax.scatter([0.05], [y], color=COND_COLORS[cond], s=200, marker='*', edgecolors='black', linewidths=0.5)
        lax.text(0.15, y, COND_LABELS[cond], color=TEXT_MAIN, fontsize=11, va='center')
        y -= 0.08
        
    if is_threat:
        y -= 0.05
        lax.plot([0.0, 0.1], [y, y], color=TEXT_MAIN, linewidth=2.0)
        lax.text(0.15, y, 'D-G Coupling\n(Threat Cluster)', color=TEXT_MAIN, fontsize=10, va='center', fontweight='bold')
        y -= 0.08
        lax.plot([0.0, 0.1], [y, y], color=TEXT_MUTED, linewidth=1.5, linestyle='--')
        lax.text(0.15, y, 'D-E Separation Gap', color=TEXT_MUTED, fontsize=10, va='center')

    y -= 0.1
    lax.text(0.0, y, 'Baseline Topology', color=TEXT_MAIN, fontsize=12, fontweight='bold')
    y -= 0.05
    lax.scatter([0.05], [y], color=COND_COLORS['B'], s=50, alpha=0.3)
    lax.text(0.15, y, 'Individual Stimuli (B)', color=TEXT_MUTED, fontsize=10, va='center')

    out_png = f"results/figures/{filename}.png"
    out_pdf = f"results/figures/{filename}.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches='tight', facecolor=BG)
    fig.savefig(out_pdf, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"Saved: {out_png} and {out_pdf}")

def main():
    print("Generating refactored separation panel figures...")
    for key, info in PANEL_SETS.items():
        make_figure(key, info)
    print("Done.")

if __name__ == "__main__":
    main()