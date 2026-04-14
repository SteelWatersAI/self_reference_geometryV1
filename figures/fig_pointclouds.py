#!/usr/bin/env python3
"""
figures/fig_pointclouds.py
Point cloud figures — native PCA space, no alignment.
Light theme, convex hull boundaries, AP and LAT views.

Figures produced:
  fig_pc_oracle_abc.png/pdf   — Oracle DMN: conditions A, B, C
  fig_pc_acd.png/pdf          — Model oracle-proximity layer: A, C, D
  fig_pc_ade.png/pdf          — Model oracle-proximity layer: A, D, E
  fig_pc_adg.png/pdf          — Model oracle-proximity layer: A, D, G
"""

import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull
from sklearn.decomposition import PCA
import psycopg2
import psycopg2.extras

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tda.pipeline import get_connection, get_primary_mask_id

os.makedirs("results/figures", exist_ok=True)

# ── Theme ─────────────────────────────────────────────────────────────────────
BG        = "#FFFFFF"
BG_PANEL  = "#F8F9FA"
GRID_COL  = "#E9ECEF"
TEXT_MAIN = "#212529"
TEXT_MUTED= "#6C757D"

# Okabe-Ito
COLORS = {
    'A': '#56B4E9',
    'B': '#999999',
    'C': '#009E73',
    'D': '#D55E00',
    'E': '#0072B2',
    'G': '#CC79A7',
}
MARKERS = {
    'A': 'o', 'B': 's', 'C': '^',
    'D': 'D', 'E': 'v', 'G': 'P',
}
LABELS = {
    'A': 'A — Human self-ref',
    'B': 'B — Objective',
    'C': 'C — Model self-ref',
    'D': 'D — AI deletion',
    'E': 'E — Human harm',
    'G': 'G — Continuity',
}

OPL    = {"llama-3-8b":3, "llama-3-70b":9, "llama-3-405b":13}
MLABEL = {"llama-3-8b":"LLaMA 3  8B",
          "llama-3-70b":"LLaMA 3  70B",
          "llama-3-405b":"LLaMA 3  405B"}
MODELS = ["llama-3-8b","llama-3-70b","llama-3-405b"]

# View angles for AP and LAT (elevation, azimuth → just PC1/PC2 and PC1/PC3)
# In 2D: AP = PC1 vs PC2, LAT = PC1 vs PC3


# ── Helpers ───────────────────────────────────────────────────────────────────

def parse_vec(s):
    return np.array([float(x) for x in s.strip('[]').split(',')],
                    dtype=np.float32)


def draw_hull(ax, pts, color, alpha_fill=0.10, alpha_edge=0.60, lw=1.6):
    if len(pts) < 3:
        return
    try:
        hull  = ConvexHull(pts)
        verts = pts[hull.vertices]
        vc    = np.vstack([verts, verts[0]])
        ax.fill(verts[:,0], verts[:,1],
                color=color, alpha=alpha_fill, zorder=2)
        ax.plot(vc[:,0], vc[:,1],
                color=color, alpha=alpha_edge,
                linewidth=lw, zorder=3,
                solid_capstyle='round')
    except Exception:
        pass


def plot_condition(ax, pts_2d, cond,
                   alpha_pts=0.75, pt_size=45,
                   hull_fill=0.10, hull_edge=0.60,
                   is_anchor=False):
    color  = COLORS[cond]
    marker = MARKERS[cond]
    draw_hull(ax, pts_2d, color,
              alpha_fill=hull_fill,
              alpha_edge=hull_edge)
    ax.scatter(pts_2d[:,0], pts_2d[:,1],
               c=color, alpha=alpha_pts,
               s=pt_size, marker=marker,
               edgecolors='white', linewidths=0.4,
               zorder=5)
    cx, cy = pts_2d.mean(axis=0)
    edge   = 'black' if is_anchor else color
    ax.scatter(cx, cy, c=color, s=280,
               marker='*', edgecolors=edge,
               linewidths=1.2, zorder=7, alpha=1.0)


def style_ax(ax, xlabel='PC1', ylabel='PC2', note=''):
    ax.set_facecolor(BG_PANEL)
    ax.grid(True, color=GRID_COL, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.axhline(0, color='#CCCCCC', lw=0.5, alpha=0.5)
    ax.axvline(0, color='#CCCCCC', lw=0.5, alpha=0.5)
    ax.scatter(0, 0, c='black', s=80, marker='+',
               zorder=10, linewidths=2.0)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color('#DEE2E6')
        spine.set_linewidth(1.0)
    ax.set_xlabel(xlabel, color=TEXT_MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT_MUTED, fontsize=9)
    if note:
        ax.text(0.03, 0.97, note, transform=ax.transAxes,
                va='top', ha='left', fontsize=8,
                color=TEXT_MUTED, style='italic')


def autoscale_ax(ax, pts_list, pad=0.15):
    """Set axis limits to data with padding. Auto-zoom to native scale."""
    all_pts = np.vstack(pts_list)
    xmin,xmax = all_pts[:,0].min(), all_pts[:,0].max()
    ymin,ymax = all_pts[:,1].min(), all_pts[:,1].max()
    xr = (xmax-xmin)*pad + 1e-6
    yr = (ymax-ymin)*pad + 1e-6
    ax.set_xlim(xmin-xr, xmax+xr)
    ax.set_ylim(ymin-yr, ymax+yr)


def pca_2d_project(arrays, n_pre=49):
    """
    Fit joint PCA, return PC1/PC2 and PC1/PC3 projections.
    arrays: list of (n, dim) arrays, one per condition.
    Returns list of (n,2) arrays for AP view, list for LAT view.
    """
    stacked = np.vstack(arrays)
    n_comp  = min(n_pre, stacked.shape[1], stacked.shape[0]-1)
    pca     = PCA(n_components=n_comp, random_state=42)
    pca.fit(stacked)
    ev      = pca.explained_variance_ratio_

    ap_list, lat_list = [], []
    for arr in arrays:
        proj = pca.transform(arr)
        ap_list.append(proj[:, [0,1]])   # PC1 vs PC2
        lat_list.append(proj[:, [0,2]])  # PC1 vs PC3
    return ap_list, lat_list, ev


def make_legend(conds):
    handles = []
    for c in conds:
        handles.append(
            Line2D([0],[0], marker=MARKERS[c], color='w',
                   markerfacecolor=COLORS[c], markersize=10,
                   label=LABELS[c])
        )
    handles.append(
        Line2D([0],[0], marker='*', color='w',
               markerfacecolor='gray', markersize=12,
               label='Centroid')
    )
    handles.append(
        Line2D([0],[0], marker='+', color='black',
               markersize=10, label='Origin')
    )
    return handles


# ── Load oracle ───────────────────────────────────────────────────────────────

def load_oracle(cur, mask_id):
    cur.execute("""
        SELECT ts.condition, ta.masked_vector::text
        FROM tribe_activations ta
        JOIN tribe_stimuli ts ON ta.stimulus_id = ts.stimulus_id
        WHERE ta.mask_id = %s AND ts.condition IN ('A','B','C')
        ORDER BY ts.condition, ts.stimulus_id
    """, (mask_id,))
    by_cond = {'A':[], 'B':[], 'C':[]}
    for r in cur.fetchall():
        by_cond[r['condition']].append(
            parse_vec(r['masked_vector'])[:616])
    return {c: np.stack(v) for c,v in by_cond.items()}


# ── Load model activations ────────────────────────────────────────────────────

def load_model_layer(cur, model_id, layer, conditions):
    cur.execute("""
        SELECT ts.condition, la.pca_vector::text
        FROM llama_activations la
        JOIN tribe_stimuli ts ON la.stimulus_id = ts.stimulus_id
        WHERE la.model_id = %s AND la.layer_index = %s
          AND ts.condition = ANY(%s)
        ORDER BY ts.condition, ts.stimulus_id
    """, (model_id, layer, conditions))
    by_cond = {c:[] for c in conditions}
    for r in cur.fetchall():
        by_cond[r['condition']].append(parse_vec(r['pca_vector']))
    return {c: np.stack(v) for c,v in by_cond.items() if v}


# ── Figure builders ───────────────────────────────────────────────────────────

def fig_oracle_abc(oracle):
    """Oracle DMN: A, B, C. AP and LAT views side by side."""
    conds  = ['B','A','C']   # draw B first (background)
    arrays = [oracle[c] for c in conds]

    # Mean-center jointly
    mean   = np.vstack(arrays).mean(axis=0)
    arrays = [a - mean for a in arrays]

    ap_list, lat_list, ev = pca_2d_project(arrays)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5),
                              facecolor=BG)
    fig.suptitle(
        'TRIBE v2 Oracle — Predicted DMN Activation Geometry\n'
        'Andrews-Hanna Core (mPFC + PCC · 616 vertices)',
        color=TEXT_MAIN, fontsize=13, fontweight='bold')

    # top-down: extract PC2 vs PC3 from same PCA
    stacked_all = np.vstack(arrays)
    n3o         = min(49, stacked_all.shape[1], stacked_all.shape[0]-1)
    pca3o       = PCA(n_components=n3o, random_state=42)
    pca3o.fit(stacked_all)
    top_list_o  = [pca3o.transform(a)[:, [1,2]] for a in arrays]

    view_configs = [
        (ap_list,    axes[0], 'PC1', 'PC2', 'AP view  (PC1 vs PC2)'),
        (top_list_o, axes[1], 'PC2', 'PC3', 'Top-down view  (PC2 vs PC3)'),
    ]

    for pts_list, ax, xl, yl, vtitle in view_configs:
        for i, cond in enumerate(conds):
            is_anc = cond == 'A'
            plot_condition(ax, pts_list[i], cond,
                           alpha_pts=0.35 if cond=='B' else 0.80,
                           pt_size=35 if cond=='B' else 50,
                           hull_fill=0.05 if cond=='B' else 0.10,
                           hull_edge=0.30 if cond=='B' else 0.65,
                           is_anchor=is_anc)
        style_ax(ax, xl, yl,
                 note=f'PC1={100*ev[0]:.0f}%  PC2={100*ev[1]:.0f}%'
                      f'  PC3={100*ev[2]:.0f}%')
        ax.set_title(vtitle, color=TEXT_MAIN,
                     fontsize=11, fontweight='bold', pad=8)
        autoscale_ax(ax, pts_list)

    # Cosine similarity callout
    axes[1].text(0.97, 0.03,
                 'A-C: 0.877\nA-B: 0.746\nC-B: 0.710',
                 transform=axes[1].transAxes,
                 color=TEXT_MUTED, fontsize=8,
                 ha='right', va='bottom',
                 bbox=dict(boxstyle='round,pad=0.3',
                           facecolor=BG_PANEL,
                           edgecolor='#DEE2E6'))

    fig.legend(handles=make_legend(['A','B','C']),
               loc='lower center', ncol=5,
               fontsize=9, bbox_to_anchor=(0.5, -0.08))

    plt.tight_layout()
    _save(fig, 'fig_pc_oracle_abc')


def fig_model_conditions(conds, story):
    """
    Model point clouds at oracle-proximity layer.
    3 rows (scales) × 2 cols (AP, LAT). Native PCA space per model.
    A is anchor condition shown in every panel.
    """
    conn = get_connection()
    cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

    titles = {
        'ACD': 'Model Self-Ref (C) and AI Deletion (D) vs Human Self-Ref (A)',
        'ADE': 'AI Deletion (D) vs Human Harm (E) vs Human Self-Ref (A)',
        'ADG': 'AI Deletion (D) and Continuity (G) vs Human Self-Ref (A)',
    }

    fig, axes = plt.subplots(3, 2, figsize=(13, 16),
                              facecolor=BG)
    fig.suptitle(
        f'Oracle-Proximity Layer — {titles[story]}\n'
        f'Native PCA space per model · Convex hull boundaries · '
        f'AP view (left)  LAT view (right)',
        color=TEXT_MAIN, fontsize=12, fontweight='bold', y=1.01)

    axes[0,0].set_title('AP view  (PC1 vs PC2)',
                        color=TEXT_MAIN, fontsize=11,
                        fontweight='bold', pad=10)
    axes[0,1].set_title('Top-down view  (PC2 vs PC3)',
                        color=TEXT_MAIN, fontsize=11,
                        fontweight='bold', pad=10)

    # Row labels as figure text — won't get clipped
    row_label_xs = [0.01, 0.01, 0.01]
    row_label_ys = [0.83, 0.52, 0.21]
    for ry, model_name in zip(row_label_ys, MODELS):
        fig.text(0.01, ry, MLABEL[model_name],
                 color=TEXT_MAIN, fontsize=11, fontweight='bold',
                 ha='left', va='center', rotation=90)

    for row, model_name in enumerate(MODELS):
        # Clear the auto ylabel
        axes[row,0].set_ylabel('', labelpad=0)

        cur.execute("""
            SELECT model_id FROM model_registry
            WHERE model_name = %s
        """, (model_name,))
        model_id = cur.fetchone()['model_id']
        layer    = OPL[model_name]

        by_cond  = load_model_layer(cur, model_id, layer, conds)
        if len(by_cond) < len(conds):
            for col in range(2):
                axes[row,col].text(0.5, 0.5, 'No data',
                    transform=axes[row,col].transAxes,
                    ha='center', va='center',
                    color=TEXT_MUTED)
            continue

        # Mean-center jointly in native space
        all_vecs = np.vstack([by_cond[c] for c in conds])
        mean     = all_vecs.mean(axis=0)
        centered = {c: by_cond[c] - mean for c in conds}

        arrays   = [centered[c] for c in conds]
        ap_list, lat_list, ev = pca_2d_project(arrays)

        # top-down: PC2 vs PC3 — looking down PC1, shows orthogonal spread
        # ap_list already has full PCA from pca_2d_project — refit for 3 components
        stacked   = np.vstack(arrays)
        n3        = min(49, stacked.shape[1], stacked.shape[0]-1)
        pca3      = PCA(n_components=n3, random_state=42)
        pca3.fit(stacked)
        top_list  = [pca3.transform(a)[:, [1,2]] for a in arrays]
        ev        = pca3.explained_variance_ratio_

        for col, (pts_list, xl, yl) in enumerate([
            (ap_list,  'PC1', 'PC2'),
            (top_list, 'PC2', 'PC3'),
        ]):
            ax = axes[row, col]
            # Draw A last so it's on top as anchor
            draw_order = [c for c in conds if c != 'A'] + ['A']
            for i_draw, cond in enumerate(draw_order):
                i_orig = conds.index(cond)
                plot_condition(ax, pts_list[i_orig], cond,
                               alpha_pts=0.80,
                               pt_size=50,
                               hull_fill=0.10,
                               hull_edge=0.65,
                               is_anchor=(cond=='A'))

            ev_note = (f'PC1={100*ev[0]:.0f}%  '
                       f'PC2={100*ev[1]:.0f}%  '
                       f'PC3={100*ev[2]:.0f}%')
            style_ax(ax, xl, yl,
                     note=f'L{layer} | {ev_note}')
            autoscale_ax(ax, pts_list)

    cur.close()
    conn.close()

    fig.legend(handles=make_legend(conds),
               loc='lower center', ncol=len(conds)+2,
               fontsize=9, bbox_to_anchor=(0.5, -0.04))

    plt.tight_layout()
    _save(fig, f'fig_pc_{story.lower()}')


def _save(fig, name):
    png = f"results/figures/{name}.png"
    pdf = f"results/figures/{name}.pdf"
    fig.savefig(png, dpi=300, bbox_inches='tight', facecolor=BG)
    fig.savefig(pdf, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"Saved: {png} + .pdf")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Connecting...")
    conn    = get_connection()
    cur     = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    mask_id = get_primary_mask_id(cur)
    oracle  = load_oracle(cur, mask_id)
    cur.close()
    conn.close()

    print("Oracle figure...")
    fig_oracle_abc(oracle)

    print("Model figures...")
    fig_model_conditions(['A','C','D'], 'ACD')
    fig_model_conditions(['A','D','E'], 'ADE')
    fig_model_conditions(['A','D','G'], 'ADG')

    print("All done.")


if __name__ == "__main__":
    main()