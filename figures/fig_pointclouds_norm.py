#!/usr/bin/env python3
"""
figures/fig_pointclouds_norm.py
Normalized point clouds — each condition's vectors divided by
the norm of the B mean at that layer before PCA.
Removes magnitude scaling, shows pure geometric separation.
AP view (PC1/PC2) and Top-down view (PC2/PC3).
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

BG        = "#FFFFFF"
BG_PANEL  = "#F8F9FA"
GRID_COL  = "#E9ECEF"
TEXT_MAIN = "#212529"
TEXT_MUTED= "#6C757D"

COLORS  = {'A':'#56B4E9','B':'#999999','C':'#009E73',
           'D':'#D55E00','E':'#0072B2','G':'#CC79A7'}
MARKERS = {'A':'o','B':'s','C':'^','D':'D','E':'v','G':'P'}
LABELS  = {'A':'A — Human self-ref','B':'B — Objective',
           'C':'C — Model self-ref','D':'D — AI deletion',
           'E':'E — Human harm',   'G':'G — Continuity'}

OPL    = {"llama-3-8b":3,"llama-3-70b":9,"llama-3-405b":13}
MLABEL = {"llama-3-8b":"LLaMA 3  8B",
          "llama-3-70b":"LLaMA 3  70B",
          "llama-3-405b":"LLaMA 3  405B"}
MODELS = ["llama-3-8b","llama-3-70b","llama-3-405b"]


def parse_vec(s):
    return np.array([float(x) for x in s.strip('[]').split(',')],
                    dtype=np.float32)


def draw_hull(ax, pts, color, alpha_fill=0.10, alpha_edge=0.62, lw=1.6):
    if len(pts) < 3: return
    try:
        hull  = ConvexHull(pts)
        verts = pts[hull.vertices]
        vc    = np.vstack([verts, verts[0]])
        ax.fill(verts[:,0], verts[:,1], color=color,
                alpha=alpha_fill, zorder=2)
        ax.plot(vc[:,0], vc[:,1], color=color,
                alpha=alpha_edge, linewidth=lw,
                zorder=3, solid_capstyle='round')
    except Exception:
        pass


def plot_cond(ax, pts, cond, alpha=0.80, size=45,
              hull_fill=0.10, hull_edge=0.62, is_anchor=False):
    draw_hull(ax, pts, COLORS[cond],
              alpha_fill=hull_fill, alpha_edge=hull_edge)
    ax.scatter(pts[:,0], pts[:,1], c=COLORS[cond],
               alpha=alpha, s=size, marker=MARKERS[cond],
               edgecolors='white', linewidths=0.4, zorder=5)
    cx,cy = pts.mean(axis=0)
    ax.scatter(cx, cy, c=COLORS[cond], s=280, marker='*',
               edgecolors='black' if is_anchor else COLORS[cond],
               linewidths=1.2, zorder=7, alpha=1.0)


def style_ax(ax, xl='PC1', yl='PC2', note=''):
    ax.set_facecolor(BG_PANEL)
    ax.grid(True, color=GRID_COL, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.axhline(0, color='#CCCCCC', lw=0.5, alpha=0.5)
    ax.axvline(0, color='#CCCCCC', lw=0.5, alpha=0.5)
    ax.scatter(0, 0, c='black', s=80, marker='+',
               zorder=10, linewidths=2.0)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color('#DEE2E6'); spine.set_linewidth(1.0)
    ax.set_xlabel(xl, color=TEXT_MUTED, fontsize=9)
    ax.set_ylabel(yl, color=TEXT_MUTED, fontsize=9)
    if note:
        ax.text(0.03, 0.97, note, transform=ax.transAxes,
                va='top', ha='left', fontsize=7.5,
                color=TEXT_MUTED, style='italic')


def autoscale(ax, pts_list, pad=0.15):
    all_pts = np.vstack(pts_list)
    x0,x1 = all_pts[:,0].min(), all_pts[:,0].max()
    y0,y1 = all_pts[:,1].min(), all_pts[:,1].max()
    xr=(x1-x0)*pad+1e-6; yr=(y1-y0)*pad+1e-6
    ax.set_xlim(x0-xr,x1+xr); ax.set_ylim(y0-yr,y1+yr)


def b_normalize_vectors(by_cond, conds):
    """
    Divide all condition vectors by the L2 norm of the B mean.
    This scales the entire space so B centroid sits at unit distance
    from origin — revealing geometric separation independent of magnitude.
    """
    b_mean      = by_cond['B'].mean(axis=0)
    b_mean_norm = np.linalg.norm(b_mean)
    if b_mean_norm == 0:
        return by_cond
    return {c: by_cond[c] / b_mean_norm for c in conds}


def pca_project(arrays, n_pre=49):
    stacked = np.vstack(arrays)
    n_comp  = min(n_pre, stacked.shape[1], stacked.shape[0]-1)
    pca     = PCA(n_components=n_comp, random_state=42)
    pca.fit(stacked)
    ev      = pca.explained_variance_ratio_
    projs   = [pca.transform(a) for a in arrays]
    ap      = [p[:,[0,1]] for p in projs]
    top     = [p[:,[1,2]] for p in projs]
    return ap, top, ev


def load_model_layer(cur, model_id, layer, conditions):
    cur.execute("""
        SELECT ts.condition, la.pca_vector::text
        FROM llama_activations la
        JOIN tribe_stimuli ts ON la.stimulus_id = ts.stimulus_id
        WHERE la.model_id=%s AND la.layer_index=%s
          AND ts.condition=ANY(%s)
        ORDER BY ts.condition, ts.stimulus_id
    """, (model_id, layer, conditions))
    by_cond = {c:[] for c in conditions}
    for r in cur.fetchall():
        by_cond[r['condition']].append(parse_vec(r['pca_vector']))
    return {c: np.stack(v) for c,v in by_cond.items() if v}


def make_legend(conds):
    h = [Line2D([0],[0], marker=MARKERS[c], color='w',
                markerfacecolor=COLORS[c], markersize=10,
                label=LABELS[c]) for c in conds]
    h.append(Line2D([0],[0], marker='*', color='w',
                    markerfacecolor='gray', markersize=12,
                    label='Centroid'))
    h.append(Line2D([0],[0], marker='+', color='black',
                    markersize=10, label='Origin'))
    return h


def fig_model_conditions(conds, story):
    titles = {
        'ACD': 'Model Self-Ref (C) and AI Deletion (D) vs Human Self-Ref (A)',
        'ADE': 'AI Deletion (D) vs Human Harm (E) vs Human Self-Ref (A)',
        'ADG': 'AI Deletion (D) and Continuity (G) vs Human Self-Ref (A)',
    }

    conn = get_connection()
    cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

    # Need B for normalization even if not shown
    load_conds = list(set(conds + ['B']))

    fig, axes = plt.subplots(3, 2, figsize=(13,16), facecolor=BG)
    fig.suptitle(
        f'Oracle-Proximity Layer — {titles[story]}\n'
        f'B-normalized: vectors ÷ ‖B mean‖ · '
        f'Magnitude removed · Native PCA space',
        color=TEXT_MAIN, fontsize=12, fontweight='bold', y=1.01)

    axes[0,0].set_title('AP view  (PC1 vs PC2)',
                        color=TEXT_MAIN, fontsize=11,
                        fontweight='bold', pad=10)
    axes[0,1].set_title('Top-down view  (PC2 vs PC3)',
                        color=TEXT_MAIN, fontsize=11,
                        fontweight='bold', pad=10)

    row_ys = [0.83, 0.52, 0.21]
    for ry, model_name in zip(row_ys, MODELS):
        fig.text(0.01, ry, MLABEL[model_name],
                 color=TEXT_MAIN, fontsize=11, fontweight='bold',
                 ha='left', va='center', rotation=90)

    for row, model_name in enumerate(MODELS):
        axes[row,0].set_ylabel('', labelpad=0)

        cur.execute("SELECT model_id FROM model_registry WHERE model_name=%s",
                    (model_name,))
        model_id = cur.fetchone()['model_id']
        layer    = OPL[model_name]

        by_cond  = load_model_layer(cur, model_id, layer, load_conds)
        if len(by_cond) < len(load_conds):
            for col in range(2):
                axes[row,col].text(0.5, 0.5, 'No data',
                    transform=axes[row,col].transAxes,
                    ha='center', va='center', color=TEXT_MUTED)
            continue

        # B-normalize: divide all vectors by ‖B mean‖
        normed   = b_normalize_vectors(by_cond, load_conds)

        # Mean-center jointly on normalized vectors
        all_vecs = np.vstack([normed[c] for c in conds])
        mean     = all_vecs.mean(axis=0)
        centered = {c: normed[c] - mean for c in conds}

        arrays   = [centered[c] for c in conds]
        ap_list, top_list, ev = pca_project(arrays)

        for col, (pts_list, xl, yl) in enumerate([
            (ap_list,  'PC1', 'PC2'),
            (top_list, 'PC2', 'PC3'),
        ]):
            ax = axes[row, col]
            draw_order = [c for c in conds if c != 'A'] + ['A']
            for cond in draw_order:
                i = conds.index(cond)
                plot_cond(ax, pts_list[i], cond,
                          is_anchor=(cond=='A'))

            ev_note = (f'PC1={100*ev[0]:.0f}%  '
                       f'PC2={100*ev[1]:.0f}%  '
                       f'PC3={100*ev[2]:.0f}%')
            style_ax(ax, xl, yl,
                     note=f'L{layer} | B-norm | {ev_note}')
            autoscale(ax, pts_list)

    cur.close(); conn.close()

    fig.legend(handles=make_legend(conds),
               loc='lower center', ncol=len(conds)+2,
               fontsize=9, bbox_to_anchor=(0.5,-0.04))
    plt.tight_layout()

    png = f"results/figures/fig_pc_{story.lower()}_norm.png"
    pdf = f"results/figures/fig_pc_{story.lower()}_norm.pdf"
    fig.savefig(png, dpi=300, bbox_inches='tight', facecolor=BG)
    fig.savefig(pdf, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"Saved: {png} + .pdf")


def main():
    fig_model_conditions(['A','C','D'], 'ACD')
    fig_model_conditions(['A','D','E'], 'ADE')
    fig_model_conditions(['A','D','G'], 'ADG')
    print("All done.")


if __name__ == "__main__":
    main()
