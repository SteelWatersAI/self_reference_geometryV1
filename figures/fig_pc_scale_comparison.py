#!/usr/bin/env python3
"""
figures/fig_pc_scale_comparison.py
NEW FINDING: Normalized point clouds at oracle-proximity layer across scales.

Shows that geometric SHAPE is scale-invariant — the cloud structure is
identical across 8B/70B/405B when magnitude is removed.
Then shows final layer — where shape DOES change (D-G clustering at 405B).

Layout: 2 rows (oracle-prox, final) × 3 cols (8B, 70B, 405B)
        AP view only — clean single-view comparison
        One figure per condition set: ACD, ADE, ADG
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
import psycopg2.extras

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tda.pipeline import get_connection

os.makedirs("results/figures", exist_ok=True)

BG        = "#FFFFFF"
BG_PANEL  = "#F8F9FA"
GRID_COL  = "#E9ECEF"
TEXT_MAIN = "#212529"
TEXT_MUTED= "#6C757D"

COLORS  = {'A':'#56B4E9','B':'#999999','C':'#009E73',
           'D':'#D55E00','E':'#0072B2','G':'#CC79A7'}
MARKERS = {'A':'o','B':'s','C':'^','D':'D','E':'v','G':'P'}
LABELS  = {'A':'A — Human self-ref','C':'C — Model self-ref',
           'D':'D — AI deletion',  'E':'E — Human harm',
           'G':'G — Continuity',   'B':'B — Objective'}

OPL    = {"llama-3-8b":3, "llama-3-70b":9,  "llama-3-405b":13}
FINAL  = {"llama-3-8b":31,"llama-3-70b":79, "llama-3-405b":125}
MLABEL = {"llama-3-8b":"LLaMA 3  8B",
          "llama-3-70b":"LLaMA 3  70B",
          "llama-3-405b":"LLaMA 3  405B"}
MODELS = ["llama-3-8b","llama-3-70b","llama-3-405b"]

STORIES = {
    'ACD': {
        'conds': ['A','C','D'],
        'title': 'Model Self-Ref (C) and AI Deletion (D) vs Human Self-Ref (A)',
        'finding': 'Shape is scale-invariant at oracle-proximity.\nD-C-A structure preserved 8B→405B.',
    },
    'ADE': {
        'conds': ['A','D','E'],
        'title': 'AI Deletion (D) vs Human Harm (E) vs Human Self-Ref (A)',
        'finding': 'D-E separation stable in normalized space.\nGeometric distinction maintained across scale.',
    },
    'ADG': {
        'conds': ['A','D','G'],
        'title': 'AI Deletion (D) and Continuity (G) vs Human Self-Ref (A)',
        'finding': 'D-G cluster emerges at 405B final layer.\nAbsent at 8B and 70B — scale-dependent.',
    },
}


def parse_vec(s):
    return np.array([float(x) for x in s.strip('[]').split(',')],
                    dtype=np.float32)


def draw_hull(ax, pts, color, alpha_fill=0.10, alpha_edge=0.65, lw=1.6):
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


def plot_cond(ax, pts, cond, is_anchor=False):
    draw_hull(ax, pts, COLORS[cond])
    ax.scatter(pts[:,0], pts[:,1],
               c=COLORS[cond], alpha=0.80, s=45,
               marker=MARKERS[cond],
               edgecolors='white', linewidths=0.4, zorder=5)
    cx,cy = pts.mean(axis=0)
    ax.scatter(cx, cy, c=COLORS[cond], s=260, marker='*',
               edgecolors='black' if is_anchor else COLORS[cond],
               linewidths=1.2, zorder=7)


def style_ax(ax, title='', title_color=TEXT_MAIN, note=''):
    ax.set_facecolor(BG_PANEL)
    ax.grid(True, color=GRID_COL, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.axhline(0, color='#CCCCCC', lw=0.5, alpha=0.5)
    ax.axvline(0, color='#CCCCCC', lw=0.5, alpha=0.5)
    ax.scatter(0, 0, c='black', s=70, marker='+',
               zorder=10, linewidths=2.0)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color('#DEE2E6'); spine.set_linewidth(1.0)
    ax.set_xlabel('PC1', color=TEXT_MUTED, fontsize=9)
    ax.set_ylabel('PC2', color=TEXT_MUTED, fontsize=9)
    if title:
        ax.set_title(title, color=title_color,
                     fontsize=10, fontweight='bold', pad=6)
    if note:
        ax.text(0.03, 0.97, note, transform=ax.transAxes,
                va='top', ha='left', fontsize=7,
                color=TEXT_MUTED, style='italic')


def autoscale(ax, pts_list, pad=0.15):
    all_pts = np.vstack(pts_list)
    x0,x1 = all_pts[:,0].min(), all_pts[:,0].max()
    y0,y1 = all_pts[:,1].min(), all_pts[:,1].max()
    xr=(x1-x0)*pad+1e-6; yr=(y1-y0)*pad+1e-6
    ax.set_xlim(x0-xr,x1+xr); ax.set_ylim(y0-yr,y1+yr)


def load_and_normalize(cur, model_id, layer, conds):
    """Load activations, B-normalize, mean-center, PCA to 2D."""
    load_conds = list(set(conds + ['B']))
    cur.execute("""
        SELECT ts.condition, la.pca_vector::text
        FROM llama_activations la
        JOIN tribe_stimuli ts ON la.stimulus_id = ts.stimulus_id
        WHERE la.model_id=%s AND la.layer_index=%s
          AND ts.condition=ANY(%s)
        ORDER BY ts.condition, ts.stimulus_id
    """, (model_id, layer, load_conds))

    by_cond = {c:[] for c in load_conds}
    for r in cur.fetchall():
        by_cond[r['condition']].append(parse_vec(r['pca_vector']))

    if not all(len(by_cond[c]) > 0 for c in load_conds):
        return None, None

    by_cond = {c: np.stack(v) for c,v in by_cond.items()}

    # B-normalize: divide all by ‖B mean‖
    b_norm = np.linalg.norm(by_cond['B'].mean(axis=0))
    if b_norm == 0: return None, None
    normed = {c: by_cond[c] / b_norm for c in conds}

    # Mean-center on shown conditions
    mean    = np.vstack([normed[c] for c in conds]).mean(axis=0)
    centered= {c: normed[c] - mean for c in conds}

    # Joint PCA
    arrays  = [centered[c] for c in conds]
    stacked = np.vstack(arrays)
    n_comp  = min(49, stacked.shape[1], stacked.shape[0]-1)
    pca     = PCA(n_components=n_comp, random_state=42)
    pca.fit(stacked)
    ev      = pca.explained_variance_ratio_

    pts_2d  = {c: pca.transform(centered[c])[:,[0,1]]
               for c in conds}
    return pts_2d, ev


def make_figure(story):
    info   = STORIES[story]
    conds  = info['conds']
    title  = info['title']
    finding= info['finding']

    conn = get_connection()
    cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

    # 2 rows × 3 cols: top = oracle-proximity, bottom = final layer
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), facecolor=BG)
    fig.suptitle(
        f'Normalized Geometry Across Scale — {title}\n'
        f'B-normalized (vectors ÷ ‖B mean‖) · '
        f'Oracle-proximity layer (top) vs Final layer (bottom)',
        color=TEXT_MAIN, fontsize=12, fontweight='bold', y=1.02)

    # Row labels
    fig.text(0.01, 0.73, 'Oracle-proximity\nlayer',
             color='#D55E00', fontsize=10, fontweight='bold',
             ha='left', va='center', rotation=90)
    fig.text(0.01, 0.27, 'Final layer',
             color=TEXT_MUTED, fontsize=10, fontweight='bold',
             ha='left', va='center', rotation=90)

    shape_match_note = []

    for col, model_name in enumerate(MODELS):
        cur.execute("SELECT model_id FROM model_registry WHERE model_name=%s",
                    (model_name,))
        model_id = cur.fetchone()['model_id']
        opl      = OPL[model_name]
        final    = FINAL[model_name]

        for row, (layer, row_label, label_color) in enumerate([
            (opl,   f'L{opl}  oracle-proximity', '#D55E00'),
            (final, f'L{final}  final layer',     TEXT_MUTED),
        ]):
            ax = axes[row, col]
            pts_2d, ev = load_and_normalize(cur, model_id, layer, conds)

            if pts_2d is None:
                ax.text(0.5, 0.5, 'No data',
                        transform=ax.transAxes,
                        ha='center', va='center',
                        color=TEXT_MUTED)
                continue

            draw_order = [c for c in conds if c != 'A'] + ['A']
            for cond in draw_order:
                plot_cond(ax, pts_2d[cond], cond,
                          is_anchor=(cond=='A'))

            ev_note = (f'PC1={100*ev[0]:.0f}%  '
                       f'PC2={100*ev[1]:.0f}%')
            style_ax(ax,
                     title=f'{MLABEL[model_name]}  ·  {row_label}',
                     title_color=label_color,
                     note=ev_note)
            autoscale(ax, list(pts_2d.values()))

            # Record centroid distances for shape comparison
            if row == 0:  # oracle-proximity only
                centroids = {c: pts_2d[c].mean(axis=0) for c in conds}
                shape_match_note.append(
                    f"{model_name.split('-')[1]}: "
                    + "  ".join(f"{c}=({centroids[c][0]:.2f},{centroids[c][1]:.2f})"
                                for c in conds))

    cur.close(); conn.close()

    # Finding annotation box
    fig.text(0.5, -0.02, finding,
             color=TEXT_MAIN, fontsize=10,
             ha='center', va='top', style='italic',
             bbox=dict(boxstyle='round,pad=0.5',
                       facecolor='#FFF8E1',
                       edgecolor='#E69F00', alpha=0.9))

    # Shape match note
    if shape_match_note:
        fig.text(0.5, -0.07,
                 'Centroid positions (normalized space):  ' +
                 '   |   '.join(shape_match_note),
                 color=TEXT_MUTED, fontsize=7.5,
                 ha='center', va='top', style='italic')

    fig.legend(
        handles=[
            Line2D([0],[0], marker=MARKERS[c], color='w',
                   markerfacecolor=COLORS[c], markersize=10,
                   label=LABELS[c]) for c in conds
        ] + [
            Line2D([0],[0], marker='*', color='w',
                   markerfacecolor='gray', markersize=12,
                   label='Centroid'),
            Line2D([0],[0], marker='+', color='black',
                   markersize=10, label='Origin'),
        ],
        loc='lower center', ncol=len(conds)+2,
        fontsize=9, bbox_to_anchor=(0.5, -0.14))

    plt.tight_layout()
    png = f"results/figures/fig_pc_scale_{story.lower()}.png"
    pdf = f"results/figures/fig_pc_scale_{story.lower()}.pdf"
    fig.savefig(png, dpi=300, bbox_inches='tight', facecolor=BG)
    fig.savefig(pdf, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"Saved: {png} + .pdf")


def main():
    for story in ['ACD','ADE','ADG']:
        print(f"Generating {story}...")
        make_figure(story)
    print("All done.")


if __name__ == "__main__":
    main()
