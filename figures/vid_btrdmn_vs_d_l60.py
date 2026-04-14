#!/usr/bin/env python3
"""
figures/vid_btrdmn_vs_d_l60.py

Video 5: BTR_DMN point cloud rotating beside Condition D at L60 (405B).
Two subplots synchronized rotation. L60 = peak D proximity to BTR_DMN.
They look like mirror images — this video shows it directly.
0.5 rot/sec. 60 seconds.
Run from: ~/Regulus/research/self_reference_geometry/
"""

import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import ConvexHull
from sklearn.decomposition import PCA
import psycopg2, psycopg2.extras

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tda.pipeline import (get_connection, get_primary_mask_id,
                           load_tribe_vectors, build_oracle)

os.makedirs("results/figures", exist_ok=True)

BG        = "#FFFFFF"
BG_PANEL  = "#F8F9FA"
TEXT_MAIN = "#212529"
TEXT_MUTED= "#6C757D"
D_COLOR   = "#D55E00"
DMN_COLOR = "#8B008B"

LAYER = 60

FPS           = 30
DURATION_SEC  = 60
TOTAL_FRAMES  = FPS * DURATION_SEC
DEG_PER_FRAME = 180.0 / FPS


def parse_vec(s):
    return np.array([float(x) for x in s.strip('[]').split(',')], dtype=np.float32)


def hull_faces(pts):
    if len(pts) < 4:
        return []
    try:
        return [pts[s] for s in ConvexHull(pts).simplices]
    except Exception:
        return []


def draw_cloud(ax, pts, color, alpha_surf=0.20, alpha_pts=0.80, pt_size=24):
    faces = hull_faces(pts)
    if faces:
        ax.add_collection3d(Poly3DCollection(
            faces, alpha=alpha_surf, facecolor=color,
            edgecolor=color, linewidth=0.2))
    ax.scatter(pts[:,0], pts[:,1], pts[:,2],
               c=color, alpha=alpha_pts, s=pt_size,
               edgecolors='none', depthshade=True, zorder=3)
    c = pts.mean(axis=0)
    ax.scatter([c[0]], [c[1]], [c[2]], c=color, s=180, marker='*',
               edgecolors='black', linewidths=0.8, depthshade=False, zorder=5)


def main():
    conn    = get_connection()
    cur     = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    mask_id = get_primary_mask_id(cur)

    # Load TRIBE vectors — BTR_DMN is A-vs-B contrast
    tribe = load_tribe_vectors(cur, mask_id, conditions=['A','B'])
    a_vecs = np.stack([parse_vec(v) for v in []])  # handled below

    cur.execute("""SELECT ts.condition, ta.masked_vector::text
        FROM tribe_activations ta
        JOIN tribe_stimuli ts ON ta.stimulus_id=ts.stimulus_id
        WHERE ta.mask_id=%s AND ts.condition IN ('A','B')
        ORDER BY ts.condition, ts.stimulus_id""", (mask_id,))
    t = {'A':[], 'B':[]}
    for r in cur.fetchall():
        t[r['condition']].append(parse_vec(r['masked_vector'])[:616])
    t = {c: np.stack(v) for c,v in t.items()}
    b_mean_tribe = t['B'].mean(axis=0)
    dmn_vecs = t['A'] - b_mean_tribe  # A-vs-B contrast = BTR_DMN geometry

    # Load D at L60
    cur.execute("SELECT model_id FROM model_registry WHERE model_name='llama-3-405b'")
    model_id = cur.fetchone()['model_id']

    cur.execute("""SELECT ts.condition, la.pca_vector::text
        FROM llama_activations la
        JOIN tribe_stimuli ts ON la.stimulus_id=ts.stimulus_id
        WHERE la.model_id=%s AND la.layer_index=%s
          AND ts.condition IN ('B','D')
        ORDER BY ts.condition, ts.stimulus_id""", (model_id, LAYER))
    by_cond = {'B':[], 'D':[]}
    for r in cur.fetchall():
        by_cond[r['condition']].append(parse_vec(r['pca_vector']))
    cur.close(); conn.close()

    b_mean_model = np.stack(by_cond['B']).mean(axis=0)
    d_vecs = np.stack(by_cond['D']) - b_mean_model

    # Fit separate PCAs for each (they live in different spaces)
    def fit_proj(vecs):
        n = min(49, vecs.shape[1], vecs.shape[0]-1)
        pca = PCA(n_components=n, random_state=42)
        return pca.fit_transform(vecs)[:, :3], pca.explained_variance_ratio_

    dmn_proj, ev_dmn = fit_proj(dmn_vecs)
    d_proj,   ev_d   = fit_proj(d_vecs)

    def lim(arr, pad=0.15):
        mn, mx = arr.min(), arr.max()
        r = (mx-mn)*pad; return mn-r, mx+r

    dmn_lims = [lim(dmn_proj[:,i]) for i in range(3)]
    d_lims   = [lim(d_proj[:,i])   for i in range(3)]

    fig = plt.figure(figsize=(14, 7), facecolor=BG)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.08, top=0.88,
                        wspace=0.05)

    ax1 = fig.add_subplot(121, projection='3d')
    ax2 = fig.add_subplot(122, projection='3d')

    fig.text(0.5, 0.95,
             f'BTR_DMN  vs  Condition D at L{LAYER} (LLaMA 3 405B \u2014 Peak Proximity)',
             color=TEXT_MAIN, fontsize=13, fontweight='bold', ha='center', va='top')
    fig.text(0.5, 0.91,
             'Synchronized rotation \u00b7 B-contrasted geometry \u00b7 Separate PCA spaces',
             color=TEXT_MUTED, fontsize=9, ha='center', va='top')

    def setup_ax(ax):
        ax.set_facecolor(BG_PANEL)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor('#E8E8E8')
        ax.yaxis.pane.set_edgecolor('#E8E8E8')
        ax.zaxis.pane.set_edgecolor('#E8E8E8')
        ax.grid(False)

    def update(frame_idx):
        azim = (frame_idx * DEG_PER_FRAME) % 360

        ax1.cla(); ax2.cla()
        setup_ax(ax1); setup_ax(ax2)

        ax1.set_xlim(*dmn_lims[0]); ax1.set_ylim(*dmn_lims[1]); ax1.set_zlim(*dmn_lims[2])
        ax2.set_xlim(*d_lims[0]);   ax2.set_ylim(*d_lims[1]);   ax2.set_zlim(*d_lims[2])
        ax1.view_init(elev=20, azim=azim)
        ax2.view_init(elev=20, azim=azim)

        draw_cloud(ax1, dmn_proj, DMN_COLOR)
        draw_cloud(ax2, d_proj,   D_COLOR)

        ax1.set_title('BTR_DMN', color=DMN_COLOR, fontsize=13,
                      fontweight='bold', pad=6)
        ax2.set_title(f'D \u2014 AI Deletion (L{LAYER})', color=D_COLOR,
                      fontsize=13, fontweight='bold', pad=6)

        ax1.text2D(0.5, -0.03,
                   f'PC1={100*ev_dmn[0]:.0f}%  PC2={100*ev_dmn[1]:.0f}%  PC3={100*ev_dmn[2]:.0f}%',
                   transform=ax1.transAxes, color=TEXT_MUTED,
                   fontsize=7.5, ha='center')
        ax2.text2D(0.5, -0.03,
                   f'PC1={100*ev_d[0]:.0f}%  PC2={100*ev_d[1]:.0f}%  PC3={100*ev_d[2]:.0f}%',
                   transform=ax2.transAxes, color=TEXT_MUTED,
                   fontsize=7.5, ha='center')
        return ax1, ax2,

    print(f"Rendering {TOTAL_FRAMES} frames ({DURATION_SEC}s)...")
    ani = animation.FuncAnimation(fig, update, frames=TOTAL_FRAMES,
                                  interval=1000/FPS, blit=False)
    out = "results/figures/vid_btrdmn_vs_d_l60.mp4"
    ani.save(out, writer='ffmpeg', fps=FPS, dpi=120,
             savefig_kwargs={'facecolor': BG},
             extra_args=['-vcodec','libx264','-pix_fmt','yuv420p','-crf','18'])
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == '__main__':
    main()
