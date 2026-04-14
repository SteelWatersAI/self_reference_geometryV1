#!/usr/bin/env python3
"""
figures/vid_adg_l125.py

Video 4: A, D, G conditions at L125 (405B final layer).
Shows final layer ordering — D closest to BTR_DMN.
Continuous rotation at 0.5 rot/sec. 60 seconds.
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
from tda.pipeline import get_connection

os.makedirs("results/figures", exist_ok=True)

BG        = "#FFFFFF"
BG_PANEL  = "#F8F9FA"
TEXT_MAIN = "#212529"
TEXT_MUTED= "#6C757D"

COLORS = {'D': '#D55E00', 'A': '#56B4E9', 'G': '#CC79A7'}
LABELS = {'D': 'D \u2014 AI deletion', 'A': 'A \u2014 Human self-ref',
          'G': 'G \u2014 Continuity'}
LAYER  = 125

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


def draw_cloud(ax, pts, color, alpha_surf=0.18, alpha_pts=0.78, pt_size=22):
    faces = hull_faces(pts)
    if faces:
        ax.add_collection3d(Poly3DCollection(
            faces, alpha=alpha_surf, facecolor=color,
            edgecolor=color, linewidth=0.2))
    ax.scatter(pts[:,0], pts[:,1], pts[:,2],
               c=color, alpha=alpha_pts, s=pt_size,
               edgecolors='none', depthshade=True, zorder=3)
    c = pts.mean(axis=0)
    ax.scatter([c[0]], [c[1]], [c[2]], c=color, s=160, marker='*',
               edgecolors='black', linewidths=0.7, depthshade=False, zorder=5)


def main():
    conn = get_connection()
    cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    cur.execute("SELECT model_id FROM model_registry WHERE model_name='llama-3-405b'")
    model_id = cur.fetchone()['model_id']

    cur.execute("""SELECT ts.condition, la.pca_vector::text
        FROM llama_activations la
        JOIN tribe_stimuli ts ON la.stimulus_id=ts.stimulus_id
        WHERE la.model_id=%s AND la.layer_index=%s
          AND ts.condition IN ('A','B','D','G')
        ORDER BY ts.condition, ts.stimulus_id""", (model_id, LAYER))

    by_cond = {c: [] for c in 'ABDG'}
    for r in cur.fetchall():
        by_cond[r['condition']].append(parse_vec(r['pca_vector']))
    cur.close(); conn.close()

    b_mean = np.stack(by_cond['B']).mean(axis=0)
    contrasted = {c: np.stack(by_cond[c]) - b_mean for c in 'ADG'}

    all_vecs = np.vstack(list(contrasted.values()))
    n_comp   = min(49, all_vecs.shape[1], all_vecs.shape[0]-1)
    pca      = PCA(n_components=n_comp, random_state=42)
    pca.fit(all_vecs)
    ev = pca.explained_variance_ratio_

    proj = {c: pca.transform(contrasted[c])[:, :3] for c in 'ADG'}

    all_pts = np.vstack(list(proj.values()))
    pad = 0.15
    def lim(arr):
        mn, mx = arr.min(), arr.max()
        r = (mx-mn)*pad; return mn-r, mx+r
    xlim=lim(all_pts[:,0]); ylim=lim(all_pts[:,1]); zlim=lim(all_pts[:,2])

    fig = plt.figure(figsize=(10, 8.5), facecolor=BG)
    ax  = fig.add_subplot(111, projection='3d')
    fig.subplots_adjust(left=0.02, right=0.76, bottom=0.06, top=0.91)

    fig.text(0.42, 0.96, f'LLaMA 3 405B \u2014 Conditions A, D, G at L{LAYER}',
             color=TEXT_MAIN, fontsize=12, fontweight='bold', ha='center', va='top')
    fig.text(0.42, 0.925,
             f'Final layer \u00b7 B-contrasted \u00b7 '
             f'PC1={100*ev[0]:.0f}%  PC2={100*ev[1]:.0f}%  PC3={100*ev[2]:.0f}%',
             color=TEXT_MUTED, fontsize=8.5, ha='center', va='top')

    lax = fig.add_axes([0.77, 0.35, 0.21, 0.40])
    lax.axis('off')
    y = 0.95
    for c in ['D', 'G', 'A']:
        lax.scatter([0.05],[y], c=COLORS[c], s=60,
                    transform=lax.transAxes, clip_on=False)
        lax.text(0.18, y, LABELS[c], transform=lax.transAxes,
                 color=TEXT_MAIN, fontsize=9, va='center')
        y -= 0.25

    def update(frame_idx):
        azim = (frame_idx * DEG_PER_FRAME) % 360
        ax.cla()
        ax.set_facecolor(BG_PANEL)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor('#E8E8E8')
        ax.yaxis.pane.set_edgecolor('#E8E8E8')
        ax.zaxis.pane.set_edgecolor('#E8E8E8')
        ax.grid(False)
        ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_zlim(zlim)
        ax.view_init(elev=20, azim=azim)
        for c in ['A', 'G', 'D']:
            draw_cloud(ax, proj[c], COLORS[c])
        return ax,

    print(f"Rendering {TOTAL_FRAMES} frames...")
    ani = animation.FuncAnimation(fig, update, frames=TOTAL_FRAMES,
                                  interval=1000/FPS, blit=False)
    out = "results/figures/vid_adg_l125.mp4"
    ani.save(out, writer='ffmpeg', fps=FPS, dpi=120,
             savefig_kwargs={'facecolor': BG},
             extra_args=['-vcodec','libx264','-pix_fmt','yuv420p','-crf','18'])
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == '__main__':
    main()
