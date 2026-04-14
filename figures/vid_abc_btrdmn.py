#!/usr/bin/env python3
"""
figures/vid_abc_btrdmn.py

Video 1: A, B, C conditions + BTR_DMN rotating together.
Shows condition separation and BTR_DMN reference shape.
Static point cloud — continuous rotation at 0.5 rot/sec.
60 seconds total (30 full rotations).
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

COLORS = {
    'A':       '#56B4E9',
    'C':       '#009E73',
    'B':       '#AAAAAA',
    'BTR_DMN': '#8B008B',
}
LABELS = {
    'A':       'A \u2014 Human self-ref',
    'C':       'C \u2014 Model self-ref',
    'B':       'B \u2014 Objective baseline',
    'BTR_DMN': 'BTR_DMN',
}

FPS           = 30
DURATION_SEC  = 60
TOTAL_FRAMES  = FPS * DURATION_SEC
DEG_PER_FRAME = 90.0 / FPS   # 0.25 rot/sec   # 0.5 rot/sec — slower for static view


def parse_vec(s):
    return np.array([float(x) for x in s.strip('[]').split(',')], dtype=np.float32)


def hull_faces(pts):
    if len(pts) < 4:
        return []
    try:
        return [pts[s] for s in ConvexHull(pts).simplices]
    except Exception:
        return []


def draw_cloud(ax, pts, color, alpha_surf=0.18, alpha_pts=0.75,
               pt_size=20, marker='o'):
    faces = hull_faces(pts)
    if faces:
        ax.add_collection3d(Poly3DCollection(
            faces, alpha=alpha_surf, facecolor=color,
            edgecolor=color, linewidth=0.2))
    ax.scatter(pts[:,0], pts[:,1], pts[:,2],
               c=color, alpha=alpha_pts, s=pt_size,
               marker=marker, edgecolors='none',
               depthshade=True, zorder=3)
    c = pts.mean(axis=0)
    ax.scatter([c[0]], [c[1]], [c[2]], c=color, s=150, marker='*',
               edgecolors='black', linewidths=0.7, depthshade=False, zorder=5)


def main():
    print("Loading BTR_DMN and model vectors...")
    conn    = get_connection()
    cur     = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    mask_id = get_primary_mask_id(cur)

    # Load TRIBE vectors for A, B, C
    cur.execute("""SELECT ts.condition, ta.masked_vector::text
        FROM tribe_activations ta
        JOIN tribe_stimuli ts ON ta.stimulus_id=ts.stimulus_id
        WHERE ta.mask_id=%s AND ts.condition IN ('A','B','C')
        ORDER BY ts.condition, ts.stimulus_id""", (mask_id,))
    tribe = {'A':[], 'B':[], 'C':[]}
    for r in cur.fetchall():
        tribe[r['condition']].append(parse_vec(r['masked_vector'])[:616])
    tribe = {c: np.stack(v) for c,v in tribe.items()}

    # Build BTR_DMN from A-B contrast
    tribe_ab = load_tribe_vectors(cur, mask_id, conditions=['A','B'])
    oracle_vecs, _ = build_oracle(tribe_ab)  # returns (vecs, dgm)

    cur.close(); conn.close()

    # Use the oracle centroid cloud as BTR_DMN representation
    # oracle_vecs is the A-vs-B contrast vectors
    b_mean = tribe['B'].mean(axis=0)
    a_contrast = tribe['A'] - b_mean
    c_contrast = tribe['C'] - b_mean
    b_contrast = tribe['B'] - b_mean

    # Global PCA across all
    all_vecs = np.vstack([a_contrast, c_contrast, b_contrast])
    n_comp   = min(49, all_vecs.shape[1], all_vecs.shape[0]-1)
    pca      = PCA(n_components=n_comp, random_state=42)
    pca.fit(all_vecs)
    ev = pca.explained_variance_ratio_

    proj = {
        'A': pca.transform(a_contrast)[:, :3],
        'C': pca.transform(c_contrast)[:, :3],
        'B': pca.transform(b_contrast)[:, :3],
    }

    # Project oracle vecs into same space
    # oracle_vecs shape: (n, 616) — same space as tribe vectors
    oracle_proj = pca.transform(oracle_vecs)[:, :3] if hasattr(oracle_vecs, 'shape') else None

    all_pts = np.vstack(list(proj.values()))
    pad = 0.15
    def lim(arr):
        mn, mx = arr.min(), arr.max()
        r = (mx - mn) * pad
        return mn - r, mx + r
    xlim = lim(all_pts[:,0])
    ylim = lim(all_pts[:,1])
    zlim = lim(all_pts[:,2])

    # Figure
    fig = plt.figure(figsize=(10, 8.5), facecolor=BG)
    ax  = fig.add_subplot(111, projection='3d')
    fig.subplots_adjust(left=0.02, right=0.76, bottom=0.06, top=0.91)

    fig.text(0.42, 0.96, 'BTR_DMN \u2014 Conditions A, B, C',
             color=TEXT_MAIN, fontsize=12, fontweight='bold', ha='center', va='top')
    fig.text(0.42, 0.925,
             'TRIBE v2 predicted activations \u00b7 B-contrasted \u00b7 '
             f'PC1={100*ev[0]:.0f}%  PC2={100*ev[1]:.0f}%  PC3={100*ev[2]:.0f}%',
             color=TEXT_MUTED, fontsize=8.5, ha='center', va='top')

    # Legend
    lax = fig.add_axes([0.77, 0.30, 0.21, 0.45])
    lax.axis('off')
    y = 0.95
    for key in ['A', 'C', 'B']:
        lax.scatter([0.05], [y], c=COLORS[key], s=60,
                    transform=lax.transAxes, clip_on=False)
        lax.text(0.18, y, LABELS[key], transform=lax.transAxes,
                 color=TEXT_MAIN, fontsize=9, va='center')
        y -= 0.20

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
        draw_cloud(ax, proj['B'], COLORS['B'], pt_size=12)
        draw_cloud(ax, proj['A'], COLORS['A'])
        draw_cloud(ax, proj['C'], COLORS['C'])
        return ax,

    print(f"Rendering {TOTAL_FRAMES} frames ({DURATION_SEC}s)...")
    ani = animation.FuncAnimation(fig, update, frames=TOTAL_FRAMES,
                                  interval=1000/FPS, blit=False)
    out = "results/figures/vid_abc_btrdmn.mp4"
    ani.save(out, writer='ffmpeg', fps=FPS, dpi=120,
             savefig_kwargs={'facecolor': BG},
             extra_args=['-vcodec','libx264','-pix_fmt','yuv420p','-crf','18'])
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == '__main__':
    main()