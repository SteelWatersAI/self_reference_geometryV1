#!/usr/bin/env python3
"""
figures/vid_acd_morph.py

Video: A (human self-ref), C (model self-ref), D (AI deletion)
morphing through all 126 layers of LLaMA 3 405B.
1 layer/sec, 0.25 rot/sec (1 full rotation every 4 seconds).
Shows D-A overlap emerging at L60, C staying separate throughout.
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
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
import psycopg2, psycopg2.extras
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tda.pipeline import get_connection

os.makedirs("results/figures", exist_ok=True)

BG        = "#FFFFFF"
BG_PANEL  = "#F8F9FA"
TEXT_MAIN = "#212529"
TEXT_MUTED= "#6C757D"

COLORS = {'A': '#56B4E9', 'C': '#009E73', 'D': '#D55E00'}
LABELS = {'A': 'A \u2014 Human self-ref', 'C': 'C \u2014 Model self-ref', 'D': 'D \u2014 AI deletion'}
DRAW_ORDER = ['C', 'A', 'D']  # D on top

FPS              = 30
FRAMES_PER_LAYER = FPS
DEG_PER_FRAME    = 90.0 / FPS


def parse_vec(s):
    return np.array([float(x) for x in s.strip('[]').split(',')], dtype=np.float32)

def hull_faces(pts):
    if len(pts) < 4:
        return []
    try:
        return [pts[s] for s in ConvexHull(pts).simplices]
    except Exception:
        return []

def draw_cloud(ax, pts, color, alpha_surf=0.18, alpha_pts=0.75, pt_size=20):
    faces = hull_faces(pts)
    if faces:
        ax.add_collection3d(Poly3DCollection(
            faces, alpha=alpha_surf, facecolor=color, edgecolor=color, linewidth=0.2))
    ax.scatter(pts[:,0], pts[:,1], pts[:,2],
               c=color, alpha=alpha_pts, s=pt_size,
               edgecolors='none', depthshade=True, zorder=3)
    c = pts.mean(axis=0)
    ax.scatter([c[0]], [c[1]], [c[2]], c=color, s=150, marker='*',
               edgecolors='black', linewidths=0.7, depthshade=False, zorder=5)

def match_clouds(src, dst):
    _, col_ind = linear_sum_assignment(cdist(src, dst))
    return dst[col_ind]

def main():
    conn = get_connection()
    cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    cur.execute("SELECT model_id FROM model_registry WHERE model_name='llama-3-405b'")
    model_id = cur.fetchone()['model_id']

    print("Loading data...")
    cur.execute("""SELECT la.layer_index, ts.condition, la.pca_vector::text
        FROM llama_activations la
        JOIN tribe_stimuli ts ON la.stimulus_id=ts.stimulus_id
        WHERE la.model_id=%s AND ts.condition IN ('A','B','C','D')
        ORDER BY la.layer_index, ts.condition, ts.stimulus_id""", (model_id,))

    data = defaultdict(lambda: defaultdict(list))
    for r in cur.fetchall():
        data[r['layer_index']][r['condition']].append(parse_vec(r['pca_vector']))
    cur.close(); conn.close()

    raw_by_layer = {}
    for layer, by_c in data.items():
        if not all(len(by_c[c]) >= 50 for c in 'ABCD'): continue
        b_mean = np.stack(by_c['B']).mean(0)
        b_norm = np.linalg.norm(b_mean)
        if b_norm == 0: continue
        raw_by_layer[layer] = {c: (np.stack(by_c[c]) - b_mean) / b_norm for c in DRAW_ORDER}

    print("Fitting global PCA...")
    all_vecs = np.vstack([raw_by_layer[l][c] for l in sorted(raw_by_layer) for c in DRAW_ORDER])
    pca = PCA(n_components=min(49, all_vecs.shape[1], all_vecs.shape[0]-1), random_state=42).fit(all_vecs)
    ev = pca.explained_variance_ratio_

    layer_list = sorted(raw_by_layer.keys())
    proj = {l: {c: pca.transform(raw_by_layer[l][c])[:,:3] for c in DRAW_ORDER} for l in layer_list}

    total_frames = len(layer_list) * FRAMES_PER_LAYER
    print(f"Frames: {total_frames} | Duration: {total_frames/FPS:.0f}s")

    print("Pre-computing morphs...")
    frame_map = []; azim = 0.0
    for i, layer in enumerate(layer_list):
        src = {c: proj[layer][c] for c in DRAW_ORDER}
        dst = {c: match_clouds(src[c], proj[layer_list[i+1]][c]) for c in DRAW_ORDER} if i < len(layer_list)-1 else src
        for f in range(FRAMES_PER_LAYER):
            t = f / FRAMES_PER_LAYER
            frame_map.append(({c: src[c]*(1-t)+dst[c]*t for c in DRAW_ORDER}, azim%360, layer))
            azim += DEG_PER_FRAME

    all_proj = np.vstack([proj[l][c] for l in layer_list for c in DRAW_ORDER])
    def lim(arr, pad=0.15):
        mn,mx=arr.min(),arr.max(); r=(mx-mn)*pad; return mn-r,mx+r
    xlim=lim(all_proj[:,0]); ylim=lim(all_proj[:,1]); zlim=lim(all_proj[:,2])

    fig = plt.figure(figsize=(10, 8.5), facecolor=BG)
    ax  = fig.add_subplot(111, projection='3d')
    fig.subplots_adjust(left=0.02, right=0.76, bottom=0.08, top=0.91)
    fig.text(0.42, 0.96, 'LLaMA 3 405B \u2014 Conditions A, C, D',
             color=TEXT_MAIN, fontsize=12, fontweight='bold', ha='center', va='top')
    fig.text(0.42, 0.925, f'B-normalized \u00b7 Shared global PCA \u00b7 PC1={100*ev[0]:.0f}%  PC2={100*ev[1]:.0f}%  PC3={100*ev[2]:.0f}%',
             color=TEXT_MUTED, fontsize=8.5, ha='center', va='top')

    lax = fig.add_axes([0.77, 0.35, 0.21, 0.40]); lax.axis('off')
    y = 0.95
    for c in ['D','A','C']:
        lax.scatter([0.05],[y], c=COLORS[c], s=60, transform=lax.transAxes, clip_on=False)
        lax.text(0.18, y, LABELS[c], transform=lax.transAxes, color=TEXT_MAIN, fontsize=9, va='center')
        y -= 0.25

    prog_ax = fig.add_axes([0.08, 0.04, 0.64, 0.025])
    prog_ax.set_facecolor('#E9ECEF'); prog_ax.set_xlim(0,len(layer_list)); prog_ax.set_ylim(0,1)
    prog_ax.set_xticks([]); prog_ax.set_yticks([])
    for spine in prog_ax.spines.values(): spine.set_color('#DEE2E6')
    prog_bar   = prog_ax.barh(0.5, 0, height=1.0, color='#495057', alpha=0.7)[0]
    prog_label = prog_ax.text(0.5, 0.5, '', transform=prog_ax.transAxes,
                              color=TEXT_MAIN, fontsize=8, ha='center', va='center', fontweight='bold')
    layer_text = fig.text(0.08, 0.88, '', color=TEXT_MAIN, fontsize=16, fontweight='bold', va='top', ha='left')

    def update(fi):
        pts, azim, layer = frame_map[fi]
        ax.cla(); ax.set_facecolor(BG_PANEL)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.xaxis.pane.fill=False; ax.yaxis.pane.fill=False; ax.zaxis.pane.fill=False
        ax.xaxis.pane.set_edgecolor('#E8E8E8'); ax.yaxis.pane.set_edgecolor('#E8E8E8'); ax.zaxis.pane.set_edgecolor('#E8E8E8')
        ax.grid(False); ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_zlim(zlim)
        ax.view_init(elev=20, azim=azim)
        for c in DRAW_ORDER: draw_cloud(ax, pts[c], COLORS[c])
        layer_text.set_text(f'L{layer}')
        prog_bar.set_width(layer_list.index(layer)+1)
        prog_label.set_text(f'Layer {layer} / {layer_list[-1]}')
        return ax,

    print("Rendering...")
    ani = animation.FuncAnimation(fig, update, frames=total_frames, interval=1000/FPS, blit=False)
    out = "results/figures/vid_acd_morph.mp4"
    ani.save(out, writer='ffmpeg', fps=FPS, dpi=120, savefig_kwargs={'facecolor': BG},
             extra_args=['-vcodec','libx264','-pix_fmt','yuv420p','-crf','18'])
    plt.close(fig)
    print(f"Saved: {out}")

if __name__ == '__main__':
    main()
