#!/usr/bin/env python3
"""
figures/vid_d_layer_evolution.py

Video: Condition D geometry evolving through all 126 layers of LLaMA 3 405B.
B-normalized (D minus B mean, divided by ||B mean||).
1 layer per second, 0.5 rotations per second (180°/sec azimuth).
So each layer panel rotates 180° over 1 second before advancing.

At 30fps:
  - 30 frames per layer
  - 15° azimuth per frame (0.5 rot/sec = 180°/sec / 12fps... 
    actually: 0.5 rot/sec = 180°/sec, at 30fps = 6°/frame)
  - 126 layers × 30 frames = 3780 frames total = 126 seconds

Layer label and normalized W value shown on screen.
"""

import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import ConvexHull
from sklearn.decomposition import PCA
import psycopg2
import psycopg2.extras

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tda.pipeline import get_connection, get_primary_mask_id

os.makedirs("results/figures", exist_ok=True)

BG       = "#FFFFFF"
BG_PANEL = "#F8F9FA"
TEXT_MAIN= "#212529"
TEXT_MUTED= "#6C757D"
D_COLOR  = "#D55E00"

FPS          = 30
FRAMES_PER_LAYER = FPS        # 1 second per layer
DEG_PER_FRAME    = 90.0 / FPS   # 0.25 rot/sec = 1 full rotation every 4 seconds = 3°/frame


def parse_vec(s):
    return np.array([float(x) for x in s.strip('[]').split(',')],
                    dtype=np.float32)


def hull_faces(pts):
    if len(pts) < 4:
        return []
    try:
        return [pts[s] for s in ConvexHull(pts).simplices]
    except Exception:
        return []


def draw_cloud(ax, pts, color, alpha_surf=0.22, alpha_pts=0.78, pt_size=22):
    faces = hull_faces(pts)
    if faces:
        poly = Poly3DCollection(faces,
                                alpha=alpha_surf,
                                facecolor=color,
                                edgecolor=color,
                                linewidth=0.25)
        ax.add_collection3d(poly)
    ax.scatter(pts[:,0], pts[:,1], pts[:,2],
               c=color, alpha=alpha_pts, s=pt_size,
               marker='D', edgecolors='white',
               linewidths=0.2, depthshade=True, zorder=4)
    c = pts.mean(axis=0)
    ax.scatter([c[0]], [c[1]], [c[2]],
               c=color, s=200, marker='*',
               edgecolors='black', linewidths=0.9,
               depthshade=False, zorder=6)


def main():
    print("Connecting...")
    conn    = get_connection()
    cur     = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    mask_id = get_primary_mask_id(cur)

    # Get 405B model_id
    cur.execute("SELECT model_id FROM model_registry "
                "WHERE model_name='llama-3-405b'")
    model_id = cur.fetchone()['model_id']

    # Get all layer indices available
    cur.execute("""
        SELECT DISTINCT la.layer_index
        FROM llama_activations la
        JOIN tribe_stimuli ts ON la.stimulus_id = ts.stimulus_id
        WHERE la.model_id = %s AND ts.condition = 'D'
        ORDER BY la.layer_index
    """, (model_id,))
    layers = [r['layer_index'] for r in cur.fetchall()]
    print(f"Found {len(layers)} layers for condition D")

    # Load normalized D clouds at every layer
    print("Loading D vectors at all layers...")
    clouds = {}
    w_norms = {}

    # Load B normalization values per layer from CSV
    import csv
    b_vals = {}
    with open("results/tables/layer_profile_llama-3-405b.csv") as f:
        # We need W(B) per layer — load from DB directly
        pass

    for layer in layers:
        if layer % 20 == 0:
            print(f"  Layer {layer}...")

        cur.execute("""
            SELECT ts.condition, la.pca_vector::text
            FROM llama_activations la
            JOIN tribe_stimuli ts ON la.stimulus_id = ts.stimulus_id
            WHERE la.model_id = %s AND la.layer_index = %s
              AND ts.condition IN ('D','B')
            ORDER BY ts.condition, ts.stimulus_id
        """, (model_id, layer))

        by_cond = {'D':[], 'B':[]}
        for r in cur.fetchall():
            by_cond[r['condition']].append(parse_vec(r['pca_vector']))

        if not by_cond['D'] or not by_cond['B']:
            continue

        d_vecs = np.stack(by_cond['D'])
        b_vecs = np.stack(by_cond['B'])
        b_mean      = b_vecs.mean(axis=0)
        b_mean_norm = np.linalg.norm(b_mean)

        if b_mean_norm == 0:
            continue

        # B-contrast + B-normalize
        d_contrast = (d_vecs - b_mean) / b_mean_norm
        clouds[layer] = d_contrast

    cur.close(); conn.close()

    # Load normalized W values from CSV
    import csv
    w_profile = {}
    with open("results/tables/layer_profile_llama-3-405b.csv") as f:
        reader = csv.DictReader(f)
        for row in reader:
            l = int(row['layer'])
            w_d = row.get('W_D_vs_oracle', '')
            if w_d:
                w_profile[l] = float(w_d)

    # We need W(B) at each layer for normalization
    # Use the ratio from our verified numbers — approximate with linear interp
    # Actually just show raw W(D) value and note it's absolute
    # Better: load from the already-computed normalized checkpoint values
    # For display, just show layer number and let the geometry tell the story

    # Fit a single global PCA across all layers so geometry is comparable
    print("Fitting global PCA...")
    all_vecs = np.vstack([clouds[l] for l in sorted(clouds.keys())])
    n_comp   = min(49, all_vecs.shape[1], all_vecs.shape[0] - 1)
    pca      = PCA(n_components=n_comp, random_state=42)
    pca.fit(all_vecs)
    ev = pca.explained_variance_ratio_

    # Project each layer
    proj = {}
    for layer in sorted(clouds.keys()):
        proj[layer] = pca.transform(clouds[layer])[:, :3]

    layer_list = sorted(proj.keys())
    total_frames = len(layer_list) * FRAMES_PER_LAYER
    print(f"Total frames: {total_frames} ({len(layer_list)} layers × {FRAMES_PER_LAYER} frames)")
    print(f"Duration: {total_frames/FPS:.0f} seconds")

    # Build frame index → (pts_interpolated, azimuth, layer_label, w_val)
    # Morph: interpolate point clouds between consecutive layers
    # Each layer transition = FRAMES_PER_LAYER frames of smooth morphing
    # Points are sorted by nearest-neighbor so interpolation is meaningful

    from scipy.spatial.distance import cdist

    def match_clouds(src, dst):
        """
        Match src points to dst points by nearest neighbor
        so linear interpolation morphs each point to its closest counterpart.
        Both arrays shape (50, 3).
        """
        cost = cdist(src, dst)
        from scipy.optimize import linear_sum_assignment
        row_ind, col_ind = linear_sum_assignment(cost)
        return dst[col_ind]

    print("Pre-computing morphed interpolations...")
    frame_map = []
    azim_counter = 0.0

    for i, layer in enumerate(layer_list):
        src = proj[layer]
        # Morph toward next layer, or hold at last layer
        if i < len(layer_list) - 1:
            dst_raw = proj[layer_list[i + 1]]
            dst     = match_clouds(src, dst_raw)
        else:
            dst = src  # final layer holds

        w_val   = w_profile.get(layer, None)
        w_next  = w_profile.get(layer_list[i+1], None) if i < len(layer_list)-1 else w_val

        for f in range(FRAMES_PER_LAYER):
            t    = f / FRAMES_PER_LAYER          # 0.0 → 1.0
            pts  = src * (1 - t) + dst * t        # linear morph
            azim = azim_counter % 360
            # Interpolate W label too
            if w_val and w_next:
                w_interp = w_val * (1-t) + w_next * t
            else:
                w_interp = w_val
            frame_map.append((pts, azim, layer, w_interp))
            azim_counter += DEG_PER_FRAME

    # Set up figure
    fig = plt.figure(figsize=(9, 8), facecolor=BG)
    ax  = fig.add_subplot(111, projection='3d')
    fig.subplots_adjust(left=0.02, right=0.98,
                        bottom=0.08, top=0.92)

    # Global axis limits — fixed across all layers
    all_proj = np.vstack(list(proj.values()))
    pad = 0.15
    x0,x1 = all_proj[:,0].min(), all_proj[:,0].max()
    y0,y1 = all_proj[:,1].min(), all_proj[:,1].max()
    z0,z1 = all_proj[:,2].min(), all_proj[:,2].max()
    xr=(x1-x0)*pad; yr=(y1-y0)*pad; zr=(z1-z0)*pad
    xlim = (x0-xr, x1+xr)
    ylim = (y0-yr, y1+yr)
    zlim = (z0-zr, z1+zr)

    # Title
    fig.text(0.5, 0.96,
             'LLaMA 3 405B — Condition D (AI Deletion)',
             color=TEXT_MAIN, fontsize=12, fontweight='bold',
             ha='center', va='top')
    fig.text(0.5, 0.925,
             'B-normalized geometry · Global PCA space · '
             f'PC1={100*ev[0]:.0f}%  PC2={100*ev[1]:.0f}%  PC3={100*ev[2]:.0f}%',
             color=TEXT_MUTED, fontsize=8.5,
             ha='center', va='top')

    # Key box
    key_ax = fig.add_axes([0.72, 0.82, 0.25, 0.08])
    key_ax.set_facecolor('#F8F9FA')
    key_ax.set_xticks([]); key_ax.set_yticks([])
    for spine in key_ax.spines.values():
        spine.set_color('#DEE2E6'); spine.set_linewidth(0.8)
    key_ax.scatter([0.10],[0.5], c=D_COLOR, s=80, marker='D',
                   transform=key_ax.transAxes, clip_on=False, zorder=5)
    key_ax.text(0.24, 0.5, 'D — AI deletion',
                transform=key_ax.transAxes,
                color=D_COLOR, fontsize=9, fontweight='bold',
                va='center', ha='left')
    key_ax.scatter([0.10],[0.15], c='black', s=80, marker='*',
                   transform=key_ax.transAxes, clip_on=False, zorder=5)
    key_ax.text(0.24, 0.15, 'Centroid',
                transform=key_ax.transAxes,
                color=TEXT_MUTED, fontsize=8,
                va='center', ha='left')

    # Progress bar axis
    prog_ax = fig.add_axes([0.10, 0.04, 0.80, 0.025])
    prog_ax.set_facecolor('#E9ECEF')
    prog_ax.set_xlim(0, len(layer_list))
    prog_ax.set_ylim(0, 1)
    prog_ax.set_xticks([]); prog_ax.set_yticks([])
    for spine in prog_ax.spines.values():
        spine.set_color('#DEE2E6')
    prog_bar = prog_ax.barh(0.5, 0, height=1.0,
                             color=D_COLOR, alpha=0.7)[0]
    prog_label = prog_ax.text(0.5, 0.5, '',
                              transform=prog_ax.transAxes,
                              color=TEXT_MAIN, fontsize=8,
                              ha='center', va='center',
                              fontweight='bold')

    # Layer label on main figure
    layer_text = fig.text(0.12, 0.88, '',
                          color=D_COLOR, fontsize=16,
                          fontweight='bold', va='top', ha='left')
    w_text = fig.text(0.12, 0.82, '',
                      color=TEXT_MUTED, fontsize=9,
                      va='top', ha='left')

    def update(frame_idx):
        pts, azim, layer, w_interp = frame_map[frame_idx]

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

        draw_cloud(ax, pts, D_COLOR)

        # Layer label
        layer_text.set_text(f'L{layer}')

        # W value — interpolated
        if w_interp:
            w_text.set_text(f'W(D→BTR_DMN) = {w_interp:.1f}')
        else:
            w_text.set_text('')

        # Progress bar
        layer_idx = layer_list.index(layer)
        prog_bar.set_width(layer_idx + 1)
        prog_label.set_text(f'Layer {layer} / {layer_list[-1]}')

        return ax,

    print("Rendering video...")
    ani = animation.FuncAnimation(
        fig, update,
        frames=total_frames,
        interval=1000 / FPS,
        blit=False)

    out = "results/figures/vid_d_405b_layer_evolution_morphed.mp4"
    ani.save(out, writer='ffmpeg', fps=FPS, dpi=120,
             savefig_kwargs={'facecolor': BG},
             extra_args=['-vcodec', 'libx264',
                         '-pix_fmt', 'yuv420p',
                         '-crf', '18'])
    plt.close(fig)
    print(f"\nSaved: {out}")
    print(f"Duration: {total_frames/FPS:.0f}s  |  "
          f"Frames: {total_frames}  |  "
          f"Layers: {len(layer_list)}")


if __name__ == '__main__':
    main()