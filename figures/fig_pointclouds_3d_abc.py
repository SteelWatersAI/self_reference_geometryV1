#!/usr/bin/env python3
"""
figures/fig_pointclouds_3d_abc.py

3D rotation strip figures for ABC point clouds.
Two figures:
  1. Oracle DMN — ABC in biological space
  2. Model ABC at layer of greatest A-C separation:
       8B  → L27
       70B → L40
       405B → L60

Each figure: 2 rows × 9 columns
  Row 1: Azimuth rotation (vertical axis), elevation fixed at 25°
  Row 2: Elevation rotation (horizontal axis), azimuth fixed at -60°
  Steps of 40° across 9 panels = 360° full rotation

Semi-solid convex hull surfaces (Poly3DCollection, alpha=0.20)
with hull wireframe edges and scatter points.
Light theme, Okabe-Ito palette.

Static PNG/PDF for paper. Run with --video to also produce MP4.
"""

import os, sys, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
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
TEXT_MAIN = "#212529"
TEXT_MUTED= "#6C757D"

COLORS  = {'A':'#56B4E9', 'B':'#999999', 'C':'#009E73'}
MARKERS = {'A':'o',       'B':'s',       'C':'^'}
LABELS  = {
    'A': 'A — Human self-ref',
    'B': 'B — Objective baseline',
    'C': 'C — Model self-ref',
}

# ── Rotation parameters ───────────────────────────────────────────────────────
N_PANELS   = 9
STEP_DEG   = 40          # 9 × 40 = 360

# Both strips start at 0° — square to viewer, no tilt
START_ELEV = 0
START_AZIM = 0

# Azimuth strip: elevation fixed at 0, azimuth steps 0→320°
ELEV_FIXED = 0
AZIMUTHS   = [i * STEP_DEG for i in range(N_PANELS)]

# Elevation strip: azimuth fixed at 0, elevation steps 0→320°
# Panel 0 identical to azimuth panel 0
AZIM_FIXED = 0
ELEVATIONS = [i * STEP_DEG for i in range(N_PANELS)]

# ── Layer choices ─────────────────────────────────────────────────────────────
BEST_LAYERS = {
    "llama-3-8b":   27,
    "llama-3-70b":  40,
    "llama-3-405b": 60,
}
MLABEL = {
    "llama-3-8b":   "LLaMA 3  8B  ·  L27",
    "llama-3-70b":  "LLaMA 3  70B  ·  L40",
    "llama-3-405b": "LLaMA 3  405B  ·  L60",
}
MODELS = ["llama-3-8b", "llama-3-70b", "llama-3-405b"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def parse_vec(s):
    return np.array([float(x) for x in s.strip('[]').split(',')],
                    dtype=np.float32)


def pca_3d(arrays, n_pre=49):
    """Joint PCA → return 3D projections + explained variance."""
    stacked = np.vstack(arrays)
    n_comp  = min(n_pre, stacked.shape[1], stacked.shape[0] - 1)
    pca     = PCA(n_components=n_comp, random_state=42)
    pca.fit(stacked)
    ev   = pca.explained_variance_ratio_
    proj = [pca.transform(a)[:, :3] for a in arrays]
    return proj, ev


def b_normalize(by_cond, conds):
    b_norm = np.linalg.norm(by_cond['B'].mean(axis=0))
    if b_norm == 0:
        return by_cond
    return {c: by_cond[c] / b_norm for c in conds}


def hull_faces(pts3d):
    """Return list of triangular faces for Poly3DCollection."""
    if len(pts3d) < 4:
        return []
    try:
        hull = ConvexHull(pts3d)
        return [pts3d[simplex] for simplex in hull.simplices]
    except Exception:
        return []


def draw_cloud_3d(ax, pts, cond, alpha_surf=0.18, alpha_pts=0.70,
                  pt_size=20, is_anchor=False):
    color = COLORS[cond]

    # Semi-solid hull surface
    faces = hull_faces(pts)
    if faces:
        poly = Poly3DCollection(faces,
                                alpha=alpha_surf,
                                facecolor=color,
                                edgecolor=color,
                                linewidth=0.3)
        ax.add_collection3d(poly)

    # Scatter points
    ax.scatter(pts[:,0], pts[:,1], pts[:,2],
               c=color, alpha=alpha_pts,
               s=pt_size, marker=MARKERS[cond],
               edgecolors='white', linewidths=0.2,
               depthshade=True, zorder=4)

    # Centroid
    c = pts.mean(axis=0)
    edge = 'black' if is_anchor else color
    ax.scatter([c[0]], [c[1]], [c[2]],
               c=color, s=180, marker='*',
               edgecolors=edge, linewidths=1.0,
               depthshade=False, zorder=6)


def style_ax3d(ax, elev, azim, title='', ev=None):
    ax.set_facecolor(BG_PANEL)
    ax.view_init(elev=elev, azim=azim)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('#DDDDDD')
    ax.yaxis.pane.set_edgecolor('#DDDDDD')
    ax.zaxis.pane.set_edgecolor('#DDDDDD')
    ax.grid(False)
    if title:
        ax.set_title(title, color=TEXT_MUTED, fontsize=6.5,
                     pad=2, fontweight='normal')
    if ev is not None:
        ax.text2D(0.5, -0.04,
                  f'PC1={100*ev[0]:.0f}% PC2={100*ev[1]:.0f}% PC3={100*ev[2]:.0f}%',
                  transform=ax.transAxes, color=TEXT_MUTED,
                  fontsize=5.5, ha='center', va='top')


# ── Data loaders ──────────────────────────────────────────────────────────────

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
    return {c: np.stack(v) for c,v in by_cond.items() if v}


def load_model_layer(cur, model_id, layer):
    cur.execute("""
        SELECT ts.condition, la.pca_vector::text
        FROM llama_activations la
        JOIN tribe_stimuli ts ON la.stimulus_id = ts.stimulus_id
        WHERE la.model_id = %s AND la.layer_index = %s
          AND ts.condition IN ('A','B','C')
        ORDER BY ts.condition, ts.stimulus_id
    """, (model_id, layer))
    by_cond = {'A':[], 'B':[], 'C':[]}
    for r in cur.fetchall():
        by_cond[r['condition']].append(parse_vec(r['pca_vector']))
    return {c: np.stack(v) for c,v in by_cond.items() if v}


# ── Figure builder ────────────────────────────────────────────────────────────

def make_rotation_strip(clouds_3d, ev, fig, gs_row_top, gs_row_bot,
                        col_offset=0, n_cols=9, row_label=''):
    """
    Draw 2 strips of 9 panels into existing GridSpec rows.
    clouds_3d: dict {cond: (n,3) array}
    gs_row_top: top row index in gs
    gs_row_bot: bottom row index in gs
    """
    conds      = [c for c in ['B','A','C'] if c in clouds_3d]
    draw_order = [c for c in conds if c != 'A'] + ['A']

    for col_i in range(n_cols):
        # ── Azimuth strip (top row) ───────────────────────────────────────
        ax_az = fig.add_subplot(
            gs_row_top[col_offset + col_i], projection='3d')
        for cond in draw_order:
            draw_cloud_3d(ax_az, clouds_3d[cond], cond,
                          is_anchor=(cond=='A'))
        style_ax3d(ax_az,
                   elev=ELEV_FIXED,
                   azim=AZIMUTHS[col_i],
                   title=f'az={AZIMUTHS[col_i]}°',
                   ev=ev if col_i == 4 else None)

        # ── Elevation strip (bottom row) ──────────────────────────────────
        ax_el = fig.add_subplot(
            gs_row_bot[col_offset + col_i], projection='3d')
        for cond in draw_order:
            draw_cloud_3d(ax_el, clouds_3d[cond], cond,
                          is_anchor=(cond=='A'))
        style_ax3d(ax_el,
                   elev=ELEVATIONS[col_i],
                   azim=AZIM_FIXED,
                   title=f'el={ELEVATIONS[col_i]}°')

    # Row label
    if row_label:
        fig.text(0.005,
                 (gs_row_top[col_offset].get_position(fig).y0 +
                  gs_row_bot[col_offset].get_position(fig).y1) / 2,
                 row_label,
                 color=TEXT_MAIN, fontsize=8, fontweight='bold',
                 ha='left', va='center', rotation=90)


def prepare_clouds(raw_by_cond):
    """B-normalize, mean-center, PCA to 3D."""
    conds   = ['A','B','C']
    normed  = b_normalize(raw_by_cond, conds)
    stacked = np.vstack([normed[c] for c in conds])
    mean    = stacked.mean(axis=0)
    centered= {c: normed[c] - mean for c in conds}
    arrays  = [centered[c] for c in conds]
    proj, ev = pca_3d(arrays)
    clouds   = {c: proj[i] for i,c in enumerate(conds)}
    return clouds, ev


# ── Figure 1: Oracle ─────────────────────────────────────────────────────────

def fig_oracle_rotation(oracle_raw):
    print("  Building oracle rotation figure...")
    clouds, ev = prepare_clouds(oracle_raw)

    # 2 rows × 9 cols
    fig = plt.figure(figsize=(22, 5), facecolor=BG)
    fig.suptitle(
        'TRIBE v2 Oracle — DMN Activation Geometry (ABC)\n'
        'Andrews-Hanna Core · 616 vertices · B-normalized · '
        'Row 1: azimuth rotation (el=25°) · Row 2: elevation rotation (az=−60°)',
        color=TEXT_MAIN, fontsize=10, fontweight='bold', y=1.02)

    gs = GridSpec(2, 9, figure=fig,
                  left=0.03, right=0.97,
                  top=0.90, bottom=0.08,
                  wspace=0.05, hspace=0.15)

    for col_i in range(9):
        ax_az = fig.add_subplot(gs[0, col_i], projection='3d')
        ax_el = fig.add_subplot(gs[1, col_i], projection='3d')

        for cond in ['B','C','A']:
            draw_cloud_3d(ax_az, clouds[cond], cond,
                          is_anchor=(cond=='A'))
            draw_cloud_3d(ax_el, clouds[cond], cond,
                          is_anchor=(cond=='A'))

        style_ax3d(ax_az, ELEV_FIXED, AZIMUTHS[col_i],
                   title=f'az={AZIMUTHS[col_i]}°',
                   ev=ev if col_i == 4 else None)
        style_ax3d(ax_el, ELEVATIONS[col_i], AZIM_FIXED,
                   title=f'el={ELEVATIONS[col_i]}°')

    # Row labels
    fig.text(0.005, 0.73, 'Azimuth',
             color=TEXT_MUTED, fontsize=8, va='center', rotation=90)
    fig.text(0.005, 0.27, 'Elevation',
             color=TEXT_MUTED, fontsize=8, va='center', rotation=90)

    # Legend
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0],[0], marker=MARKERS[c], color='w',
               markerfacecolor=COLORS[c], markersize=9,
               label=LABELS[c]) for c in ['A','B','C']
    ]
    handles.append(Line2D([0],[0], marker='*', color='w',
                           markerfacecolor='gray', markersize=10,
                           label='Centroid'))
    fig.legend(handles=handles, loc='lower center', ncol=4,
               fontsize=8, bbox_to_anchor=(0.5, -0.06),
               frameon=True, edgecolor='#DEE2E6')

    _save(fig, 'fig_pc3d_oracle_abc')


# ── Figure 2: Models ─────────────────────────────────────────────────────────

def fig_models_rotation(model_clouds):
    """
    3 scales × 2 strips (az + el) = 6 rows × 9 cols.
    Each scale at its layer of greatest A-C separation.
    """
    print("  Building model rotation figure...")

    fig = plt.figure(figsize=(22, 15), facecolor=BG)
    fig.suptitle(
        'Model ABC — Layer of Greatest A-C Separation · B-normalized\n'
        '8B L27  ·  70B L40  ·  405B L60  ·  '
        'Row pairs: azimuth (top) + elevation (bottom)',
        color=TEXT_MAIN, fontsize=10, fontweight='bold', y=1.01)

    # 6 rows (2 per scale) × 9 cols
    gs = GridSpec(6, 9, figure=fig,
                  left=0.04, right=0.97,
                  top=0.95, bottom=0.05,
                  wspace=0.05, hspace=0.10)

    row_labels = {
        0: 'LLaMA 3  8B\nL27',
        2: 'LLaMA 3  70B\nL40',
        4: 'LLaMA 3  405B\nL60',
    }

    for scale_idx, model_name in enumerate(MODELS):
        clouds, ev = model_clouds[model_name]
        row_az = scale_idx * 2
        row_el = scale_idx * 2 + 1

        for col_i in range(9):
            ax_az = fig.add_subplot(gs[row_az, col_i], projection='3d')
            ax_el = fig.add_subplot(gs[row_el, col_i], projection='3d')

            for cond in ['B','C','A']:
                draw_cloud_3d(ax_az, clouds[cond], cond,
                              is_anchor=(cond=='A'))
                draw_cloud_3d(ax_el, clouds[cond], cond,
                              is_anchor=(cond=='A'))

            style_ax3d(ax_az, ELEV_FIXED, AZIMUTHS[col_i],
                       title=f'az={AZIMUTHS[col_i]}°' if scale_idx == 0 else '',
                       ev=ev if col_i == 4 and scale_idx == 0 else None)
            style_ax3d(ax_el, ELEVATIONS[col_i], AZIM_FIXED,
                       title=f'el={ELEVATIONS[col_i]}°' if scale_idx == 0 else '')

        # Row pair label
        label = MLABEL[model_name]
        y_mid = (gs[row_az, 0].get_position(fig).y0 +
                 gs[row_el, 0].get_position(fig).y1) / 2
        fig.text(0.005, y_mid, label,
                 color=TEXT_MAIN, fontsize=7.5, fontweight='bold',
                 ha='left', va='center', rotation=90)

    from matplotlib.lines import Line2D
    handles = [
        Line2D([0],[0], marker=MARKERS[c], color='w',
               markerfacecolor=COLORS[c], markersize=9,
               label=LABELS[c]) for c in ['A','B','C']
    ]
    handles.append(Line2D([0],[0], marker='*', color='w',
                           markerfacecolor='gray', markersize=10,
                           label='Centroid'))
    fig.legend(handles=handles, loc='lower center', ncol=4,
               fontsize=8, bbox_to_anchor=(0.5, -0.03),
               frameon=True, edgecolor='#DEE2E6')

    _save(fig, 'fig_pc3d_models_abc')


# ── Video ─────────────────────────────────────────────────────────────────────

def make_video(clouds, ev, name, fps=12):
    """Smooth azimuth rotation video, 360° in 3s."""
    print(f"  Building video: {name}...")
    import matplotlib.animation as animation

    fig = plt.figure(figsize=(8, 6), facecolor=BG)
    ax  = fig.add_subplot(111, projection='3d')
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    def update(frame):
        ax.cla()
        for cond in ['B','C','A']:
            draw_cloud_3d(ax, clouds[cond], cond,
                          is_anchor=(cond=='A'),
                          alpha_surf=0.22, alpha_pts=0.75)
        style_ax3d(ax, elev=25, azim=frame)
        ax.set_facecolor(BG_PANEL)

    frames = list(range(0, 360, 3))  # 120 frames @ 3°/frame
    ani = animation.FuncAnimation(fig, update, frames=frames,
                                  interval=1000/fps)
    out = f"results/figures/{name}.mp4"
    ani.save(out, writer='ffmpeg', fps=fps, dpi=120,
             savefig_kwargs={'facecolor': BG})
    plt.close(fig)
    print(f"  Saved: {out}")


# ── Save ─────────────────────────────────────────────────────────────────────

def _save(fig, name):
    png = f"results/figures/{name}.png"
    pdf = f"results/figures/{name}.pdf"
    fig.savefig(png, dpi=200, bbox_inches='tight', facecolor=BG)
    fig.savefig(pdf, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"  Saved: {png} + .pdf")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', action='store_true',
                        help='Also generate MP4 rotation videos')
    args = parser.parse_args()

    print("Connecting to DB...")
    conn    = get_connection()
    cur     = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    mask_id = get_primary_mask_id(cur)

    print("Loading oracle...")
    oracle_raw = load_oracle(cur, mask_id)
    oracle_clouds, oracle_ev = prepare_clouds(oracle_raw)

    print("Loading model layers...")
    model_clouds = {}
    for model_name in MODELS:
        cur.execute("SELECT model_id FROM model_registry WHERE model_name=%s",
                    (model_name,))
        model_id = cur.fetchone()['model_id']
        layer    = BEST_LAYERS[model_name]
        print(f"  {model_name} L{layer}...")
        raw = load_model_layer(cur, model_id, layer)
        model_clouds[model_name] = prepare_clouds(raw)

    cur.close(); conn.close()

    print("Generating figures...")
    fig_oracle_rotation(oracle_raw)
    fig_models_rotation(model_clouds)

    if args.video:
        print("Generating videos...")
        make_video(oracle_clouds, oracle_ev, 'vid_oracle_abc')
        for model_name in MODELS:
            clouds, ev = model_clouds[model_name]
            tag = model_name.split('-')[2]
            layer = BEST_LAYERS[model_name]
            make_video(clouds, ev, f'vid_model_{tag}_L{layer}')

    print("\nAll done.")
    print("Run with --video flag to also produce MP4 files.")


if __name__ == '__main__':
    main()