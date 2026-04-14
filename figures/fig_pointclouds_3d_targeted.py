#!/usr/bin/env python3
"""
figures/fig_pointclouds_3d_targeted.py

Static figures and videos for targeted 3D point cloud comparison.

STATIC OUTPUTS (6 figures):
  fig_pc3d_oracle_vs_d_azimuth.png/pdf
    Row 1: Oracle A_vs_B contrast rotating azimuth 0→320°
    Row 2: 405B D_vs_B contrast at L60 rotating azimuth 0→320°

  fig_pc3d_oracle_vs_d_elevation.png/pdf
    Row 1: Oracle A_vs_B contrast rotating elevation 0→320°
    Row 2: 405B D_vs_B contrast at L60 rotating elevation 0→320°

  fig_pc3d_adg_405b_L125_azimuth.png/pdf
  fig_pc3d_adg_405b_L125_elevation.png/pdf
    Conditions A, D, G only — no oracle

  fig_pc3d_acd_405b_L60_azimuth.png/pdf
  fig_pc3d_acd_405b_L60_elevation.png/pdf
    Conditions A, C, D only — no oracle

VIDEO OUTPUTS (4 files):
  vid_oracle.mp4            — oracle A_vs_B smooth rotation
  vid_d_405b_L60.mp4        — condition D smooth rotation
  vid_adg_405b_L125.mp4     — ADG smooth rotation
  vid_acd_405b_L60.mp4      — ACD smooth rotation

Methodology:
  All clouds are B-contrast (X minus B mean) then B-normalized.
  Condition B is never shown as a visible cloud.
  Layers chosen at greatest normalized oracle proximity per condition.
"""

import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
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

COLORS = {
    'oracle': '#FFD700',   # gold  — A_vs_B contrast shape
    'A':      '#56B4E9',   # blue
    'C':      '#009E73',   # green
    'D':      '#D55E00',   # orange-red
    'G':      '#CC79A7',   # pink-purple
}
MARKERS = {
    'oracle': '*',
    'A': 'o', 'C': '^', 'D': 'D', 'G': 'P',
}
LABELS = {
    'oracle': 'Oracle  (A \u2212 \u03bcB)',
    'A':      'A \u2014 Human self-ref',
    'C':      'C \u2014 Model self-ref',
    'D':      'D \u2014 AI deletion',
    'G':      'G \u2014 Continuity',
}

N_PANELS = 9
STEP     = 40          # 9 \xd7 40\xb0 = 360\xb0
AZIMUTHS   = [i * STEP for i in range(N_PANELS)]
ELEVATIONS = [i * STEP for i in range(N_PANELS)]


# ── Geometry helpers ──────────────────────────────────────────────────────────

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


def draw_cloud(ax, pts, color, marker='o', alpha_surf=0.20,
               alpha_pts=0.75, pt_size=20, is_anchor=False):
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
               marker=marker, edgecolors='white',
               linewidths=0.2, depthshade=True, zorder=4)
    c = pts.mean(axis=0)
    ax.scatter([c[0]], [c[1]], [c[2]],
               c=color, s=180, marker='*',
               edgecolors='black' if is_anchor else color,
               linewidths=0.9, depthshade=False, zorder=6)


def style_ax(ax, elev, azim, title=''):
    ax.view_init(elev=elev, azim=azim)
    ax.set_facecolor(BG_PANEL)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('#E0E0E0')
    ax.yaxis.pane.set_edgecolor('#E0E0E0')
    ax.zaxis.pane.set_edgecolor('#E0E0E0')
    ax.grid(False)
    if title:
        ax.set_title(title, color=TEXT_MUTED, fontsize=6,
                     pad=1, fontweight='normal')


def pca_3d_single(pts, n_pre=49):
    """PCA for a single cloud — fit on that cloud alone."""
    n_comp = min(n_pre, pts.shape[1], pts.shape[0] - 1)
    pca    = PCA(n_components=n_comp, random_state=42)
    pca.fit(pts)
    return pca.transform(pts)[:, :3], pca.explained_variance_ratio_


def pca_3d_joint(arrays, n_pre=49):
    """Joint PCA across all conditions."""
    stacked = np.vstack(arrays)
    n_comp  = min(n_pre, stacked.shape[1], stacked.shape[0] - 1)
    pca     = PCA(n_components=n_comp, random_state=42)
    pca.fit(stacked)
    ev   = pca.explained_variance_ratio_
    proj = [pca.transform(a)[:, :3] for a in arrays]
    return proj, ev


def b_contrast(raw_vecs, b_mean):
    """Subtract B mean — isolate condition-specific signal."""
    return raw_vecs - b_mean


def b_normalize_scalar(vecs, b_mean_norm):
    """Divide by L2 norm of B mean — remove magnitude scaling."""
    if b_mean_norm == 0:
        return vecs
    return vecs / b_mean_norm


def make_legend(cond_list):
    h = [Line2D([0],[0], marker=MARKERS.get(c,'o'), color='w',
                markerfacecolor=COLORS[c], markersize=10,
                label=LABELS.get(c, c)) for c in cond_list]
    h.append(Line2D([0],[0], marker='*', color='w',
                    markerfacecolor='gray', markersize=10,
                    label='Centroid'))
    return h


def _save(fig, name):
    png = f"results/figures/{name}.png"
    pdf = f"results/figures/{name}.pdf"
    fig.savefig(png, dpi=200, bbox_inches='tight', facecolor=BG)
    fig.savefig(pdf, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"  Saved: {png}")



def draw_key_on_figure(fig, cond_list, x=0.98, y=0.98):
    """
    Draw a floating key box on the figure using fig.text + colored patches.
    Works for both static figures and per-frame video calls.
    """
    from matplotlib.patches import FancyBboxPatch
    ax_leg = fig.add_axes([x - 0.18, y - 0.06 * len(cond_list) - 0.02,
                           0.18, 0.06 * len(cond_list) + 0.04])
    ax_leg.set_facecolor('#F8F9FA')
    ax_leg.set_xticks([]); ax_leg.set_yticks([])
    for spine in ax_leg.spines.values():
        spine.set_color('#DEE2E6'); spine.set_linewidth(0.8)

    for i, cond in enumerate(cond_list):
        row_y = 1.0 - (i + 0.5) / len(cond_list)
        ax_leg.scatter([0.08], [row_y],
                       c=COLORS[cond], s=80,
                       marker=MARKERS.get(cond, 'o'),
                       transform=ax_leg.transAxes,
                       clip_on=False, zorder=5)
        ax_leg.text(0.20, row_y, LABELS.get(cond, cond),
                    transform=ax_leg.transAxes,
                    color=COLORS[cond], fontsize=8,
                    fontweight='bold', va='center', ha='left')
    return ax_leg

# ── 2-row strip figure ────────────────────────────────────────────────────────

def make_strip_figure(row1_cloud, row1_cond, row1_label,
                      row2_cloud, row2_cond, row2_label,
                      rotation,   # 'azimuth' or 'elevation'
                      title, subtitle, legend_conds, outname):
    """
    2 rows × 9 columns.
    rotation='azimuth'  → top strip rotates azimuth, elev=0
    rotation='elevation'→ top strip rotates elevation, azim=0
    Both rows use the same rotation sequence so shapes are
    directly comparable panel by panel.
    """
    fig = plt.figure(figsize=(22, 5.5), facecolor=BG)
    fig.suptitle(title, color=TEXT_MAIN, fontsize=11,
                 fontweight='bold', y=1.02)
    if subtitle:
        fig.text(0.5, 0.995, subtitle, color=TEXT_MUTED,
                 fontsize=8, ha='center', va='top')

    gs = GridSpec(2, 9, figure=fig,
                  left=0.05, right=0.97,
                  top=0.91, bottom=0.09,
                  wspace=0.04, hspace=0.06)

    angles = AZIMUTHS if rotation == 'azimuth' else ELEVATIONS

    for col_i in range(N_PANELS):
        angle = angles[col_i]

        for row_i, (cloud, cond) in enumerate([
            (row1_cloud, row1_cond),
            (row2_cloud, row2_cond),
        ]):
            ax = fig.add_subplot(gs[row_i, col_i], projection='3d')

            if rotation == 'azimuth':
                style_ax(ax, elev=0, azim=angle,
                         title=f'{angle}°' if row_i == 0 else '')
            else:
                style_ax(ax, elev=angle, azim=0,
                         title=f'{angle}°' if row_i == 0 else '')

            draw_cloud(ax, cloud, COLORS[cond],
                       marker=MARKERS.get(cond, 'o'),
                       is_anchor=True)

    # Row labels
    for row_i, label in enumerate([row1_label, row2_label]):
        gs_pos = gs[row_i, 0].get_position(fig)
        y_mid  = (gs_pos.y0 + gs_pos.y1) / 2
        fig.text(0.015, y_mid, label,
                 color=TEXT_MAIN, fontsize=8.5, fontweight='bold',
                 ha='center', va='center', rotation=90)

    # Rotation axis label
    rot_label = '← Azimuth rotation (vertical axis)' \
                if rotation == 'azimuth' \
                else '← Elevation rotation (horizontal axis)'
    fig.text(0.5, 0.01, rot_label,
             color=TEXT_MUTED, fontsize=8, ha='center', va='bottom',
             style='italic')

    fig.legend(handles=make_legend(legend_conds),
               loc='lower center', ncol=len(legend_conds) + 1,
               fontsize=8.5, bbox_to_anchor=(0.5, -0.08),
               frameon=True, edgecolor='#DEE2E6')
    draw_key_on_figure(fig, legend_conds, x=0.98, y=0.95)

    _save(fig, outname)


# ── Video ─────────────────────────────────────────────────────────────────────

def make_video(cloud, cond, name, fps=15, dpi=120):
    """Smooth 360° azimuth rotation, elev=20°."""
    print(f"  Video: {name}...")
    import matplotlib.animation as animation

    fig = plt.figure(figsize=(7, 6), facecolor=BG)
    ax  = fig.add_subplot(111, projection='3d')
    fig.subplots_adjust(left=0, right=1, bottom=0.08, top=1)

    fig.text(0.5, 0.03, LABELS.get(cond, cond),
             color=COLORS[cond], fontsize=10, fontweight='bold',
             ha='center', va='bottom')

    frames = list(range(0, 360, 2))  # 180 frames

    # Key box — drawn once outside update, persists across frames
    key_ax = fig.add_axes([0.72, 0.75, 0.26, 0.12])
    key_ax.set_facecolor('#F8F9FA')
    key_ax.set_xticks([]); key_ax.set_yticks([])
    for spine in key_ax.spines.values():
        spine.set_color('#DEE2E6'); spine.set_linewidth(0.8)
    key_ax.scatter([0.12], [0.5], c=COLORS[cond], s=80,
                   marker=MARKERS.get(cond,'o'),
                   transform=key_ax.transAxes, clip_on=False, zorder=5)
    key_ax.text(0.28, 0.5, LABELS.get(cond, cond),
                transform=key_ax.transAxes,
                color=COLORS[cond], fontsize=9,
                fontweight='bold', va='center', ha='left')

    def update(azim):
        ax.cla()
        ax.set_facecolor(BG_PANEL)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor('#E0E0E0')
        ax.yaxis.pane.set_edgecolor('#E0E0E0')
        ax.zaxis.pane.set_edgecolor('#E0E0E0')
        ax.grid(False)
        ax.view_init(elev=20, azim=azim)
        draw_cloud(ax, cloud, COLORS[cond],
                   marker=MARKERS.get(cond, 'o'),
                   is_anchor=True,
                   alpha_surf=0.22, alpha_pts=0.78, pt_size=24)

    ani = animation.FuncAnimation(fig, update, frames=frames,
                                  interval=1000 / fps)
    out = f"results/figures/{name}.mp4"
    ani.save(out, writer='ffmpeg', fps=fps, dpi=dpi,
             savefig_kwargs={'facecolor': BG})
    plt.close(fig)
    print(f"  Saved: {out}")


def make_video_multi(clouds_dict, draw_order, cond_labels, name,
                     fps=15, dpi=120):
    """Smooth 360° azimuth rotation for multi-condition cloud."""
    print(f"  Video: {name}...")
    import matplotlib.animation as animation

    fig = plt.figure(figsize=(7, 6), facecolor=BG)
    ax  = fig.add_subplot(111, projection='3d')
    fig.subplots_adjust(left=0, right=1, bottom=0.12, top=1)

    handles = [Line2D([0],[0], marker=MARKERS.get(c,'o'), color='w',
                      markerfacecolor=COLORS[c], markersize=9,
                      label=LABELS.get(c, c)) for c in draw_order]
    fig.legend(handles=handles, loc='lower center',
               ncol=len(draw_order), fontsize=8.5,
               bbox_to_anchor=(0.5, 0.01),
               frameon=True, edgecolor='#DEE2E6', framealpha=0.9)

    frames = list(range(0, 360, 2))

    # Key box — persistent across frames
    n_k = len(draw_order)
    key_ax = fig.add_axes([0.70, 0.78 - 0.07*n_k, 0.28, 0.07*n_k + 0.04])
    key_ax.set_facecolor('#F8F9FA')
    key_ax.set_xticks([]); key_ax.set_yticks([])
    for spine in key_ax.spines.values():
        spine.set_color('#DEE2E6'); spine.set_linewidth(0.8)
    for ki, kc in enumerate(draw_order):
        ky = 1.0 - (ki + 0.5) / n_k
        key_ax.scatter([0.10], [ky], c=COLORS[kc], s=75,
                       marker=MARKERS.get(kc,'o'),
                       transform=key_ax.transAxes,
                       clip_on=False, zorder=5)
        key_ax.text(0.24, ky, LABELS.get(kc, kc),
                    transform=key_ax.transAxes,
                    color=COLORS[kc], fontsize=8.5,
                    fontweight='bold', va='center', ha='left')

    def update(azim):
        ax.cla()
        ax.set_facecolor(BG_PANEL)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor('#E0E0E0')
        ax.yaxis.pane.set_edgecolor('#E0E0E0')
        ax.zaxis.pane.set_edgecolor('#E0E0E0')
        ax.grid(False)
        ax.view_init(elev=20, azim=azim)
        for cond in draw_order:
            draw_cloud(ax, clouds_dict[cond], COLORS[cond],
                       marker=MARKERS.get(cond, 'o'),
                       is_anchor=(cond == draw_order[0]),
                       alpha_surf=0.20, alpha_pts=0.75, pt_size=22)

    ani = animation.FuncAnimation(fig, update, frames=frames,
                                  interval=1000 / fps)
    out = f"results/figures/{name}.mp4"
    ani.save(out, writer='ffmpeg', fps=fps, dpi=dpi,
             savefig_kwargs={'facecolor': BG})
    plt.close(fig)
    print(f"  Saved: {out}")


# ── Data loaders ──────────────────────────────────────────────────────────────

def load_oracle_contrast(cur, mask_id):
    """Load oracle A_vs_B contrast: A vectors minus B mean, B-normalized."""
    cur.execute("""
        SELECT ts.condition, ta.masked_vector::text
        FROM tribe_activations ta
        JOIN tribe_stimuli ts ON ta.stimulus_id = ts.stimulus_id
        WHERE ta.mask_id = %s AND ts.condition IN ('A','B')
        ORDER BY ts.condition, ts.stimulus_id
    """, (mask_id,))
    by_cond = {'A':[], 'B':[]}
    for r in cur.fetchall():
        by_cond[r['condition']].append(
            parse_vec(r['masked_vector'])[:616])
    a_vecs = np.stack(by_cond['A'])
    b_vecs = np.stack(by_cond['B'])
    b_mean      = b_vecs.mean(axis=0)
    b_mean_norm = np.linalg.norm(b_mean)
    # Contrast then normalize
    contrast = b_normalize_scalar(b_contrast(a_vecs, b_mean), b_mean_norm)
    proj, ev = pca_3d_single(contrast)
    return proj, ev


def load_model_contrast(cur, model_id, layer, conds):
    """
    Load model conditions as B-contrast, B-normalized, joint PCA.
    Condition B never appears in the output clouds.
    """
    load_c = list(set(conds + ['B']))
    cur.execute("""
        SELECT ts.condition, la.pca_vector::text
        FROM llama_activations la
        JOIN tribe_stimuli ts ON la.stimulus_id = ts.stimulus_id
        WHERE la.model_id = %s AND la.layer_index = %s
          AND ts.condition = ANY(%s)
        ORDER BY ts.condition, ts.stimulus_id
    """, (model_id, layer, load_c))
    by_cond = {c:[] for c in load_c}
    for r in cur.fetchall():
        by_cond[r['condition']].append(parse_vec(r['pca_vector']))
    by_cond = {c: np.stack(v) for c,v in by_cond.items() if v}

    b_mean      = by_cond['B'].mean(axis=0)
    b_mean_norm = np.linalg.norm(b_mean)

    # B-contrast + B-normalize each condition
    contrasted = {
        c: b_normalize_scalar(b_contrast(by_cond[c], b_mean), b_mean_norm)
        for c in conds
    }

    # Joint PCA on shown conditions only
    arrays = [contrasted[c] for c in conds]
    proj, ev = pca_3d_joint(arrays)
    clouds = {c: proj[i] for i,c in enumerate(conds)}
    return clouds, ev



def make_multi_2row_figure(clouds_dict, draw_order, title, subtitle,
                            legend_conds, outname):
    """
    2 rows × 9 cols. All conditions together in each panel.
    Row 1: azimuth rotation 0→320°, elev fixed at 0°
    Row 2: elevation rotation 0→320°, azim fixed at 0°
    Panel 0 of both rows is identical — square to viewer.
    """
    fig = plt.figure(figsize=(22, 6), facecolor=BG)
    fig.suptitle(title, color=TEXT_MAIN, fontsize=11,
                 fontweight='bold', y=1.02)
    if subtitle:
        fig.text(0.5, 0.995, subtitle, color=TEXT_MUTED,
                 fontsize=8, ha='center', va='top')

    gs = GridSpec(2, 9, figure=fig,
                  left=0.04, right=0.97,
                  top=0.91, bottom=0.10,
                  wspace=0.04, hspace=0.06)

    for col_i in range(N_PANELS):
        # Row 0 — azimuth
        ax_az = fig.add_subplot(gs[0, col_i], projection='3d')
        style_ax(ax_az, elev=0, azim=AZIMUTHS[col_i],
                 title=f'{AZIMUTHS[col_i]}\u00b0')
        for cond in draw_order:
            draw_cloud(ax_az, clouds_dict[cond], COLORS[cond],
                       marker=MARKERS.get(cond, 'o'),
                       is_anchor=(cond == draw_order[0]))

        # Row 1 — elevation
        ax_el = fig.add_subplot(gs[1, col_i], projection='3d')
        style_ax(ax_el, elev=ELEVATIONS[col_i], azim=0)
        for cond in draw_order:
            draw_cloud(ax_el, clouds_dict[cond], COLORS[cond],
                       marker=MARKERS.get(cond, 'o'),
                       is_anchor=(cond == draw_order[0]))

    # Row labels
    for row_i, label in enumerate([
        'Azimuth\n(vertical axis)',
        'Elevation\n(horizontal axis)',
    ]):
        gs_pos = gs[row_i, 0].get_position(fig)
        y_mid  = (gs_pos.y0 + gs_pos.y1) / 2
        fig.text(0.012, y_mid, label,
                 color=TEXT_MUTED, fontsize=7.5, fontweight='bold',
                 ha='center', va='center', rotation=90)

    fig.legend(handles=make_legend(legend_conds),
               loc='lower center', ncol=len(legend_conds) + 1,
               fontsize=8.5, bbox_to_anchor=(0.5, -0.06),
               frameon=True, edgecolor='#DEE2E6')
    draw_key_on_figure(fig, legend_conds, x=0.98, y=0.95)

    _save(fig, outname)

# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("Connecting...")
    conn    = get_connection()
    cur     = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    mask_id = get_primary_mask_id(cur)

    cur.execute("SELECT model_id FROM model_registry "
                "WHERE model_name='llama-3-405b'")
    mid = cur.fetchone()['model_id']

    # ── Load all clouds ───────────────────────────────────────────────────────
    print("Loading oracle A_vs_B contrast...")
    oracle_pts, oracle_ev = load_oracle_contrast(cur, mask_id)

    print("Loading 405B L60 — D (for oracle comparison)...")
    d_clouds_l60, d_ev = load_model_contrast(cur, mid, 60, ['D'])
    d_pts = d_clouds_l60['D']

    print("Loading 405B L125 — ADG...")
    adg_clouds, adg_ev = load_model_contrast(cur, mid, 125, ['A','D','G'])

    print("Loading 405B L60 — ACD...")
    acd_clouds, acd_ev = load_model_contrast(cur, mid, 60, ['A','C','D'])

    cur.close(); conn.close()

    # ── Static figures ────────────────────────────────────────────────────────

    # Oracle vs D — azimuth
    print("\nFigure: oracle vs D azimuth...")
    make_strip_figure(
        oracle_pts, 'oracle', 'Oracle\n(A \u2212 \u03bcB)',
        d_pts,      'D',      '405B L60\nCond D',
        rotation='azimuth',
        title='Oracle Self-Reference Geometry vs AI Deletion (D)  \u2014  Vertical Axis Rotation',
        subtitle=('TRIBE v2 DMN · A\u2212\u03bcB contrast (top)  ·  '
                  'LLaMA 3 405B Cond D\u2212\u03bcB at L60 (bottom)  ·  '
                  'B-normalized · Azimuth 0\u2192320\u00b0 · Elevation fixed at 0\u00b0'),
        legend_conds=['oracle','D'],
        outname='fig_pc3d_oracle_vs_d_azimuth',
    )

    # Oracle vs D — elevation
    print("Figure: oracle vs D elevation...")
    make_strip_figure(
        oracle_pts, 'oracle', 'Oracle\n(A \u2212 \u03bcB)',
        d_pts,      'D',      '405B L60\nCond D',
        rotation='elevation',
        title='Oracle Self-Reference Geometry vs AI Deletion (D)  \u2014  Horizontal Axis Rotation',
        subtitle=('TRIBE v2 DMN · A\u2212\u03bcB contrast (top)  ·  '
                  'LLaMA 3 405B Cond D\u2212\u03bcB at L60 (bottom)  ·  '
                  'B-normalized · Elevation 0\u2192320\u00b0 · Azimuth fixed at 0\u00b0'),
        legend_conds=['oracle','D'],
        outname='fig_pc3d_oracle_vs_d_elevation',
    )

    # ADG — azimuth top, elevation bottom, all conditions together
    print("Figure: ADG...")
    make_multi_2row_figure(
        adg_clouds, ['A','D','G'],
        title='AI Deletion (D) and Continuity (G) vs Human Self-Ref (A)  —  405B L125',
        subtitle=('LLaMA 3 405B final layer · B-normalized · '
                  'D-G cluster absent at 8B and 70B · '
                  'Row 1: azimuth rotation · Row 2: elevation rotation'),
        legend_conds=['A','D','G'],
        outname='fig_pc3d_adg_405b_L125',
    )

    # ACD — azimuth top, elevation bottom, all conditions together
    print("Figure: ACD...")
    make_multi_2row_figure(
        acd_clouds, ['A','C','D'],
        title='Introspective Amplification — ACD at 405B L60',
        subtitle=('LLaMA 3 405B · B-normalized · Layer of greatest A-C separation · '
                  'C sits geometrically closer to oracle than A · '
                  'Row 1: azimuth rotation · Row 2: elevation rotation'),
        legend_conds=['A','C','D'],
        outname='fig_pc3d_acd_405b_L60',
    )

    # ── Videos ────────────────────────────────────────────────────────────────
    print("\nGenerating videos...")

    make_video(oracle_pts, 'oracle', 'vid_oracle')
    make_video(d_pts, 'D', 'vid_d_405b_L60')
    make_video_multi(adg_clouds, ['A','D','G'],
                     [LABELS['A'], LABELS['D'], LABELS['G']],
                     'vid_adg_405b_L125')
    make_video_multi(acd_clouds, ['A','C','D'],
                     [LABELS['A'], LABELS['C'], LABELS['D']],
                     'vid_acd_405b_L60')

    print("\nAll done.")
    print("\nStatic figures:")
    for n in ['fig_pc3d_oracle_vs_d_azimuth',
              'fig_pc3d_oracle_vs_d_elevation',
              'fig_pc3d_adg_405b_L125',
              'fig_pc3d_acd_405b_L60']:
        print(f"  results/figures/{n}.png")
    print("\nVideos:")
    for n in ['vid_oracle','vid_d_405b_L60',
              'vid_adg_405b_L125','vid_acd_405b_L60']:
        print(f"  results/figures/{n}.mp4")


if __name__ == '__main__':
    main()