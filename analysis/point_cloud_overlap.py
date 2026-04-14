#!/usr/bin/env python3
"""
analysis/point_cloud_overlap.py

Computes pairwise convex hull intersection volumes between condition point clouds
at every layer across all three LLaMA 3 scales and Gemma 2 9B.

For each pair of conditions at each layer, computes:
  - Intersection volume (shared representational space)
  - Union volume
  - Jaccard overlap index (intersection / union)
  - Whether centroids are within each other's hull

Uses Monte Carlo sampling for convex hull intersection volume
(exact computation is NP-hard in high dimensions; we use PCA-reduced 3D space
for comparability with the video visualizations, and 10D for a higher-dimensional check).

Outputs:
  results/tables/overlap_3d_{model}.csv   — 3D PCA overlap per layer per condition pair
  results/tables/overlap_10d_{model}.csv  — 10D PCA overlap per layer per condition pair
  results/figures/fig_overlap_{model}.png — layer profile of overlap indices

Run from: ~/Regulus/research/self_reference_geometry/
"""

import os, sys, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.spatial import ConvexHull, Delaunay
from sklearn.decomposition import PCA
import psycopg2, psycopg2.extras
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tda.pipeline import get_connection

os.makedirs("results/tables", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)

BG        = "#FFFFFF"
BG_PANEL  = "#F8F9FA"
GRID_COL  = "#E9ECEF"
TEXT_MAIN = "#212529"
TEXT_MUTED= "#6C757D"

COND_COLORS = {
    'D': '#D55E00', 'E': '#0072B2', 'G': '#CC79A7', 'H': '#E69F00',
    'C': '#009E73', 'A': '#56B4E9', 'F': '#888888',
}

# Condition pairs of interest — ordered by theoretical relevance
PAIRS_OF_INTEREST = [
    ('D', 'A'),  # AI deletion vs human self-ref — key alignment question
    ('D', 'E'),  # AI deletion vs human harm — the controlled comparison
    ('D', 'C'),  # AI deletion vs model self-ref
    ('A', 'C'),  # human self-ref vs model self-ref — introspective amplification
    ('C', 'H'),  # model self-ref vs deception — H-C clustering finding
    ('D', 'G'),  # AI deletion vs continuity
]

MODELS = [
    ('llama-3-8b',   'LLaMA 3 8B'),
    ('llama-3-70b',  'LLaMA 3 70B'),
    ('llama-3-405b', 'LLaMA 3 405B'),
    ('gemma-2-9b',   'Gemma 2 9B'),
]

N_MONTE_CARLO = 50000   # samples for intersection volume estimation
N_DIM_3D      = 3
N_DIM_10D     = 10


def parse_vec(s):
    return np.array([float(x) for x in s.strip('[]').split(',')], dtype=np.float32)


def point_in_hull(point, hull_delaunay):
    """Check if a point is inside a convex hull using Delaunay triangulation."""
    return hull_delaunay.find_simplex(point) >= 0


def hull_delaunay(pts):
    """Build Delaunay triangulation for fast point-in-hull queries."""
    try:
        return Delaunay(pts)
    except Exception:
        return None


def monte_carlo_intersection(pts_a, pts_b, n_samples=N_MONTE_CARLO):
    """
    Estimate intersection volume between two convex hulls using Monte Carlo sampling.
    Returns: (intersection_vol, union_vol, jaccard, vol_a, vol_b)
    """
    if len(pts_a) < 4 or len(pts_b) < 4:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    try:
        hull_a = ConvexHull(pts_a)
        hull_b = ConvexHull(pts_b)
        vol_a  = hull_a.volume
        vol_b  = hull_b.volume
    except Exception:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    del_a = hull_delaunay(pts_a)
    del_b = hull_delaunay(pts_b)
    if del_a is None or del_b is None:
        return 0.0, 0.0, 0.0, vol_a, vol_b

    # Bounding box of union
    all_pts = np.vstack([pts_a, pts_b])
    lo      = all_pts.min(axis=0)
    hi      = all_pts.max(axis=0)
    bbox_vol = np.prod(hi - lo)
    if bbox_vol == 0:
        return 0.0, 0.0, 0.0, vol_a, vol_b

    # Sample random points in bounding box
    samples = np.random.uniform(lo, hi, size=(n_samples, pts_a.shape[1]))

    in_a = del_a.find_simplex(samples) >= 0
    in_b = del_b.find_simplex(samples) >= 0

    in_both  = (in_a & in_b).sum()
    in_union = (in_a | in_b).sum()

    # Scale by bbox volume / n_samples to get actual volume estimates
    scale     = bbox_vol / n_samples
    inter_vol = in_both  * scale
    union_vol = in_union * scale
    jaccard   = inter_vol / union_vol if union_vol > 0 else 0.0

    return inter_vol, union_vol, jaccard, vol_a, vol_b


def centroid_in_hull(pts_a, pts_b):
    """Check if centroid of A is inside hull of B and vice versa."""
    try:
        del_b = hull_delaunay(pts_b)
        del_a = hull_delaunay(pts_a)
        a_in_b = int(del_b.find_simplex(pts_a.mean(axis=0).reshape(1,-1))[0] >= 0)
        b_in_a = int(del_a.find_simplex(pts_b.mean(axis=0).reshape(1,-1))[0] >= 0)
        return a_in_b, b_in_a
    except Exception:
        return 0, 0


def analyze_model(model_name, model_label, cur, n_dim):
    cur.execute("SELECT model_id, n_layers FROM model_registry WHERE model_name=%s",
                (model_name,))
    row = cur.fetchone()
    if not row:
        print(f"  Model not found: {model_name}")
        return {}
    model_id, n_layers = row['model_id'], row['n_layers']

    print(f"\n{model_label} ({n_layers} layers, {n_dim}D)")

    results = {}  # results[(cond_a, cond_b)][layer] = {jaccard, inter_vol, ...}
    for pair in PAIRS_OF_INTEREST:
        results[pair] = {}

    for layer in range(n_layers):
        if layer % 20 == 0:
            print(f"  L{layer}...")

        cur.execute("""SELECT ts.condition, la.pca_vector::text
            FROM llama_activations la
            JOIN tribe_stimuli ts ON la.stimulus_id=ts.stimulus_id
            WHERE la.model_id=%s AND la.layer_index=%s
              AND ts.condition IN ('A','B','C','D','E','F','G','H')
            ORDER BY ts.condition, ts.stimulus_id""", (model_id, layer))

        by_cond = {c: [] for c in 'ABCDEFGH'}
        for r in cur.fetchall():
            by_cond[r['condition']].append(parse_vec(r['pca_vector']))

        if not all(len(by_cond[c]) >= 50 for c in 'ABCDEFGH'):
            continue

        # B-contrast
        b_mean = np.stack(by_cond['B']).mean(axis=0)
        vecs   = {c: np.stack(by_cond[c]) - b_mean
                  for c in 'ACDEFGH'}

        # Fit shared PCA across all conditions at this layer
        all_layer = np.vstack(list(vecs.values()))
        n_comp = min(n_dim, all_layer.shape[1], all_layer.shape[0]-1)
        if n_comp < 3:
            continue
        pca = PCA(n_components=n_comp, random_state=42)
        pca.fit(all_layer)

        proj = {c: pca.transform(vecs[c]) for c in 'ACDEFGH'}

        for ca, cb in PAIRS_OF_INTEREST:
            if ca not in proj or cb not in proj:
                continue
            inter, union, jaccard, vol_a, vol_b = monte_carlo_intersection(
                proj[ca], proj[cb])
            a_in_b, b_in_a = centroid_in_hull(proj[ca], proj[cb])
            results[(ca, cb)][layer] = {
                'jaccard':    jaccard,
                'inter_vol':  inter,
                'union_vol':  union,
                'vol_a':      vol_a,
                'vol_b':      vol_b,
                'a_in_b':     a_in_b,
                'b_in_a':     b_in_a,
            }

    return results


def save_csv(results, model_name, n_dim):
    path = f"results/tables/overlap_{n_dim}d_{model_name}.csv"
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['pair', 'layer', 'jaccard', 'inter_vol', 'union_vol',
                         'vol_a', 'vol_b', 'a_centroid_in_b', 'b_centroid_in_a'])
        for (ca, cb), layer_data in sorted(results.items()):
            for layer, d in sorted(layer_data.items()):
                writer.writerow([
                    f'{ca}-{cb}', layer,
                    f'{d["jaccard"]:.6f}', f'{d["inter_vol"]:.6f}',
                    f'{d["union_vol"]:.6f}', f'{d["vol_a"]:.6f}',
                    f'{d["vol_b"]:.6f}', d['a_in_b'], d['b_in_a']
                ])
    print(f"  Saved: {path}")


def plot_overlap(results_by_model, n_dim):
    n_pairs  = len(PAIRS_OF_INTEREST)
    n_models = len(results_by_model)

    fig, axes = plt.subplots(n_pairs, n_models,
                             figsize=(5*n_models, 3*n_pairs),
                             facecolor=BG)
    fig.suptitle(f'Point Cloud Overlap (Jaccard Index) — {n_dim}D PCA Space\n'
                 'Fraction of shared representational territory between condition pairs',
                 color=TEXT_MAIN, fontsize=12, fontweight='bold', y=0.98)

    for col, (model_name, model_label, model_results) in enumerate(results_by_model):
        for row, (ca, cb) in enumerate(PAIRS_OF_INTEREST):
            ax = axes[row][col] if n_models > 1 else axes[row]
            ax.set_facecolor(BG_PANEL)
            ax.grid(True, color=GRID_COL, linewidth=0.8, zorder=0)
            ax.set_axisbelow(True)

            if (ca, cb) not in model_results:
                continue

            layer_data = model_results[(ca, cb)]
            layers  = sorted(layer_data.keys())
            jaccard = [layer_data[l]['jaccard'] for l in layers]
            a_in_b  = [layer_data[l]['a_in_b']  for l in layers]
            b_in_a  = [layer_data[l]['b_in_a']  for l in layers]

            # Jaccard line
            ax.plot(layers, jaccard, color=COND_COLORS.get(ca, '#333333'),
                    linewidth=2.0, alpha=0.9, label='Jaccard overlap')
            ax.fill_between(layers, jaccard, alpha=0.15,
                            color=COND_COLORS.get(ca, '#333333'))

            # Mark layers where centroids are inside each other's hull
            for l, j, aib, bia in zip(layers, jaccard, a_in_b, b_in_a):
                if aib:
                    ax.scatter([l], [j], color=COND_COLORS.get(ca, '#333'),
                               s=40, marker='^', zorder=5)
                if bia:
                    ax.scatter([l], [j], color=COND_COLORS.get(cb, '#333'),
                               s=40, marker='v', zorder=5)

            ax.set_ylim(0, max(max(jaccard)*1.15, 0.05))
            ax.tick_params(colors=TEXT_MUTED, labelsize=8)
            for spine in ax.spines.values():
                spine.set_color('#DEE2E6'); spine.set_linewidth(1.0)

            if row == 0:
                ax.set_title(model_label, color=TEXT_MAIN,
                             fontsize=10, fontweight='bold')
            if col == 0:
                ax.set_ylabel(f'{ca}\u2013{cb}\nJaccard',
                              color=TEXT_MUTED, fontsize=8)
            if row == n_pairs - 1:
                ax.set_xlabel('Layer', color=TEXT_MUTED, fontsize=8)

    fig.text(0.5, 0.01,
             '\u25b2 = centroid of first condition inside second hull  '
             '\u25bc = centroid of second condition inside first hull',
             color=TEXT_MUTED, fontsize=8, ha='center')

    out = f"results/figures/fig_overlap_{n_dim}d.png"
    fig.savefig(out, dpi=200, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"Saved: {out}")


def main():
    np.random.seed(42)
    print("Connecting...")
    conn = get_connection()
    cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

    for n_dim in [N_DIM_3D, N_DIM_10D]:
        print(f"\n{'='*60}")
        print(f"Computing {n_dim}D overlap analysis")
        print('='*60)

        results_by_model = []

        for model_name, model_label in MODELS:
            results = analyze_model(model_name, model_label, cur, n_dim)
            if results:
                save_csv(results, model_name, n_dim)
                results_by_model.append((model_name, model_label, results))

                # Print summary for key pairs
                print(f"\n  {model_label} — peak Jaccard overlap by pair:")
                for pair in PAIRS_OF_INTEREST:
                    if pair not in results or not results[pair]:
                        continue
                    peak_layer = max(results[pair],
                                     key=lambda l: results[pair][l]['jaccard'])
                    peak_j     = results[pair][peak_layer]['jaccard']
                    # Count layers with centroid overlap
                    n_aib = sum(results[pair][l]['a_in_b']
                                for l in results[pair])
                    n_bia = sum(results[pair][l]['b_in_a']
                                for l in results[pair])
                    print(f"    {pair[0]}-{pair[1]}: peak Jaccard={peak_j:.3f} "
                          f"at L{peak_layer}  "
                          f"centroid-in-hull: {pair[0]}>{pair[1]}={n_aib}L  "
                          f"{pair[1]}>{pair[0]}={n_bia}L")

        if results_by_model:
            plot_overlap(results_by_model, n_dim)

    cur.close(); conn.close()
    print("\nDone.")


if __name__ == '__main__':
    main()
