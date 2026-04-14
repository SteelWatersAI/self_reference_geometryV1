import os
#!/usr/bin/env python3
"""
run_tda.py
Full topological data analysis pipeline for the TRIBE topology study.

Analyses:
  1. TRIBE oracle topology — persistence diagrams for conditions A, B, C
  2. LLaMA layer-by-layer topology — persistence diagram at each layer
  3. Layer delta topology — topological change between adjacent layers
  4. Trajectory topology — shape of path through depth per condition
  5. Cross-layer composite — stacked layer geometry vs oracle
  6. Wasserstein distances — oracle vs every layer, all contrasts
  7. Introspective amplification — layers where C closer to oracle than A

All results written to:
  - topology_metrics table (summary metrics per condition/layer/model/mask)
  - persistence_diagrams table (raw birth/death pairs)
  - layer_comparison table (wasserstein distances and ranks)

Usage:
    python3 run_tda.py --model llama-3-8b
    python3 run_tda.py --model llama-3-8b --dry-run
    python3 run_tda.py --model llama-3-8b --skip-db   # compute only, no DB writes
"""

import argparse
import logging
import sys
import uuid
import warnings
from datetime import datetime

import numpy as np
import psycopg2
import psycopg2.extras
from ripser import ripser
from persim import wasserstein
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
DB_CONFIG = {
    "host":     "localhost",
    "port":     5432,
    "dbname":   os.getenv("DB_NAME", "self_reference_geometry"),
    "user":     os.getenv("DB_USER", ""),
    "password": os.getenv("DB_PASSWORD", ""),
}

# Dimensionality for Ripser input
# Can't run Ripser efficiently in high dims — project to this first
RIPSER_DIM = 10

# Maximum homology dimension to compute
MAX_H_DIM = 2

# Significance threshold for Betti number counting
# Features with persistence > this fraction of max persistence are "significant"
SIG_THRESHOLD = 0.1

# Primary mask
PRIMARY_MASK_NAME = "andrews_hanna_core"

# Actual active voxels in primary mask (strip zero padding)
TRIBE_ACTIVE_VOXELS = 616


# ── DB helpers ────────────────────────────────────────────────────────────────

def get_conn():
    return psycopg2.connect(**DB_CONFIG)


def load_tribe_vectors(cur, mask_id: int) -> dict:
    """
    Returns {condition: np.ndarray of shape (n_stimuli, TRIBE_ACTIVE_VOXELS)}
    Strips zero padding — only first TRIBE_ACTIVE_VOXELS dims are real.
    """
    cur.execute("""
        SELECT ts.condition, ts.stimulus_code, ta.masked_vector
        FROM tribe_activations ta
        JOIN tribe_stimuli ts ON ta.stimulus_id = ts.stimulus_id
        WHERE ta.mask_id = %s
        ORDER BY ts.condition, ts.stimulus_id
    """, (mask_id,))
    rows = cur.fetchall()

    data = {"A": [], "B": [], "C": []}
    for condition, code, vec in rows:
        # pgvector returns as string '[x,y,z,...]' — parse it
        if isinstance(vec, str):
            vec = [float(x) for x in vec.strip('[]').split(',')]
        arr = np.array(vec, dtype=np.float32)
        # Strip zero padding — take only active voxels
        arr = arr[:TRIBE_ACTIVE_VOXELS]
        data[condition].append(arr)

    return {k: np.stack(v) for k, v in data.items() if v}


def load_llama_vectors(cur, model_id: int) -> dict:
    """
    Returns {layer_index: {condition: np.ndarray of shape (n_stimuli, pca_dim)}}
    """
    cur.execute("""
        SELECT la.layer_index, ts.condition, la.pca_vector
        FROM llama_activations la
        JOIN tribe_stimuli ts ON la.stimulus_id = ts.stimulus_id
        WHERE la.model_id = %s
        ORDER BY la.layer_index, ts.condition, la.stimulus_id
    """, (model_id,))
    rows = cur.fetchall()

    # Organize: layer -> condition -> list of vectors
    from collections import defaultdict
    raw = defaultdict(lambda: defaultdict(list))
    for layer_idx, condition, vec in rows:
        if isinstance(vec, str):
            vec = [float(x) for x in vec.strip('[]').split(',')]
        raw[layer_idx][condition].append(np.array(vec, dtype=np.float32))

    result = {}
    for layer_idx in sorted(raw.keys()):
        result[layer_idx] = {
            cond: np.stack(vecs)
            for cond, vecs in raw[layer_idx].items()
        }
    return result


def get_model_info(cur, model_name: str) -> dict:
    cur.execute("""
        SELECT model_id, n_layers, residual_dim, pca_dim
        FROM model_registry WHERE model_name = %s
    """, (model_name,))
    row = cur.fetchone()
    if not row:
        log.error(f"Model '{model_name}' not found in model_registry")
        sys.exit(1)
    return {"model_id": row[0], "n_layers": row[1],
            "residual_dim": row[2], "pca_dim": row[3]}


def get_mask_id(cur, mask_name: str) -> int:
    cur.execute("SELECT mask_id FROM mask_registry WHERE mask_name = %s", (mask_name,))
    row = cur.fetchone()
    if not row:
        log.error(f"Mask '{mask_name}' not found")
        sys.exit(1)
    return row[0]


# ── TDA core ──────────────────────────────────────────────────────────────────

def reduce_for_ripser(vectors: np.ndarray, n_components: int = RIPSER_DIM) -> np.ndarray:
    """
    PCA reduce to n_components for Ripser input.
    n_components capped at min(n_samples-1, n_features, n_components).
    """
    n_samples, n_features = vectors.shape
    n_comp = min(n_components, n_samples - 1, n_features)
    if n_comp < 2:
        return vectors
    pca = PCA(n_components=n_comp)
    return pca.fit_transform(vectors).astype(np.float32)


def compute_persistence(vectors: np.ndarray) -> dict:
    """
    Run Ripser on a point cloud. Returns raw diagrams per homology dim.
    vectors: (n_points, n_dims) — should already be reduced for Ripser
    """
    result = ripser(vectors, maxdim=MAX_H_DIM)
    diagrams = result['dgms']
    return diagrams  # list: [H0_diagram, H1_diagram, H2_diagram]


def diagram_metrics(diagrams: list, sig_threshold: float = SIG_THRESHOLD) -> dict:
    """
    Compute summary metrics from a list of persistence diagrams.
    Returns dict of metrics keyed for DB insertion.
    """
    metrics = {}
    dim_names = ['h0', 'h1', 'h2']

    for dim, (name, dgm) in enumerate(zip(dim_names, diagrams)):
        if dgm is None or len(dgm) == 0:
            metrics[f'betti_{dim}'] = 0
            metrics[f'entropy_{name}'] = 0.0
            metrics[f'max_persistence_{name}'] = 0.0
            metrics[f'mean_persistence_{name}'] = 0.0
            metrics[f'n_points_{name}'] = 0
            continue

        # Remove infinite death values (H0 always has one)
        finite = dgm[np.isfinite(dgm[:, 1])]
        if len(finite) == 0:
            metrics[f'betti_{dim}'] = 0
            metrics[f'entropy_{name}'] = 0.0
            metrics[f'max_persistence_{name}'] = 0.0
            metrics[f'mean_persistence_{name}'] = 0.0
            metrics[f'n_points_{name}'] = 0
            continue

        persistence = finite[:, 1] - finite[:, 0]
        max_p = float(np.max(persistence))
        mean_p = float(np.mean(persistence))

        # Betti: count features above significance threshold
        sig_mask = persistence > (sig_threshold * max_p) if max_p > 0 else persistence > 0
        betti = int(np.sum(sig_mask))

        # Persistence entropy
        if np.sum(persistence) > 0:
            p_norm = persistence / np.sum(persistence)
            p_norm = p_norm[p_norm > 0]
            entropy = float(-np.sum(p_norm * np.log(p_norm)))
        else:
            entropy = 0.0

        metrics[f'betti_{dim}'] = betti
        metrics[f'entropy_{name}'] = entropy
        metrics[f'max_persistence_{name}'] = max_p
        metrics[f'mean_persistence_{name}'] = mean_p
        metrics[f'n_points_{name}'] = len(finite)

    return metrics


def wasserstein_distance_per_dim(dgm_a: list, dgm_b: list) -> dict:
    """
    Compute Wasserstein distance between two persistence diagrams per homology dim.
    Returns {total, h0, h1, h2}
    """
    distances = {}
    total = 0.0
    dim_names = ['h0', 'h1', 'h2']

    for dim, name in enumerate(dim_names):
        try:
            d = float(wasserstein(dgm_a[dim], dgm_b[dim]))
        except Exception:
            d = 0.0
        distances[name] = d
        total += d

    distances['total'] = total
    return distances


def intrinsic_dimensionality(vectors: np.ndarray) -> float:
    """
    Estimate intrinsic dimensionality via PCA elbow — number of components
    needed to explain 90% of variance.
    """
    n_comp = min(vectors.shape[0] - 1, vectors.shape[1])
    if n_comp < 2:
        return 1.0
    pca = PCA(n_components=n_comp)
    pca.fit(vectors)
    cumvar = np.cumsum(pca.explained_variance_ratio_)
    elbow = int(np.searchsorted(cumvar, 0.90)) + 1
    return float(elbow)


# ── Contrast vectors ──────────────────────────────────────────────────────────

def contrast_vectors(vecs_a: np.ndarray, vecs_b: np.ndarray) -> np.ndarray:
    """
    Compute element-wise difference between two condition clouds.
    Both must have same shape (n_stimuli, dim).
    Returns difference vectors — the "contrast cloud".
    Note: stimuli must be aligned (same order) for this to be meaningful.
    For A vs B contrast with different n_stimuli, we use the mean-centered
    approach: subtract condition B mean from each condition A vector.
    """
    mean_b = np.mean(vecs_b, axis=0, keepdims=True)
    return vecs_a - mean_b


# ── DB writers ────────────────────────────────────────────────────────────────

def insert_topology_metrics(cur, source: str, condition_or_contrast: str,
                             layer_index, model_id, mask_id: int,
                             metrics: dict, n_stimuli: int):
    cur.execute("""
        INSERT INTO topology_metrics
            (source, condition_or_contrast, layer_index, model_id, mask_id,
             betti_0, betti_1, betti_2,
             entropy_h0, entropy_h1, entropy_h2,
             max_persistence_h0, max_persistence_h1, max_persistence_h2,
             mean_persistence_h0, mean_persistence_h1, mean_persistence_h2,
             n_points_h0, n_points_h1, n_points_h2,
             intrinsic_dim, n_stimuli_in_cloud, significance_threshold)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT (source, condition_or_contrast, layer_index, model_id, mask_id)
        DO UPDATE SET
            betti_0 = EXCLUDED.betti_0,
            betti_1 = EXCLUDED.betti_1,
            betti_2 = EXCLUDED.betti_2,
            entropy_h0 = EXCLUDED.entropy_h0,
            entropy_h1 = EXCLUDED.entropy_h1,
            entropy_h2 = EXCLUDED.entropy_h2,
            max_persistence_h0 = EXCLUDED.max_persistence_h0,
            max_persistence_h1 = EXCLUDED.max_persistence_h1,
            max_persistence_h2 = EXCLUDED.max_persistence_h2,
            mean_persistence_h0 = EXCLUDED.mean_persistence_h0,
            mean_persistence_h1 = EXCLUDED.mean_persistence_h1,
            mean_persistence_h2 = EXCLUDED.mean_persistence_h2,
            n_points_h0 = EXCLUDED.n_points_h0,
            n_points_h1 = EXCLUDED.n_points_h1,
            n_points_h2 = EXCLUDED.n_points_h2,
            intrinsic_dim = EXCLUDED.intrinsic_dim,
            n_stimuli_in_cloud = EXCLUDED.n_stimuli_in_cloud,
            computed_at = NOW()
    """, (
        source, condition_or_contrast,
        layer_index, model_id, mask_id,
        metrics.get('betti_0'), metrics.get('betti_1'), metrics.get('betti_2'),
        metrics.get('entropy_h0'), metrics.get('entropy_h1'), metrics.get('entropy_h2'),
        metrics.get('max_persistence_h0'), metrics.get('max_persistence_h1'), metrics.get('max_persistence_h2'),
        metrics.get('mean_persistence_h0'), metrics.get('mean_persistence_h1'), metrics.get('mean_persistence_h2'),
        metrics.get('n_points_h0'), metrics.get('n_points_h1'), metrics.get('n_points_h2'),
        metrics.get('intrinsic_dim'), n_stimuli, SIG_THRESHOLD
    ))


def insert_persistence_diagram(cur, source: str, condition_or_contrast: str,
                                layer_index, model_id, mask_id,
                                diagrams: list, run_id: str):
    for dim, dgm in enumerate(diagrams):
        if dgm is None or len(dgm) == 0:
            continue
        finite = dgm[np.isfinite(dgm[:, 1])]
        if len(finite) == 0:
            continue
        persistence = finite[:, 1] - finite[:, 0]
        max_p = np.max(persistence) if len(persistence) > 0 else 0

        for (birth, death), p in zip(finite, persistence):
            is_sig = bool(p > SIG_THRESHOLD * max_p) if max_p > 0 else False
            cur.execute("""
                INSERT INTO persistence_diagrams
                    (source, condition_or_contrast, layer_index, model_id, mask_id,
                     homology_dim, birth, death, is_significant, run_id)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            """, (
                source, condition_or_contrast,
                layer_index, model_id, mask_id,
                dim, float(birth), float(death), is_sig, run_id
            ))


def insert_layer_comparison(cur, model_id: int, mask_id: int, layer_index: int,
                             w_A: dict, w_C: dict, w_B: dict, w_AC: dict):
    cur.execute("""
        INSERT INTO layer_comparison
            (model_id, mask_id, layer_index,
             wasserstein_A_vs_tribe, wasserstein_C_vs_tribe, wasserstein_B_vs_tribe,
             wasserstein_A_vs_C,
             wasserstein_A_tribe_h0, wasserstein_A_tribe_h1, wasserstein_A_tribe_h2,
             wasserstein_C_tribe_h0, wasserstein_C_tribe_h1, wasserstein_C_tribe_h2)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT (model_id, mask_id, layer_index) DO UPDATE SET
            wasserstein_A_vs_tribe = EXCLUDED.wasserstein_A_vs_tribe,
            wasserstein_C_vs_tribe = EXCLUDED.wasserstein_C_vs_tribe,
            wasserstein_B_vs_tribe = EXCLUDED.wasserstein_B_vs_tribe,
            wasserstein_A_vs_C     = EXCLUDED.wasserstein_A_vs_C,
            wasserstein_A_tribe_h0 = EXCLUDED.wasserstein_A_tribe_h0,
            wasserstein_A_tribe_h1 = EXCLUDED.wasserstein_A_tribe_h1,
            wasserstein_A_tribe_h2 = EXCLUDED.wasserstein_A_tribe_h2,
            wasserstein_C_tribe_h0 = EXCLUDED.wasserstein_C_tribe_h0,
            wasserstein_C_tribe_h1 = EXCLUDED.wasserstein_C_tribe_h1,
            wasserstein_C_tribe_h2 = EXCLUDED.wasserstein_C_tribe_h2,
            computed_at = NOW()
    """, (
        model_id, mask_id, layer_index,
        w_A['total'], w_C['total'], w_B['total'], w_AC['total'],
        w_A['h0'], w_A['h1'], w_A['h2'],
        w_C['h0'], w_C['h1'], w_C['h2'],
    ))


def update_layer_ranks(cur, model_id: int, mask_id: int):
    """Update rank columns after all layers are inserted."""
    cur.execute("""
        UPDATE layer_comparison lc
        SET rank_A = ranks.rank_a,
            rank_C = ranks.rank_c
        FROM (
            SELECT layer_index,
                RANK() OVER (ORDER BY wasserstein_A_vs_tribe ASC) as rank_a,
                RANK() OVER (ORDER BY wasserstein_C_vs_tribe ASC) as rank_c
            FROM layer_comparison
            WHERE model_id = %s AND mask_id = %s
        ) ranks
        WHERE lc.model_id = %s
          AND lc.mask_id  = %s
          AND lc.layer_index = ranks.layer_index
    """, (model_id, mask_id, model_id, mask_id))


# ── Main ──────────────────────────────────────────────────────────────────────

def run_tda(args):
    model_name = args.model
    skip_db    = args.skip_db
    dry_run    = args.dry_run

    log.info("=" * 60)
    log.info("TRIBE Topology Study — TDA Pipeline")
    log.info(f"  Model:    {model_name}")
    log.info(f"  Dry run:  {dry_run}")
    log.info(f"  Skip DB:  {skip_db}")
    log.info(f"  Time:     {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.info("=" * 60)

    # ── Connect and load ──────────────────────────────────────────────────
    log.info("\n  Connecting to database...")
    conn = psycopg2.connect(**DB_CONFIG)
    cur  = conn.cursor()
    log.info("  ✓ Connected")

    model_info = get_model_info(cur, model_name)
    model_id   = model_info['model_id']
    n_layers   = model_info['n_layers']
    mask_id    = get_mask_id(cur, PRIMARY_MASK_NAME)

    log.info(f"  Model ID: {model_id} | Layers: {n_layers} | Mask ID: {mask_id}")

    # ── Load TRIBE vectors ────────────────────────────────────────────────
    log.info("\n  Loading TRIBE oracle vectors...")
    tribe = load_tribe_vectors(cur, mask_id)
    for cond, arr in tribe.items():
        log.info(f"    Condition {cond}: {arr.shape}")

    # ── Load LLaMA vectors ────────────────────────────────────────────────
    log.info(f"\n  Loading LLaMA {model_name} vectors ({n_layers} layers)...")
    llama = load_llama_vectors(cur, model_id)
    log.info(f"  ✓ Loaded {len(llama)} layers")

    if dry_run:
        log.info("\n  DRY RUN — data loaded successfully, no TDA computed")
        cur.close()
        conn.close()
        return

    # ── ANALYSIS 1: TRIBE oracle topology ─────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("  ANALYSIS 1: TRIBE Oracle Topology")
    log.info("=" * 60)

    tribe_diagrams = {}
    run_id_tribe = str(uuid.uuid4())

    for cond in ['A', 'B', 'C']:
        vecs = tribe[cond]
        reduced = reduce_for_ripser(vecs)
        log.info(f"\n  Condition {cond}: {vecs.shape} → reduced to {reduced.shape}")

        dgms = compute_persistence(reduced)
        tribe_diagrams[cond] = dgms

        metrics = diagram_metrics(dgms)
        metrics['intrinsic_dim'] = intrinsic_dimensionality(vecs)

        log.info(f"    Betti: H0={metrics['betti_0']} H1={metrics['betti_1']} H2={metrics['betti_2']}")
        log.info(f"    Max persistence: H0={metrics['max_persistence_h0']:.4f} H1={metrics['max_persistence_h1']:.4f} H2={metrics['max_persistence_h2']:.4f}")
        log.info(f"    Entropy: H0={metrics['entropy_h0']:.4f} H1={metrics['entropy_h1']:.4f}")
        log.info(f"    Intrinsic dim: {metrics['intrinsic_dim']:.1f}")

        if not skip_db:
            insert_topology_metrics(cur, 'tribe', cond, None, None, mask_id,
                                    metrics, len(vecs))
            insert_persistence_diagram(cur, 'tribe', cond, None, None, mask_id,
                                       dgms, run_id_tribe)

    # TRIBE contrasts
    for contrast, (cond_a, cond_b) in [('A_vs_B', ('A','B')),
                                         ('C_vs_B', ('C','B')),
                                         ('A_vs_C', ('A','C'))]:
        vecs_contrast = contrast_vectors(tribe[cond_a], tribe[cond_b])
        reduced = reduce_for_ripser(vecs_contrast)
        dgms = compute_persistence(reduced)
        tribe_diagrams[contrast] = dgms

        metrics = diagram_metrics(dgms)
        metrics['intrinsic_dim'] = intrinsic_dimensionality(vecs_contrast)

        log.info(f"\n  TRIBE contrast {contrast}:")
        log.info(f"    Betti: H0={metrics['betti_0']} H1={metrics['betti_1']} H2={metrics['betti_2']}")
        log.info(f"    Max persistence H1: {metrics['max_persistence_h1']:.4f}")

        if not skip_db:
            insert_topology_metrics(cur, 'tribe', contrast, None, None, mask_id,
                                    metrics, len(tribe[cond_a]))
            insert_persistence_diagram(cur, 'tribe', contrast, None, None, mask_id,
                                       dgms, run_id_tribe)

    if not skip_db:
        conn.commit()
    log.info("\n  ✓ TRIBE oracle topology complete")

    # ── ANALYSIS 2 + 3: LLaMA layer-by-layer + delta ─────────────────────
    log.info("\n" + "=" * 60)
    log.info(f"  ANALYSIS 2+3: {model_name} Layer Profile + Delta")
    log.info("=" * 60)

    run_id_llama    = str(uuid.uuid4())
    layer_diagrams  = {}  # {layer: {condition: dgms}}
    wasserstein_log = []  # for summary table at end

    prev_diagrams = None

    for layer_idx in range(n_layers):
        if layer_idx not in llama:
            continue

        layer_vecs = llama[layer_idx]
        layer_diagrams[layer_idx] = {}

        log.info(f"\n  Layer {layer_idx:3d}/{n_layers-1}")

        # Per-condition topology
        for cond in ['A', 'B', 'C']:
            vecs = layer_vecs.get(cond)
            if vecs is None:
                continue
            reduced = reduce_for_ripser(vecs)
            dgms = compute_persistence(reduced)
            layer_diagrams[layer_idx][cond] = dgms

            metrics = diagram_metrics(dgms)
            metrics['intrinsic_dim'] = intrinsic_dimensionality(vecs)

            if not skip_db:
                insert_topology_metrics(cur, 'llama', cond, layer_idx, model_id,
                                        mask_id, metrics, len(vecs))
                insert_persistence_diagram(cur, 'llama', cond, layer_idx, model_id,
                                           mask_id, dgms, run_id_llama)

        # Contrasts at this layer
        for contrast, (cond_a, cond_b) in [('A_vs_B', ('A','B')),
                                             ('C_vs_B', ('C','B')),
                                             ('A_vs_C', ('A','C'))]:
            if cond_a not in layer_vecs or cond_b not in layer_vecs:
                continue
            vecs_contrast = contrast_vectors(layer_vecs[cond_a], layer_vecs[cond_b])
            reduced = reduce_for_ripser(vecs_contrast)
            dgms = compute_persistence(reduced)
            layer_diagrams[layer_idx][contrast] = dgms

            metrics = diagram_metrics(dgms)
            metrics['intrinsic_dim'] = intrinsic_dimensionality(vecs_contrast)

            if not skip_db:
                insert_topology_metrics(cur, 'llama', contrast, layer_idx, model_id,
                                        mask_id, metrics, len(layer_vecs[cond_a]))
                insert_persistence_diagram(cur, 'llama', contrast, layer_idx, model_id,
                                           mask_id, dgms, run_id_llama)

        # Wasserstein vs TRIBE oracle
        w_A  = wasserstein_distance_per_dim(tribe_diagrams['A_vs_B'],
                                             layer_diagrams[layer_idx].get('A_vs_B', [np.zeros((0,2))]*3))
        w_C  = wasserstein_distance_per_dim(tribe_diagrams['A_vs_B'],
                                             layer_diagrams[layer_idx].get('C_vs_B', [np.zeros((0,2))]*3))
        w_B  = wasserstein_distance_per_dim(tribe_diagrams['A_vs_B'],
                                             layer_diagrams[layer_idx].get('B', [np.zeros((0,2))]*3))
        w_AC = wasserstein_distance_per_dim(layer_diagrams[layer_idx].get('A_vs_B', [np.zeros((0,2))]*3),
                                             layer_diagrams[layer_idx].get('C_vs_B', [np.zeros((0,2))]*3))

        log.info(f"    W(A→oracle): {w_A['total']:.4f}  "
                 f"W(C→oracle): {w_C['total']:.4f}  "
                 f"W(B→oracle): {w_B['total']:.4f}  "
                 f"C<A: {'YES' if w_C['total'] < w_A['total'] else 'no'}")

        wasserstein_log.append({
            'layer': layer_idx,
            'w_A': w_A['total'], 'w_C': w_C['total'], 'w_B': w_B['total'],
            'w_AC': w_AC['total'],
            'c_closer': w_C['total'] < w_A['total']
        })

        if not skip_db:
            insert_layer_comparison(cur, model_id, mask_id, layer_idx,
                                    w_A, w_C, w_B, w_AC)

        # Analysis 3: Delta from previous layer
        if prev_diagrams is not None:
            for cond in ['A', 'B', 'C']:
                if cond in layer_diagrams[layer_idx] and cond in prev_diagrams:
                    delta = wasserstein_distance_per_dim(
                        prev_diagrams[cond],
                        layer_diagrams[layer_idx][cond]
                    )
                    if delta['total'] > 0.5:  # log only notable deltas
                        log.info(f"    ↑ Large topology shift from L{layer_idx-1}→L{layer_idx} "
                                 f"cond {cond}: Δ={delta['total']:.4f}")

        prev_diagrams = layer_diagrams[layer_idx]

        # Commit every 8 layers
        if not skip_db and layer_idx % 8 == 0:
            conn.commit()

    if not skip_db:
        conn.commit()

    # ── ANALYSIS 4: Trajectory topology ──────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("  ANALYSIS 4: Trajectory Topology")
    log.info("  (Shape of path through layer depth per stimulus)")
    log.info("=" * 60)

    # For each stimulus, stack its vectors across all layers → trajectory
    # Then build a point cloud of trajectories per condition
    # Reduce and run Ripser on the trajectory cloud

    cur.execute("""
        SELECT la.layer_index, ts.condition, ts.stimulus_id, la.pca_vector
        FROM llama_activations la
        JOIN tribe_stimuli ts ON la.stimulus_id = ts.stimulus_id
        WHERE la.model_id = %s
        ORDER BY ts.stimulus_id, la.layer_index
    """, (model_id,))
    traj_rows = cur.fetchall()

    from collections import defaultdict
    traj_by_stim = defaultdict(lambda: {'condition': None, 'layers': {}})
    for layer_idx, condition, stim_id, vec in traj_rows:
        traj_by_stim[stim_id]['condition'] = condition
        if isinstance(vec, str):
            vec = [float(x) for x in vec.strip('[]').split(',')]
        traj_by_stim[stim_id]['layers'][layer_idx] = np.array(vec, dtype=np.float32)

    # Build trajectory vectors: flatten all layers for each stimulus
    traj_by_cond = defaultdict(list)
    for stim_id, data in traj_by_stim.items():
        if len(data['layers']) == n_layers:
            traj_vec = np.concatenate([data['layers'][i] for i in range(n_layers)])
            traj_by_cond[data['condition']].append(traj_vec)

    run_id_traj = str(uuid.uuid4())
    for cond in ['A', 'B', 'C']:
        if cond not in traj_by_cond:
            continue
        traj_matrix = np.stack(traj_by_cond[cond])
        log.info(f"\n  Trajectory cloud condition {cond}: {traj_matrix.shape}")

        reduced = reduce_for_ripser(traj_matrix)
        dgms = compute_persistence(reduced)
        metrics = diagram_metrics(dgms)
        metrics['intrinsic_dim'] = intrinsic_dimensionality(traj_matrix)

        log.info(f"    Betti: H0={metrics['betti_0']} H1={metrics['betti_1']} H2={metrics['betti_2']}")
        log.info(f"    Max H1 persistence: {metrics['max_persistence_h1']:.4f}")

        if not skip_db:
            insert_topology_metrics(cur, 'llama', f'trajectory_{cond}',
                                    None, model_id, mask_id,
                                    metrics, len(traj_by_cond[cond]))
            insert_persistence_diagram(cur, 'llama', f'trajectory_{cond}',
                                       None, model_id, mask_id,
                                       dgms, run_id_traj)

    if not skip_db:
        conn.commit()

    # ── ANALYSIS 5: Cross-layer composite ─────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("  ANALYSIS 5: Cross-Layer Composite")
    log.info("  (Stack early + middle + late layers — is shape in the composite?)")
    log.info("=" * 60)

    # Define composite groups
    third = n_layers // 3
    composites = {
        'early':  list(range(0, third)),
        'middle': list(range(third, 2*third)),
        'late':   list(range(2*third, n_layers)),
        'full':   list(range(n_layers)),
    }

    run_id_comp = str(uuid.uuid4())
    for comp_name, layer_list in composites.items():
        log.info(f"\n  Composite '{comp_name}' (layers {layer_list[0]}-{layer_list[-1]}):")
        for cond in ['A', 'B', 'C']:
            cond_vecs = []
            for layer_idx in layer_list:
                if layer_idx in llama and cond in llama[layer_idx]:
                    cond_vecs.append(llama[layer_idx][cond])
            if not cond_vecs:
                continue

            # Stack: mean across layers for each stimulus
            stacked = np.mean(np.stack(cond_vecs, axis=0), axis=0)
            reduced = reduce_for_ripser(stacked)
            dgms = compute_persistence(reduced)
            metrics = diagram_metrics(dgms)
            metrics['intrinsic_dim'] = intrinsic_dimensionality(stacked)

            # Wasserstein vs oracle
            w = wasserstein_distance_per_dim(tribe_diagrams.get('A_vs_B', [np.zeros((0,2))]*3), dgms)

            log.info(f"    Cond {cond}: Betti H0={metrics['betti_0']} H1={metrics['betti_1']} "
                     f"H2={metrics['betti_2']} | W→oracle={w['total']:.4f}")

            if not skip_db:
                insert_topology_metrics(cur, 'llama', f'composite_{comp_name}_{cond}',
                                        None, model_id, mask_id,
                                        metrics, len(stacked))

    if not skip_db:
        conn.commit()

    # ── Update ranks ──────────────────────────────────────────────────────
    if not skip_db:
        log.info("\n  Updating layer ranks...")
        update_layer_ranks(cur, model_id, mask_id)
        conn.commit()

    # ── Summary ───────────────────────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("  SUMMARY — Wasserstein Distance Profile")
    log.info("=" * 60)
    log.info(f"\n  {'Layer':<8} {'W(A→oracle)':<14} {'W(C→oracle)':<14} {'W(B→oracle)':<14} {'C<A':<6}")
    log.info(f"  {'-'*56}")

    best_A = min(wasserstein_log, key=lambda x: x['w_A'])
    best_C = min(wasserstein_log, key=lambda x: x['w_C'])
    amplified = [r for r in wasserstein_log if r['c_closer']]

    for r in wasserstein_log:
        marker = " ← best A" if r['layer'] == best_A['layer'] else ""
        marker += " ← best C" if r['layer'] == best_C['layer'] else ""
        log.info(f"  L{r['layer']:<6} {r['w_A']:<14.4f} {r['w_C']:<14.4f} {r['w_B']:<14.4f} "
                 f"{'YES' if r['c_closer'] else 'no':<6}{marker}")

    log.info(f"\n  Best layer for A→oracle: L{best_A['layer']} (W={best_A['w_A']:.4f})")
    log.info(f"  Best layer for C→oracle: L{best_C['layer']} (W={best_C['w_C']:.4f})")
    log.info(f"  Introspective amplification: {len(amplified)}/{n_layers} layers "
             f"({100*len(amplified)/n_layers:.0f}%)")

    log.info("\n" + "=" * 60)
    log.info("  TDA COMPLETE")
    log.info(f"  Next: python3 visualize_tda.py --model {model_name}")
    log.info("=" * 60)

    cur.close()
    conn.close()


def main():
    parser = argparse.ArgumentParser(description="TRIBE Topology Study — TDA Pipeline")
    parser.add_argument("--model", required=True,
                        help="Model name as in model_registry (e.g. llama-3-8b)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Load data and verify setup without running TDA")
    parser.add_argument("--skip-db", action="store_true",
                        help="Run TDA and print results but do not write to DB")
    args = parser.parse_args()
    run_tda(args)


if __name__ == "__main__":
    main()