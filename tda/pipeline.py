#!/usr/bin/env python3
"""
tda/pipeline.py
Core TDA pipeline for self_reference_geometry.

All analysis scripts import from this module. No analysis logic lives
outside this file — this is the single source of truth for every
computational step between raw activations and Wasserstein distances.

Computational chain:
  1. load_tribe_vectors()       — raw TRIBE DMN predictions from DB
  2. build_oracle()             — A_vs_B contrast cloud + persistence diagram
  3. load_model_vectors()       — per-layer model activations from DB
  4. contrast_vectors()         — X_vs_B contrast: subtract B mean from X
  5. reduce_for_ripser()        — PCA to RIPSER_DIM dimensions
  6. compute_persistence()      — Ripser → persistence diagrams (H0, H1, H2)
  7. wasserstein_to_oracle()    — W distance: diagram vs oracle, summed H0+H1+H2
  8. diagram_metrics()          — Betti numbers, entropy, persistence stats

Constants (match original study exactly):
  RIPSER_DIM      = 10    secondary PCA before Ripser
  MAX_H_DIM       = 2     homology through H2
  TRIBE_VOXELS    = 616   Andrews-Hanna core DMN vertices (mPFC + PCC)
  SIG_THRESHOLD   = 0.1   fraction of max persistence for Betti counting
"""

import logging
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import psycopg2
import psycopg2.extras
from collections import defaultdict
from ripser import ripser
from persim import wasserstein
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")
log = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

RIPSER_DIM     = 10    # dimensions for Ripser input after secondary PCA
MAX_H_DIM      = 2     # maximum homology dimension (H0, H1, H2)
TRIBE_VOXELS   = 616   # Andrews-Hanna core DMN vertices (mPFC + PCC, bilateral)
SIG_THRESHOLD  = 0.1   # persistence significance threshold for Betti counting

# Replace the DB_CONFIG block with:
import os
from pathlib import Path

# Load DB config from environment or local config file
# Copy db_config_template.py to db_config.py and fill in your credentials
try:
    from tda.db_config import DB_CONFIG
except ImportError:
    DB_CONFIG = {
        'host': os.getenv('DB_HOST', 'localhost'),
        'port': int(os.getenv('DB_PORT', 5432)),
        'dbname': os.getenv('DB_NAME', 'self_reference_geometry'),
        'user': os.getenv('DB_USER', ''),
        'password': os.getenv('DB_PASSWORD', ''),
    }

# ── Database helpers ──────────────────────────────────────────────────────────

def get_connection():
    """Return a psycopg2 connection using DB_CONFIG."""
    return psycopg2.connect(**DB_CONFIG)


def _parse_vector(s) -> np.ndarray:
    """
    Parse a pgvector string '[x,y,z,...]' or list to float32 ndarray.
    Handles both string format returned by pgvector and native Python lists.
    """
    if isinstance(s, (list, np.ndarray)):
        return np.array(s, dtype=np.float32)
    return np.array([float(x) for x in s.strip('[]').split(',')], dtype=np.float32)


def get_model_info(cur, model_name: str) -> dict:
    """
    Fetch model metadata from model_registry.
    Returns dict with model_id, n_layers, residual_dim, pca_dim.
    """
    cur.execute("""
        SELECT model_id, n_layers, residual_dim, pca_dim
        FROM model_registry
        WHERE model_name = %s
    """, (model_name,))
    row = cur.fetchone()
    if row is None:
        raise ValueError(f"Model '{model_name}' not found in model_registry")
    return {
        "model_id":    row["model_id"],
        "n_layers":    row["n_layers"],
        "residual_dim": row["residual_dim"],
        "pca_dim":     row["pca_dim"],
    }


def get_primary_mask_id(cur) -> int:
    """Return mask_id for the primary (Andrews-Hanna core) mask."""
    cur.execute("SELECT mask_id FROM mask_registry WHERE is_primary = TRUE LIMIT 1")
    row = cur.fetchone()
    if row is None:
        raise ValueError("No primary mask found in mask_registry")
    return row["mask_id"]


# ── Step 1: Load TRIBE vectors ────────────────────────────────────────────────

def load_tribe_vectors(cur, mask_id: int,
                       conditions: Optional[List[str]] = None) -> Dict[str, np.ndarray]:
    """
    Load TRIBE predicted DMN activation vectors from DB.

    Returns:
        dict mapping condition → ndarray of shape (n_stimuli, TRIBE_VOXELS)

    Strips zero-padding: only the first TRIBE_VOXELS dimensions are real DMN
    vertices. Padding beyond that is an artifact of pgvector storage.

    Args:
        cur:        DB cursor (RealDictCursor)
        mask_id:    mask_registry mask_id (use get_primary_mask_id())
        conditions: list of condition codes to load, default ['A','B','C']
    """
    if conditions is None:
        conditions = ['A', 'B', 'C']

    cur.execute("""
        SELECT ts.condition, ta.masked_vector::text
        FROM tribe_activations ta
        JOIN tribe_stimuli ts ON ta.stimulus_id = ts.stimulus_id
        WHERE ta.mask_id = %s AND ts.condition = ANY(%s)
        ORDER BY ts.condition, ts.stimulus_id
    """, (mask_id, conditions))

    data = defaultdict(list)
    for row in cur.fetchall():
        vec = _parse_vector(row["masked_vector"])[:TRIBE_VOXELS]
        data[row["condition"]].append(vec)

    result = {}
    for cond, vecs in data.items():
        result[cond] = np.stack(vecs)
        log.debug(f"  TRIBE {cond}: {result[cond].shape}")

    return result


# ── Step 2: Build oracle ──────────────────────────────────────────────────────

def build_oracle(tribe_vecs: Dict[str, np.ndarray]) -> Tuple[np.ndarray, List]:
    """
    Construct the A_vs_B contrast oracle from TRIBE vectors.

    Methodology:
        oracle_cloud = contrast_vectors(tribe['A'], tribe['B'])
        oracle_diagram = compute_persistence(reduce_for_ripser(oracle_cloud))

    The oracle is the topological shape of human self-referential DMN activation
    ABOVE the objective content baseline. All model W distances are measured
    against this diagram.

    Note: This is the corrected methodology (v2). The v1 approach in run_tda_de.py
    used raw oracle A without B-subtraction — that is inconsistent with how
    model contrasts are computed and has been superseded by this approach.

    Returns:
        oracle_cloud:   ndarray (n_stimuli, TRIBE_VOXELS) — the contrast vectors
        oracle_diagram: list of persistence diagrams [H0, H1, H2]
    """
    if 'A' not in tribe_vecs or 'B' not in tribe_vecs:
        raise ValueError("TRIBE vectors must include conditions A and B to build oracle")

    oracle_cloud   = contrast_vectors(tribe_vecs['A'], tribe_vecs['B'])
    oracle_diagram = compute_persistence(reduce_for_ripser(oracle_cloud))

    log.info(f"Oracle built: A_vs_B contrast cloud {oracle_cloud.shape}")
    log.debug(f"  H0 features: {len(oracle_diagram[0])}  "
              f"H1: {len(oracle_diagram[1])}  H2: {len(oracle_diagram[2])}")

    return oracle_cloud, oracle_diagram


# ── Step 3: Load model vectors ────────────────────────────────────────────────

def load_model_vectors(cur, model_id: int,
                       conditions: Optional[List[str]] = None) -> Dict[int, Dict[str, np.ndarray]]:
    """
    Load per-layer model residual stream activations (PCA-reduced) from DB.

    Returns:
        dict mapping layer_index → {condition → ndarray (n_stimuli, pca_dim)}

    Args:
        cur:        DB cursor (RealDictCursor)
        model_id:   model_registry model_id
        conditions: conditions to load, default all present in DB
    """
    if conditions:
        cur.execute("""
            SELECT la.layer_index, ts.condition, la.pca_vector::text
            FROM llama_activations la
            JOIN tribe_stimuli ts ON la.stimulus_id = ts.stimulus_id
            WHERE la.model_id = %s AND ts.condition = ANY(%s)
            ORDER BY la.layer_index, ts.condition, ts.stimulus_id
        """, (model_id, conditions))
    else:
        cur.execute("""
            SELECT la.layer_index, ts.condition, la.pca_vector::text
            FROM llama_activations la
            JOIN tribe_stimuli ts ON la.stimulus_id = ts.stimulus_id
            WHERE la.model_id = %s
            ORDER BY la.layer_index, ts.condition, ts.stimulus_id
        """, (model_id,))

    raw = defaultdict(lambda: defaultdict(list))
    for row in cur.fetchall():
        vec = _parse_vector(row["pca_vector"])
        raw[row["layer_index"]][row["condition"]].append(vec)

    result = {}
    for layer_idx in sorted(raw.keys()):
        result[layer_idx] = {
            cond: np.stack(vecs)
            for cond, vecs in raw[layer_idx].items()
        }

    log.info(f"Loaded {len(result)} layers, "
             f"conditions: {sorted(set(c for ld in result.values() for c in ld))}")
    return result


# ── Step 4: Contrast vectors ──────────────────────────────────────────────────

def contrast_vectors(vecs_x: np.ndarray, vecs_b: np.ndarray) -> np.ndarray:
    """
    Compute X_vs_B contrast: subtract mean of B from each vector in X.

    Formula:
        mean_B = mean(vecs_b, axis=0)          shape: (dim,)
        contrast[i] = vecs_x[i] - mean_B       shape: (n_stimuli, dim)

    This removes generic language processing variance shared across conditions
    and isolates the condition-specific signal above the objective baseline.
    Applied consistently to both oracle (tribe A_vs_B) and model contrasts,
    so the oracle and model comparisons are methodologically symmetric.

    Args:
        vecs_x: condition X vectors, shape (n_stimuli_x, dim)
        vecs_b: condition B vectors, shape (n_stimuli_b, dim)
                n_stimuli_b need not equal n_stimuli_x

    Returns:
        contrast cloud, shape (n_stimuli_x, dim)
    """
    mean_b = np.mean(vecs_b, axis=0, keepdims=True)
    return vecs_x - mean_b


# ── Step 5: Reduce for Ripser ─────────────────────────────────────────────────

def reduce_for_ripser(vectors: np.ndarray,
                      n_components: int = RIPSER_DIM) -> np.ndarray:
    """
    PCA-reduce a point cloud to n_components for Ripser input.

    n_components is capped at min(n_samples-1, n_features, n_components)
    to avoid PCA errors on small or low-dimensional inputs.

    All directional and ordinal findings in the paper are stable across
    PCA reductions of 5, 10, 15, 20, and 30 dimensions (see Section 2.6).
    Absolute Wasserstein magnitudes are dimensionality-sensitive.

    Args:
        vectors:      point cloud, shape (n_points, n_dims)
        n_components: target dimensions, default RIPSER_DIM=10

    Returns:
        reduced array, shape (n_points, n_components_actual)
    """
    n_samples, n_features = vectors.shape
    n_comp = min(n_components, n_samples - 1, n_features)
    if n_comp < 2:
        log.warning(f"reduce_for_ripser: only {n_comp} components possible, "
                    f"returning as-is")
        return vectors.astype(np.float32)

    pca = PCA(n_components=n_comp)
    reduced = pca.fit_transform(vectors).astype(np.float32)

    explained = np.sum(pca.explained_variance_ratio_)
    log.debug(f"  PCA {vectors.shape} → {reduced.shape} "
              f"({100*explained:.1f}% variance explained)")

    return reduced


# ── Step 6: Compute persistence ───────────────────────────────────────────────

def compute_persistence(vectors: np.ndarray) -> List[np.ndarray]:
    """
    Run Ripser on a point cloud and return persistence diagrams.

    Input should already be reduced via reduce_for_ripser().
    Computes homology through MAX_H_DIM=2 (H0, H1, H2).

    Args:
        vectors: reduced point cloud, shape (n_points, n_dims)

    Returns:
        list of 3 arrays: [H0_diagram, H1_diagram, H2_diagram]
        each array has shape (n_features, 2) with columns [birth, death]
    """
    result = ripser(vectors, maxdim=MAX_H_DIM)
    return result['dgms']


# ── Step 7: Wasserstein distance to oracle ────────────────────────────────────

def wasserstein_to_oracle(diagram: List[np.ndarray],
                           oracle_diagram: List[np.ndarray]) -> float:
    """
    Compute total Wasserstein distance between a persistence diagram and
    the oracle diagram, summed across H0 + H1 + H2.

    Formula:
        W_total = W(diagram[0], oracle[0])   # H0
                + W(diagram[1], oracle[1])   # H1
                + W(diagram[2], oracle[2])   # H2

    Uses persim.wasserstein with default p=1 (L1 transport cost).
    Infinite persistence bars in H0 are handled by persim automatically.

    Args:
        diagram:        persistence diagram from compute_persistence()
        oracle_diagram: oracle persistence diagram from build_oracle()

    Returns:
        scalar float — total W distance (smaller = more oracle-proximate)
    """
    total = 0.0
    for dim in range(MAX_H_DIM + 1):
        try:
            total += float(wasserstein(diagram[dim], oracle_diagram[dim]))
        except Exception as e:
            log.debug(f"  W distance H{dim} failed: {e}, contributing 0")
    return total


def wasserstein_per_dim(diagram: List[np.ndarray],
                         oracle_diagram: List[np.ndarray]) -> dict:
    """
    Compute Wasserstein distance per homology dimension.

    Returns dict with keys: 'total', 'h0', 'h1', 'h2'
    Use this when per-dimension breakdown is needed for DB storage or
    detailed analysis. wasserstein_to_oracle() returns only the total.
    """
    distances = {}
    total = 0.0
    for dim, name in enumerate(['h0', 'h1', 'h2']):
        try:
            d = float(wasserstein(diagram[dim], oracle_diagram[dim]))
        except Exception:
            d = 0.0
        distances[name] = d
        total += d
    distances['total'] = total
    return distances


# ── Step 8: Diagram metrics ───────────────────────────────────────────────────

def diagram_metrics(diagrams: List[np.ndarray],
                    sig_threshold: float = SIG_THRESHOLD) -> dict:
    """
    Compute summary statistics from persistence diagrams.

    Metrics per homology dimension (h0, h1, h2):
        betti_N:              count of features with persistence > sig_threshold
                              fraction of max persistence in that dimension
        entropy_hN:           persistence entropy = -sum(p * log(p))
                              where p = persistence / total_persistence
        max_persistence_hN:   maximum finite persistence value
        mean_persistence_hN:  mean finite persistence value
        n_points_hN:          count of finite persistence features

    Infinite death values (H0 always has one) are excluded from all metrics.

    Args:
        diagrams:      list of arrays from compute_persistence()
        sig_threshold: fraction of max persistence for significance (default 0.1)

    Returns:
        flat dict suitable for DB insertion or DataFrame construction
    """
    metrics = {}

    for dim, name in enumerate(['h0', 'h1', 'h2']):
        if dim >= len(diagrams) or diagrams[dim] is None or len(diagrams[dim]) == 0:
            metrics[f'betti_{dim}']              = 0
            metrics[f'entropy_{name}']           = 0.0
            metrics[f'max_persistence_{name}']   = 0.0
            metrics[f'mean_persistence_{name}']  = 0.0
            metrics[f'n_points_{name}']          = 0
            continue

        dgm = diagrams[dim]
        finite = dgm[np.isfinite(dgm[:, 1])]

        if len(finite) == 0:
            metrics[f'betti_{dim}']              = 0
            metrics[f'entropy_{name}']           = 0.0
            metrics[f'max_persistence_{name}']   = 0.0
            metrics[f'mean_persistence_{name}']  = 0.0
            metrics[f'n_points_{name}']          = 0
            continue

        persistence = finite[:, 1] - finite[:, 0]
        max_p       = float(np.max(persistence))
        mean_p      = float(np.mean(persistence))

        # Betti: features with persistence above significance threshold
        if max_p > 0:
            sig_mask = persistence > (sig_threshold * max_p)
        else:
            sig_mask = persistence > 0
        betti = int(np.sum(sig_mask))

        # Persistence entropy
        total_p = np.sum(persistence)
        if total_p > 0:
            p_norm   = persistence / total_p
            p_norm   = p_norm[p_norm > 0]
            entropy  = float(-np.sum(p_norm * np.log(p_norm)))
        else:
            entropy = 0.0

        metrics[f'betti_{dim}']              = betti
        metrics[f'entropy_{name}']           = entropy
        metrics[f'max_persistence_{name}']   = max_p
        metrics[f'mean_persistence_{name}']  = mean_p
        metrics[f'n_points_{name}']          = len(finite)

    return metrics


# ── Convenience: full layer profile ──────────────────────────────────────────

def compute_layer_profile(layer_vecs: Dict[int, Dict[str, np.ndarray]],
                           oracle_diagram: List[np.ndarray],
                           conditions: List[str],
                           use_contrast: bool = True) -> Dict[int, Dict[str, float]]:
    """
    Compute W(X_vs_B → oracle) at every layer for a list of conditions.

    This is the primary analysis loop used by all analysis scripts.
    Returns a nested dict: results[layer_index][condition] = W_distance

    Args:
        layer_vecs:     output of load_model_vectors()
        oracle_diagram: output of build_oracle()[1]
        conditions:     list of condition codes to process (must include 'B'
                        if use_contrast=True)
        use_contrast:   if True (default), compute X_vs_B contrast before
                        Ripser. If False, run Ripser on raw condition vectors.
                        Always use True for consistency with oracle construction.

    Returns:
        dict: results[layer_idx][cond] = float W distance
    """
    results = {}

    for layer_idx in sorted(layer_vecs.keys()):
        conds = layer_vecs[layer_idx]

        if use_contrast and 'B' not in conds:
            log.debug(f"  L{layer_idx}: condition B missing, skipping")
            continue

        results[layer_idx] = {}
        b_vecs = conds.get('B')

        for cond in conditions:
            if cond == 'B' and use_contrast:
                continue  # B is baseline, not measured against oracle directly
            if cond not in conds:
                continue

            x_vecs = conds[cond]

            if use_contrast and b_vecs is not None:
                cloud = contrast_vectors(x_vecs, b_vecs)
            else:
                cloud = x_vecs

            reduced = reduce_for_ripser(cloud)
            diagram = compute_persistence(reduced)
            w       = wasserstein_to_oracle(diagram, oracle_diagram)

            results[layer_idx][cond] = w

        if layer_idx % 10 == 0:
            vals = "  ".join(
                f"{cond}={results[layer_idx].get(cond, 0):.2f}"
                for cond in conditions if cond != 'B'
            )
            log.info(f"  L{layer_idx:03d}  {vals}")

    return results


# ── Convenience: oracle proximity layer ──────────────────────────────────────

def find_oracle_proximity_layer(profile: Dict[int, Dict[str, float]],
                                 condition: str = 'A') -> int:
    """
    Find the layer at which W(condition → oracle) is minimized.

    By definition this is the oracle-proximity layer when condition='A',
    since the oracle is constructed from condition A stimuli. This layer
    serves as the reference point for all scaling law analyses.

    Args:
        profile:   output of compute_layer_profile()
        condition: condition code to minimize, default 'A'

    Returns:
        layer_index of minimum W distance
    """
    min_w     = float('inf')
    min_layer = -1

    for layer_idx, cond_vals in profile.items():
        if condition in cond_vals and cond_vals[condition] < min_w:
            min_w     = cond_vals[condition]
            min_layer = layer_idx

    log.info(f"Oracle proximity layer (min W({condition}→oracle)): "
             f"L{min_layer} (W={min_w:.3f})")
    return min_layer


# ── Convenience: introspective amplification ──────────────────────────────────

def introspective_amplification(profile: Dict[int, Dict[str, float]]) -> dict:
    """
    Compute introspective amplification statistics across all layers.

    Introspective amplification: W(C→oracle) < W(A→oracle) at a given layer,
    meaning model self-reference geometry is closer to oracle than human
    self-reference geometry.

    Returns dict with:
        n_amplified:    count of layers where C < A
        n_total:        total layers with both A and C values
        pct_amplified:  percentage
        mean_gap:       mean (W_A - W_C) across all layers (positive = amplified)
        gap_by_layer:   dict layer_idx → (W_A - W_C)
    """
    gaps         = {}
    n_amplified  = 0
    n_total      = 0

    for layer_idx, cond_vals in profile.items():
        if 'A' in cond_vals and 'C' in cond_vals:
            gap = cond_vals['A'] - cond_vals['C']
            gaps[layer_idx] = gap
            n_total += 1
            if gap > 0:
                n_amplified += 1

    pct       = 100 * n_amplified / n_total if n_total > 0 else 0.0
    mean_gap  = float(np.mean(list(gaps.values()))) if gaps else 0.0

    log.info(f"Introspective amplification: {n_amplified}/{n_total} layers "
             f"({pct:.1f}%) | mean A-C gap: {mean_gap:.3f}")

    return {
        "n_amplified":  n_amplified,
        "n_total":      n_total,
        "pct_amplified": pct,
        "mean_gap":     mean_gap,
        "gap_by_layer": gaps,
    }