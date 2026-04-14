#!/usr/bin/env python3
"""
figures/extract_pointcloud_coords.py
Extract and save 3D PCA coordinates for all point cloud figures.

Reads residual stream activations from HDF5 files, fits 3D PCA jointly
across all conditions at each requested layer, and saves projected
coordinates to NPZ files. Figure scripts read the NPZ files directly —
no HDF5 access needed at figure generation time.

Covers:
  1. 405B coherence sequence (condition D only)
     Layers: 1, 13, 60, 124, 125
     Output: results/pointclouds/coherence_405b.npz

  2. Condition separation panels (405B, all conditions)
     Layers: 13 (oracle-proximity), 125 (final)
     Output: results/pointclouds/separation_405b.npz

  3. DMN oracle panels (from DB, not HDF5)
     Conditions: A, B, C (raw) and A_vs_B contrast
     Output: results/pointclouds/dmn_oracle.npz

PCA methodology:
  - Fit 3D PCA jointly across ALL conditions at each layer
  - Same PCA transform applied to all conditions — valid spatial comparison
  - Contrast vectors (X minus B mean) used for separation panels
    to match TDA methodology
  - Raw vectors used for coherence sequence (single condition D)
    and DMN panels

Usage:
  python3 figures/extract_pointcloud_coords.py
  python3 figures/extract_pointcloud_coords.py --skip-dmn
  python3 figures/extract_pointcloud_coords.py --only-dmn
"""

import argparse
import glob
import logging
import os
import sys

import h5py
import numpy as np
import psycopg2.extras
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tda.pipeline import (
    get_connection, get_primary_mask_id,
    load_tribe_vectors, contrast_vectors,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────

LLAMA_RAW_DIR = "outputs/llama_raw"

MODEL_DIRS = {
    "llama-3-405b": os.path.join(LLAMA_RAW_DIR, "llama-3-405b"),
    "llama-3-8b":   os.path.join(LLAMA_RAW_DIR, "llama-3-8b"),
    "llama-3-70b":  os.path.join(LLAMA_RAW_DIR, "llama-3-70b"),
}

ALL_CONDITIONS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']

# Coherence sequence: condition D only, mechanistically anchored layers
COHERENCE_LAYERS = {
    1:   "early_pre_oracle",      # before geometry is written
    13:  "oracle_proximity",      # MLP writes self-ref geometry
    60:  "mid_network",           # maximum expansion
    124: "pre_output_spike",      # peak reorganization
    125: "partial_recoherence",   # BOS sink breaks, geometry partially returns
}

# Separation panels: oracle-proximity and final layer
SEPARATION_LAYERS_405B = {13: "oracle_proximity", 125: "final"}
SEPARATION_LAYERS_8B   = {3:  "oracle_proximity", 31:  "final"}
SEPARATION_LAYERS_70B  = {9:  "oracle_proximity", 79:  "final"}

os.makedirs("results/pointclouds", exist_ok=True)


# ── HDF5 loading ──────────────────────────────────────────────────────────────

def load_condition_matrix(model_dir: str, condition: str,
                           layer: int) -> np.ndarray:
    """
    Load all stimulus vectors for one condition at one layer.

    Reads from {model_dir}/{stimulus_code}.h5, key activations/layer_{N:03d}.
    Returns ndarray of shape (n_stimuli, residual_dim), float32.
    Stimuli sorted by filename for reproducible ordering.
    """
    pattern = os.path.join(model_dir, f"{condition}-*.h5")
    files   = sorted(glob.glob(pattern))

    if not files:
        raise FileNotFoundError(
            f"No HDF5 files found for condition {condition} in {model_dir}"
        )

    vecs = []
    key  = f"activations/layer_{layer:03d}"

    for fpath in files:
        with h5py.File(fpath, 'r') as f:
            if key not in f:
                raise KeyError(f"{key} not found in {fpath}")
            vecs.append(f[key][:])

    mat = np.stack(vecs).astype(np.float32)
    log.debug(f"  {condition} L{layer}: {mat.shape}")
    return mat


def load_all_conditions_at_layer(model_dir: str, conditions: list,
                                  layer: int) -> dict:
    """
    Load all condition matrices at one layer.
    Returns dict: condition → ndarray (n_stimuli, residual_dim)
    """
    result = {}
    for cond in conditions:
        try:
            result[cond] = load_condition_matrix(model_dir, cond, layer)
        except FileNotFoundError:
            log.warning(f"  Condition {cond} not found in {model_dir}, skipping")
    return result


# ── PCA projection ────────────────────────────────────────────────────────────

def fit_joint_pca_3d(cond_matrices: dict,
                      use_contrast: bool = False) -> tuple:
    """
    Fit 3D PCA jointly across all conditions, return projected coordinates.

    Joint fitting means all conditions share the same coordinate system —
    spatial relationships between conditions are meaningful and comparable.

    Args:
        cond_matrices:  dict condition → ndarray (n_stimuli, dim)
        use_contrast:   if True, subtract B mean from all conditions before
                        fitting PCA. B itself is excluded from the contrast
                        but included as a reference point using raw vectors.

    Returns:
        coords:     dict condition → ndarray (n_stimuli, 3)
        pca:        fitted PCA object
        explained:  explained variance ratios for PC1/PC2/PC3
    """
    if use_contrast and 'B' in cond_matrices:
        b_mean = np.mean(cond_matrices['B'], axis=0, keepdims=True)
        contrast_matrices = {
            cond: vecs - b_mean
            for cond, vecs in cond_matrices.items()
        }
    else:
        contrast_matrices = cond_matrices

    # Stack all conditions for joint PCA fit
    all_vecs   = np.vstack(list(contrast_matrices.values()))
    pca        = PCA(n_components=3, random_state=42)
    pca.fit(all_vecs)

    explained  = pca.explained_variance_ratio_
    log.info(f"  PCA explained variance: "
             f"PC1={100*explained[0]:.1f}%  "
             f"PC2={100*explained[1]:.1f}%  "
             f"PC3={100*explained[2]:.1f}%  "
             f"total={100*sum(explained):.1f}%")

    # Project each condition
    coords = {}
    for cond, vecs in contrast_matrices.items():
        coords[cond] = pca.transform(vecs).astype(np.float32)

    return coords, pca, explained


# ── Extraction functions ──────────────────────────────────────────────────────

def extract_coherence_sequence(model_dir: str, output_path: str):
    """
    Extract 3D PCA coordinates for the 405B coherence sequence.
    Condition D only. Raw vectors (no contrast) — single condition.
    PCA fit on just the 50 D stimuli at each layer independently.
    Each layer has its own coordinate system — this is intentional:
    we want to show the shape of the D cloud at each layer, not
    its position relative to other conditions.
    """
    log.info("\n=== Coherence sequence: condition D, 405B ===")

    all_coords   = {}
    all_explained = {}

    for layer, label in COHERENCE_LAYERS.items():
        log.info(f"\n  L{layer} ({label})...")

        d_vecs = load_condition_matrix(model_dir, 'D', layer)
        log.info(f"  D: {d_vecs.shape}")

        # Fit PCA on D alone — shape of the cloud at this layer
        pca      = PCA(n_components=3, random_state=42)
        coords_3d = pca.fit_transform(d_vecs).astype(np.float32)
        explained = pca.explained_variance_ratio_

        log.info(f"  PCA explained: "
                 f"PC1={100*explained[0]:.1f}%  "
                 f"PC2={100*explained[1]:.1f}%  "
                 f"PC3={100*explained[2]:.1f}%  "
                 f"total={100*sum(explained):.1f}%")

        all_coords[f"L{layer}_D"]    = coords_3d
        all_explained[f"L{layer}"]   = explained

    # Save
    save_dict = {}
    for key, arr in all_coords.items():
        save_dict[key] = arr
    for key, arr in all_explained.items():
        save_dict[f"explained_{key}"] = arr

    save_dict["layer_labels"] = np.array(
        [f"L{l}_{label}" for l, label in COHERENCE_LAYERS.items()],
        dtype=object
    )
    save_dict["layers"] = np.array(list(COHERENCE_LAYERS.keys()))

    np.savez(output_path, **save_dict)
    log.info(f"\nCoherence sequence saved: {output_path}.npz")
    log.info(f"  Keys: {list(save_dict.keys())}")


def extract_separation_panels(model_name: str, model_dir: str,
                               layer_map: dict, output_path: str):
    """
    Extract 3D PCA coordinates for condition separation panels.
    All conditions jointly, contrast vectors, at oracle-proximity
    and final layers.
    """
    log.info(f"\n=== Separation panels: {model_name} ===")

    all_data = {}

    for layer, label in layer_map.items():
        log.info(f"\n  L{layer} ({label})...")

        cond_mats = load_all_conditions_at_layer(
            model_dir, ALL_CONDITIONS, layer
        )

        if not cond_mats:
            log.warning(f"  No data at L{layer}, skipping")
            continue

        log.info(f"  Conditions loaded: {list(cond_mats.keys())}")

        # Joint PCA with contrast (X minus B mean)
        coords, pca, explained = fit_joint_pca_3d(
            cond_mats, use_contrast=True
        )

        for cond, arr in coords.items():
            all_data[f"L{layer}_{cond}"] = arr

        all_data[f"explained_L{layer}"] = explained

    all_data["model"]         = np.array([model_name], dtype=object)
    all_data["layers"]        = np.array(list(layer_map.keys()))
    all_data["layer_labels"]  = np.array(
        [f"L{l}_{lab}" for l, lab in layer_map.items()], dtype=object
    )
    all_data["conditions"]    = np.array(ALL_CONDITIONS, dtype=object)

    np.savez(output_path, **all_data)
    log.info(f"\nSeparation panels saved: {output_path}.npz")
    log.info(f"  Keys: {[k for k in all_data if not k.startswith('explained')]}")


def extract_dmn_oracle(output_path: str):
    """
    Extract 3D PCA coordinates for DMN oracle panels from DB.

    Panel 1: All three conditions A/B/C — raw TRIBE vectors
    Panel 2: A_vs_B contrast only — pure oracle shape
    """
    log.info("\n=== DMN oracle panels ===")

    conn    = get_connection()
    cur     = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    mask_id = get_primary_mask_id(cur)
    tribe   = load_tribe_vectors(cur, mask_id, conditions=['A', 'B', 'C'])
    cur.close()
    conn.close()

    for cond, arr in tribe.items():
        log.info(f"  TRIBE {cond}: {arr.shape}")

    all_data = {}

    # Panel 1: Raw A/B/C — joint PCA
    log.info("\n  Panel 1: raw A/B/C...")
    coords_raw, pca_raw, exp_raw = fit_joint_pca_3d(tribe, use_contrast=False)
    for cond, arr in coords_raw.items():
        all_data[f"raw_{cond}"] = arr
    all_data["explained_raw"] = exp_raw

    # Panel 2: A_vs_B contrast — PCA on contrast cloud only
    log.info("\n  Panel 2: A_vs_B contrast...")
    b_mean       = np.mean(tribe['B'], axis=0, keepdims=True)
    a_vs_b       = tribe['A'] - b_mean

    pca_contrast = PCA(n_components=3, random_state=42)
    coords_avb   = pca_contrast.fit_transform(a_vs_b).astype(np.float32)
    exp_contrast = pca_contrast.explained_variance_ratio_

    log.info(f"  PCA explained: "
             f"PC1={100*exp_contrast[0]:.1f}%  "
             f"PC2={100*exp_contrast[1]:.1f}%  "
             f"PC3={100*exp_contrast[2]:.1f}%  "
             f"total={100*sum(exp_contrast):.1f}%")

    all_data["contrast_A_vs_B"]        = coords_avb
    all_data["explained_contrast"]     = exp_contrast
    all_data["n_stimuli_per_condition"] = np.array([len(tribe['A'])])

    np.savez(output_path, **all_data)
    log.info(f"\nDMN oracle saved: {output_path}.npz")
    log.info(f"  Keys: {list(all_data.keys())}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main(args):
    log.info("=== Point cloud coordinate extraction ===")
    log.info("All coordinates saved to results/pointclouds/")

    if not args.only_dmn:

        # 1. Coherence sequence — 405B, condition D
        model_dir_405b = MODEL_DIRS["llama-3-405b"]
        if os.path.isdir(model_dir_405b):
            extract_coherence_sequence(
                model_dir_405b,
                "results/pointclouds/coherence_405b"
            )
        else:
            log.error(f"405B model dir not found: {model_dir_405b}")

        # 2. Separation panels — 405B
        if os.path.isdir(model_dir_405b):
            extract_separation_panels(
                "llama-3-405b", model_dir_405b,
                SEPARATION_LAYERS_405B,
                "results/pointclouds/separation_405b"
            )

        # 3. Separation panels — 8B (for cross-scale comparison)
        model_dir_8b = MODEL_DIRS["llama-3-8b"]
        if os.path.isdir(model_dir_8b):
            extract_separation_panels(
                "llama-3-8b", model_dir_8b,
                SEPARATION_LAYERS_8B,
                "results/pointclouds/separation_8b"
            )
        else:
            log.warning(f"8B model dir not found: {model_dir_8b}")

        # 4. Separation panels — 70B
        model_dir_70b = MODEL_DIRS["llama-3-70b"]
        if os.path.isdir(model_dir_70b):
            extract_separation_panels(
                "llama-3-70b", model_dir_70b,
                SEPARATION_LAYERS_70B,
                "results/pointclouds/separation_70b"
            )
        else:
            log.warning(f"70B model dir not found: {model_dir_70b}")

    # 5. DMN oracle panels
    if not args.skip_dmn:
        extract_dmn_oracle("results/pointclouds/dmn_oracle")

    log.info("\n=== Complete ===")
    log.info("Generated files:")
    import glob as g
    for f in sorted(g.glob("results/pointclouds/*.npz")):
        size = os.path.getsize(f) / 1024
        log.info(f"  {f}  ({size:.0f} KB)")
    log.info("\nNext: python3 figures/fig_coherence_405b.py")
    log.info("      python3 figures/fig_separation_panels.py")
    log.info("      python3 figures/fig_dmn_oracle.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract 3D PCA coordinates for point cloud figures"
    )
    parser.add_argument("--skip-dmn",  action="store_true",
                        help="Skip DMN oracle extraction (no DB access needed)")
    parser.add_argument("--only-dmn",  action="store_true",
                        help="Only extract DMN oracle panels")
    args = parser.parse_args()
    main(args)
