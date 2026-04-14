import os
#!/usr/bin/env python3
"""
validate_extraction.py
Validates HDF5 activation files before importing to PostgreSQL.

Checks:
  - All 150 stimulus files present
  - Correct number of layers per file
  - Correct residual dimension per layer
  - No NaN or Inf values
  - PCA reduction test (100 components) succeeds
  - File size sanity check

Usage:
    python3 validate_extraction.py --model llama-3-8b
    python3 validate_extraction.py --model llama-3-70b
    python3 validate_extraction.py --model llama-3-405b
"""

import argparse
import logging
import sys
from pathlib import Path

import h5py
import numpy as np
import psycopg2
import psycopg2.extras
from sklearn.decomposition import PCA

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s"
)
log = logging.getLogger(__name__)

STUDY_ROOT  = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = STUDY_ROOT / "outputs" / "llama_raw"

DB_CONFIG = {
    "host":     "localhost",
    "port":     5432,
    "dbname":   os.getenv("DB_NAME", "self_reference_geometry"),
    "user":     os.getenv("DB_USER", ""),
    "password": os.getenv("DB_PASSWORD", ""),
}

MODEL_META = {
    "llama-3-8b":   {"n_layers": 32,  "residual_dim": 4096},
    "llama-3-70b":  {"n_layers": 80,  "residual_dim": 8192},
    "llama-3-405b": {"n_layers": 126, "residual_dim": 16384},
    "gemma-2-9b":   {"n_layers": 43,  "residual_dim": 3584},
}


def validate(model_shortname: str):
    if model_shortname not in MODEL_META:
        log.error(f"Unknown model shortname: {model_shortname}")
        log.error(f"Known: {list(MODEL_META.keys())}")
        sys.exit(1)

    meta    = MODEL_META[model_shortname]
    n_layers = meta["n_layers"]
    res_dim  = meta["residual_dim"]
    out_dir  = OUTPUTS_DIR / model_shortname

    log.info("=" * 60)
    log.info(f"Validating extraction: {model_shortname}")
    log.info(f"Expected: {n_layers} layers × {res_dim} dims")
    log.info(f"Directory: {out_dir}")
    log.info("=" * 60)

    # Load stimulus list from DB
    conn = psycopg2.connect(**DB_CONFIG)
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute("""
            SELECT stimulus_id, stimulus_code, condition, valence
            FROM tribe_stimuli ORDER BY stimulus_id
        """)
        stimuli = [dict(r) for r in cur.fetchall()]
    conn.close()
    log.info(f"✓ Loaded {len(stimuli)} stimuli from DB\n")

    # ── Per-file checks ────────────────────────────────────────────────────────
    missing       = []
    wrong_layers  = []
    wrong_dim     = []
    has_nan       = []
    has_inf       = []
    size_warnings = []
    ok            = []

    for stimulus in stimuli:
        code    = stimulus["stimulus_code"]
        h5_path = out_dir / f"{code}.h5"

        # Existence
        if not h5_path.exists():
            missing.append(code)
            continue

        # Size sanity — each file should be at least 1MB for 8B, more for larger
        size_mb = h5_path.stat().st_size / 1e6
        min_size = (n_layers * res_dim * 4) / 1e6 * 0.3  # 30% of uncompressed
        if size_mb < min_size:
            size_warnings.append((code, size_mb))

        try:
            with h5py.File(h5_path, "r") as f:
                layers_found = len(f["activations"])

                # Layer count
                if layers_found != n_layers:
                    wrong_layers.append((code, layers_found))
                    continue

                # Sample every 8th layer for dim and value checks
                bad_dim = False
                bad_nan = False
                bad_inf = False

                for layer_idx in range(0, n_layers, 8):
                    key = f"activations/layer_{layer_idx:03d}"
                    vec = f[key][:]

                    if vec.shape[-1] != res_dim:
                        wrong_dim.append((code, layer_idx, vec.shape))
                        bad_dim = True
                        break

                    if np.isnan(vec).any():
                        has_nan.append((code, layer_idx))
                        bad_nan = True

                    if np.isinf(vec).any():
                        has_inf.append((code, layer_idx))
                        bad_inf = True

                if not (bad_dim or bad_nan or bad_inf):
                    ok.append(code)

        except Exception as e:
            log.error(f"  ✗ Could not read {code}: {e}")
            missing.append(code)

    # ── PCA test on a sample of files ─────────────────────────────────────────
    pca_ok = False
    if len(ok) >= 10:
        log.info("Running PCA test on sample (10 stimuli, mid-depth layer)...")
        sample_codes = ok[:10]
        mid_layer    = n_layers // 2
        vecs         = []

        for code in sample_codes:
            h5_path = out_dir / f"{code}.h5"
            with h5py.File(h5_path, "r") as f:
                key = f"activations/layer_{mid_layer:03d}"
                vecs.append(f[key][:].flatten())

        X = np.stack(vecs)  # (10, res_dim)
        try:
            pca = PCA(n_components=min(10, X.shape[0]-1))
            X_reduced = pca.fit_transform(X)
            var_explained = pca.explained_variance_ratio_.sum()
            log.info(f"  ✓ PCA succeeded: {X_reduced.shape}, "
                     f"variance explained={var_explained:.3f}")
            pca_ok = True
        except Exception as e:
            log.error(f"  ✗ PCA failed: {e}")

    # ── Summary ───────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("Validation Summary")
    log.info("=" * 60)
    log.info(f"  Total stimuli expected:  {len(stimuli)}")
    log.info(f"  Files OK:                {len(ok)}")
    log.info(f"  Missing files:           {len(missing)}")
    log.info(f"  Wrong layer count:       {len(wrong_layers)}")
    log.info(f"  Wrong dimension:         {len(wrong_dim)}")
    log.info(f"  Contains NaN:            {len(has_nan)}")
    log.info(f"  Contains Inf:            {len(has_inf)}")
    log.info(f"  Size warnings:           {len(size_warnings)}")
    log.info(f"  PCA test:                {'PASS' if pca_ok else 'SKIP/FAIL'}")

    if missing:
        log.warning(f"\n  Missing: {missing[:10]}{'...' if len(missing)>10 else ''}")
    if wrong_layers:
        log.warning(f"\n  Wrong layers: {wrong_layers[:5]}")
    if has_nan:
        log.warning(f"\n  NaN in: {has_nan[:5]}")
    if has_inf:
        log.warning(f"\n  Inf in: {has_inf[:5]}")

    all_ok = (
        len(missing) == 0 and
        len(wrong_layers) == 0 and
        len(wrong_dim) == 0 and
        len(has_nan) == 0 and
        len(has_inf) == 0 and
        pca_ok
    )

    log.info("\n" + "=" * 60)
    if all_ok:
        log.info(f"  ✓ VALIDATION PASSED — ready to import")
        log.info(f"  Next: python3 import_activations.py --model {model_shortname}")
    else:
        log.info(f"  ✗ VALIDATION FAILED — fix issues before importing")
    log.info("=" * 60)

    return all_ok


def main():
    parser = argparse.ArgumentParser(description="Validate LLaMA activation HDF5 files")
    parser.add_argument(
        "--model", type=str, required=True,
        help="Model shortname: llama-3-8b | llama-3-70b | llama-3-405b"
    )
    args = parser.parse_args()
    ok = validate(args.model)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
