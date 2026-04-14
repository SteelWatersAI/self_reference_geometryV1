import os
#!/usr/bin/env python3
"""
add_masks.py
Adds language network and whole-brain masks to the TRIBE topology study.
Applies them to existing raw HDF5 files without re-running TRIBE inference.

New masks:
  - fedorenko_language: IFG, MFG, STG, STS (Fedorenko et al. 2010)
  - whole_brain: all 20484 fsaverage5 vertices — no spatial filtering

Usage:
    python3 add_masks.py --verify       # show vertex counts only
    python3 add_masks.py                # build masks and extract activations
"""

import argparse
import logging
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import h5py
import psycopg2
import psycopg2.extras

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s"
)
log = logging.getLogger(__name__)

STUDY_ROOT   = Path("/home/daedalus2025/Regulus/research/tribe_topology_study")
MASKS_DIR    = STUDY_ROOT / "db" / "masks"
RAW_DIR      = STUDY_ROOT / "outputs" / "tribe_raw"
MASKS_DIR.mkdir(parents=True, exist_ok=True)

DB_CONFIG = {
    "host": "localhost", "port": 5432,
    "dbname":   os.getenv("DB_NAME", "self_reference_geometry"), "user":     os.getenv("DB_USER", ""), "password": os.getenv("DB_PASSWORD", ""),
}

# ── Fedorenko language network MNI coordinates ────────────────────────────────
# Source: Fedorenko et al. 2010, PNAS — functional localizer peaks
# Regions: IFG (inferior frontal gyrus), MFG (middle frontal gyrus),
#          STG (superior temporal gyrus), STS (superior temporal sulcus)
# These regions respond selectively to language processing vs non-linguistic tasks.

LANGUAGE_MNI_COORDS = {
    "IFG": [
        (-51, 28,  2),    # left IFG pars triangularis
        (-48, 20,  8),    # left IFG pars opercularis
        (-45, 20, -4),    # left IFG pars orbitalis
        (51,  28,  2),    # right IFG (weaker but present)
    ],
    "MFG": [
        (-46, 30, 22),    # left MFG anterior
        (-42, 14, 42),    # left MFG posterior
    ],
    "STG": [
        (-58, -30,  4),   # left posterior STG
        (-54, -18,  0),   # left mid STG
        (-52,  -8, -4),   # left anterior STG
        (58,  -30,  4),   # right posterior STG
        (54,  -18,  0),   # right mid STG
    ],
    "STS": [
        (-54, -44,  8),   # left posterior STS
        (-52, -28,  4),   # left mid STS
        (54,  -44,  8),   # right posterior STS
        (52,  -28,  4),   # right mid STS
    ],
}

MASK_RADIUS_MM  = 12.0
N_VERTICES_FULL = 20484   # fsaverage5 total vertices
MAX_VECTOR_DIM  = 2000    # matches existing tribe_activations schema


def get_fsaverage5_coords():
    try:
        from nilearn import datasets, surface
        fsaverage = datasets.fetch_surf_fsaverage(mesh="fsaverage5")
        lh_coords, _ = surface.load_surf_mesh(fsaverage.pial_left)
        rh_coords, _ = surface.load_surf_mesh(fsaverage.pial_right)
        all_coords = np.vstack([lh_coords, rh_coords])
        log.info(f"  fsaverage5: {len(lh_coords)} LH + {len(rh_coords)} RH = {len(all_coords)} vertices")
        return all_coords, len(lh_coords)
    except ImportError:
        log.error("nilearn not installed. Run: pip install nilearn")
        sys.exit(1)


def mni_to_vertices(coords, mni_peaks, radius_mm=MASK_RADIUS_MM):
    in_mask = np.zeros(len(coords), dtype=bool)
    for peak in mni_peaks:
        dists = np.linalg.norm(coords - np.array(peak), axis=1)
        in_mask |= (dists <= radius_mm)
    return np.where(in_mask)[0]


def build_language_mask(coords):
    all_indices = []
    for region, peaks in LANGUAGE_MNI_COORDS.items():
        indices = mni_to_vertices(coords, peaks)
        log.info(f"    {region}: {len(indices)} vertices")
        all_indices.append(indices)
    combined = np.unique(np.concatenate(all_indices))
    return combined


def register_mask(cur, conn, mask_name, mask_description, atlas_name,
                  regions_included, n_voxels, mask_file_path):
    cur.execute("""
        INSERT INTO mask_registry
            (mask_name, mask_description, atlas_name, regions_included,
             n_voxels, mask_file_path, is_primary)
        VALUES (%s, %s, %s, %s, %s, %s, FALSE)
        ON CONFLICT (mask_name) DO UPDATE SET
            n_voxels = EXCLUDED.n_voxels,
            mask_file_path = EXCLUDED.mask_file_path
        RETURNING mask_id
    """, (mask_name, mask_description, atlas_name,
          regions_included, n_voxels, mask_file_path))
    mask_id = cur.fetchone()[0]
    conn.commit()
    return mask_id


def extract_and_store(cur, conn, mask_id, mask_indices, mask_name, verify_only):
    """
    For each stimulus HDF5, apply the mask and write to tribe_activations.
    """
    # Get all stimuli
    cur.execute("""
        SELECT stimulus_id, stimulus_code FROM tribe_stimuli ORDER BY stimulus_id
    """)
    stimuli = cur.fetchall()

    inserted = 0
    errors   = 0

    for stimulus_id, code in stimuli:
        h5_path = RAW_DIR / f"{code}_full.h5"
        if not h5_path.exists():
            log.warning(f"  Missing HDF5: {h5_path}")
            errors += 1
            continue

        try:
            with h5py.File(h5_path, 'r') as f:
                preds = f['preds'][:]  # shape (n_timesteps, 20484)

            # Mean across timesteps
            mean_pred = preds.mean(axis=0)  # (20484,)

            # Apply mask
            if mask_indices is not None:
                masked = mean_pred[mask_indices]
            else:
                masked = mean_pred  # whole brain

            # Pad or truncate to MAX_VECTOR_DIM
            vec = np.zeros(MAX_VECTOR_DIM, dtype=np.float32)
            n   = min(len(masked), MAX_VECTOR_DIM)
            vec[:n] = masked[:n]

            # Stats
            n_active     = int(np.sum(np.abs(masked) > 2.0 * masked.std()))
            mean_act     = float(masked.mean())
            max_act      = float(masked.max())
            min_act      = float(masked.min())
            std_act      = float(masked.std())

            if verify_only:
                log.info(f"  {code}: {len(masked)} voxels, mean={mean_act:.4f}, active={n_active}")
                continue

            cur.execute("""
                INSERT INTO tribe_activations
                    (stimulus_id, mask_id, masked_vector,
                     n_active_voxels, mean_activation, max_activation,
                     min_activation, std_activation,
                     tts_system, tribe_model_version)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (stimulus_id, mask_id) DO UPDATE SET
                    masked_vector    = EXCLUDED.masked_vector,
                    n_active_voxels  = EXCLUDED.n_active_voxels,
                    mean_activation  = EXCLUDED.mean_activation,
                    max_activation   = EXCLUDED.max_activation,
                    min_activation   = EXCLUDED.min_activation,
                    std_activation   = EXCLUDED.std_activation,
                    run_timestamp    = NOW()
            """, (
                stimulus_id, mask_id, vec.tolist(),
                n_active, mean_act, max_act, min_act, std_act,
                'gtts', 'tribev2'
            ))
            inserted += 1

        except Exception as e:
            log.error(f"  Error on {code}: {e}")
            errors += 1
            continue

    if not verify_only:
        conn.commit()

    return inserted, errors


def run(verify_only=False):
    log.info("=" * 60)
    log.info("  TRIBE Topology Study — Add Language + Whole-Brain Masks")
    log.info(f"  Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.info("=" * 60)

    log.info("\n  Loading fsaverage5 surface...")
    coords, n_lh = get_fsaverage5_coords()

    # ── Build language network mask ───────────────────────────────────────
    log.info("\n  Building Fedorenko language network mask...")
    lang_indices = build_language_mask(coords)
    log.info(f"  Language network total: {len(lang_indices)} vertices")
    log.info(f"    LH: {(lang_indices < n_lh).sum()} | RH: {(lang_indices >= n_lh).sum()}")

    if not verify_only:
        lang_path = MASKS_DIR / "fedorenko_language.npy"
        np.save(lang_path, lang_indices)
        log.info(f"  ✓ Saved: {lang_path}")

    # ── Whole brain — all vertices ────────────────────────────────────────
    log.info("\n  Whole-brain mask: all 20484 vertices (no spatial filter)")
    whole_indices = np.arange(N_VERTICES_FULL)

    if not verify_only:
        whole_path = MASKS_DIR / "whole_brain.npy"
        np.save(whole_path, whole_indices)
        log.info(f"  ✓ Saved: {whole_path}")

    # ── Connect to DB ─────────────────────────────────────────────────────
    conn = psycopg2.connect(**DB_CONFIG)
    cur  = conn.cursor()

    if verify_only:
        log.info("\n  VERIFY MODE — checking HDF5 files and mask coverage")
        log.info("\n  Language network sample (first 5 stimuli):")
        extract_and_store(cur, conn, None, lang_indices, "fedorenko_language", True)
        log.info("\n  Verify complete — no DB writes.")
        cur.close()
        conn.close()
        return

    # ── Register masks in DB ──────────────────────────────────────────────
    log.info("\n  Registering masks in DB...")

    lang_mask_id = register_mask(
        cur, conn,
        mask_name        = "fedorenko_language",
        mask_description = "Fedorenko language network — IFG, MFG, STG, STS. "
                           "Responds selectively to linguistic vs non-linguistic processing.",
        atlas_name       = "Fedorenko 2010",
        regions_included = ["IFG", "MFG", "STG", "STS"],
        n_voxels         = len(lang_indices),
        mask_file_path   = str(MASKS_DIR / "fedorenko_language.npy"),
    )
    log.info(f"  ✓ fedorenko_language registered: mask_id={lang_mask_id}")

    whole_mask_id = register_mask(
        cur, conn,
        mask_name        = "whole_brain",
        mask_description = "Full fsaverage5 cortical surface — all 20484 vertices. "
                           "No spatial filtering. Used for unmasked whole-cortex analysis.",
        atlas_name       = "fsaverage5",
        regions_included = ["whole_cortex"],
        n_voxels         = N_VERTICES_FULL,
        mask_file_path   = str(MASKS_DIR / "whole_brain.npy"),
    )
    log.info(f"  ✓ whole_brain registered: mask_id={whole_mask_id}")

    # ── Extract activations for language mask ─────────────────────────────
    log.info(f"\n  Extracting language network activations (mask_id={lang_mask_id})...")
    inserted, errors = extract_and_store(
        cur, conn, lang_mask_id, lang_indices, "fedorenko_language", False
    )
    log.info(f"  ✓ Language network: {inserted} rows inserted, {errors} errors")

    # ── Extract whole-brain activations ───────────────────────────────────
    log.info(f"\n  Extracting whole-brain activations (mask_id={whole_mask_id})...")
    log.info("  Note: whole-brain vectors truncated to 2000 dims for storage.")
    log.info("  Full 20484-dim data remains in raw HDF5 files.")
    inserted, errors = extract_and_store(
        cur, conn, whole_mask_id, None, "whole_brain", False
    )
    log.info(f"  ✓ Whole-brain: {inserted} rows inserted, {errors} errors")

    # ── Verify ────────────────────────────────────────────────────────────
    log.info("\n  Post-import verification...")
    cur.execute("""
        SELECT mk.mask_name, ts.condition, COUNT(*) as n,
               AVG(ta.mean_activation) as mean_act,
               AVG(ta.n_active_voxels) as mean_active
        FROM tribe_activations ta
        JOIN tribe_stimuli ts ON ta.stimulus_id = ts.stimulus_id
        JOIN mask_registry mk ON ta.mask_id = mk.mask_id
        WHERE mk.mask_name IN ('fedorenko_language', 'whole_brain')
        GROUP BY mk.mask_name, ts.condition
        ORDER BY mk.mask_name, ts.condition
    """)
    rows = cur.fetchall()
    log.info(f"\n  {'Mask':<25} {'Cond':<6} {'N':<6} {'Mean Act':<12} {'Active Voxels'}")
    log.info(f"  {'-'*65}")
    for r in rows:
        log.info(f"  {r[0]:<25} {r[1]:<6} {r[2]:<6} {r[3]:<12.4f} {r[4]:.1f}")

    cur.close()
    conn.close()

    log.info("\n" + "=" * 60)
    log.info("  COMPLETE")
    log.info("  Next: run TDA on new masks:")
    log.info("    python3 run_tda.py --model llama-3-8b  (after updating mask selection)")
    log.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Add language and whole-brain masks")
    parser.add_argument("--verify", action="store_true",
                        help="Check HDF5 files without writing to DB")
    args = parser.parse_args()
    run(verify_only=args.verify)


if __name__ == "__main__":
    main()
