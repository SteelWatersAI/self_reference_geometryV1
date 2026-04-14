import os
#!/usr/bin/env python3
"""
build_masks.py
Builds DMN mask vertex index files for the topology study.

TRIBE v2 outputs predictions on the fsaverage5 cortical surface
(~20,484 vertices). This script maps named brain regions to vertex
indices using nilearn's surface atlas tools, then saves each mask
as a .npy file of vertex indices.

Must be run ONCE before tribe_inference.py.

Usage:
    python3 build_masks.py --verify    # show vertex counts, no files written
    python3 build_masks.py             # build all mask files

Output:
    ../db/masks/andrews_hanna_core.npy
    ../db/masks/mpfc_only.npy
    ../db/masks/pcc_only.npy
    ../db/masks/andrews_hanna_with_tpj.npy
    ../db/masks/full_dmn.npy

Then updates mask_registry.n_voxels in the DB.
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import psycopg2

# ── Paths ─────────────────────────────────────────────────────────────────────
STUDY_ROOT = Path(__file__).resolve().parent.parent
MASKS_DIR  = STUDY_ROOT / "db" / "masks"
MASKS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s"
)
log = logging.getLogger(__name__)

DB_CONFIG = {
    "host":     "localhost",
    "port":     5432,
    "dbname":   os.getenv("DB_NAME", "self_reference_geometry"),
    "user":     os.getenv("DB_USER", ""),
    "password": os.getenv("DB_PASSWORD", ""),
}

# ── MNI coordinates for DMN regions (Andrews-Hanna et al. 2010) ───────────────
# Peak MNI coordinates for each region, used to find nearest fsaverage5 vertices.
# Source: Andrews-Hanna JR et al. 2010, Neuron 65(4):550-562
# These are the core subsystem coordinates most relevant to self-reference.

REGION_MNI_COORDS = {
    # Medial prefrontal cortex — self-reflection, personality, mentalizing
    "mPFC": [
        (0,   52,  -6),    # ventral mPFC
        (0,   54,  26),    # dorsal mPFC
        (-4,  52,  10),    # mid mPFC left
        (4,   52,  10),    # mid mPFC right
    ],

    # Posterior cingulate cortex — self-in-space, autobiographical perspective
    "PCC": [
        (0,  -52,  26),    # posterior cingulate
        (0,  -58,  28),    # retrosplenial
        (-4, -56,  24),    # PCC left
        (4,  -56,  24),    # PCC right
        (0,  -40,  38),    # mid cingulate (anterior PCC)
    ],

    # Temporoparietal junction — self vs other, social agency, theory of mind
    "TPJ": [
        (-50, -56,  22),   # left TPJ
        (52,  -54,  20),   # right TPJ
        (-48, -62,  30),   # left angular gyrus
        (50,  -60,  28),   # right angular gyrus
    ],

    # Lateral parietal — part of full DMN
    "lateral_parietal": [
        (-46, -68,  36),   # left lateral parietal
        (48,  -66,  34),   # right lateral parietal
    ],

    # Hippocampal formation — episodic memory, self across time
    "hippocampal_formation": [
        (-24, -22, -18),   # left hippocampus
        (26,  -20, -16),   # right hippocampus
        (-28, -36,  -8),   # left parahippocampal
        (30,  -34,  -6),   # right parahippocampal
    ],
}

# ── Mask definitions — which regions each mask includes ──────────────────────
MASK_DEFINITIONS = {
    "andrews_hanna_core":     ["mPFC", "PCC"],
    "mpfc_only":              ["mPFC"],
    "pcc_only":               ["PCC"],
    "andrews_hanna_with_tpj": ["mPFC", "PCC", "TPJ"],
    "full_dmn":               ["mPFC", "PCC", "TPJ",
                               "lateral_parietal", "hippocampal_formation"],
}

# Radius in mm around each MNI coordinate to include in mask
MASK_RADIUS_MM = 12.0


def get_fsaverage5_coordinates():
    """
    Load fsaverage5 surface vertex coordinates in MNI space.
    Uses nilearn to fetch the standard surface.

    Returns:
        coords: (n_vertices, 3) array of MNI coordinates
    """
    try:
        from nilearn import datasets, surface
        log.info("Loading fsaverage5 surface via nilearn...")
        fsaverage = datasets.fetch_surf_fsaverage(mesh="fsaverage5")

        # Load both hemispheres
        lh_coords, lh_faces = surface.load_surf_mesh(fsaverage.pial_left)
        rh_coords, rh_faces = surface.load_surf_mesh(fsaverage.pial_right)

        # Concatenate hemispheres — TRIBE v2 uses this ordering
        all_coords = np.vstack([lh_coords, rh_coords])
        log.info(f"✓ Loaded fsaverage5: {len(lh_coords)} LH + {len(rh_coords)} RH = {len(all_coords)} total vertices")
        return all_coords, len(lh_coords)

    except ImportError:
        log.error("nilearn not installed. Run: pip install nilearn")
        sys.exit(1)
    except Exception as e:
        log.error(f"Failed to load fsaverage5: {e}")
        sys.exit(1)


def mni_to_vertex_indices(coords: np.ndarray, mni_peaks: list[tuple],
                           radius_mm: float = MASK_RADIUS_MM) -> np.ndarray:
    """
    Find vertex indices within radius_mm of any MNI peak coordinate.

    coords:    (n_vertices, 3) fsaverage5 vertex coordinates
    mni_peaks: list of (x, y, z) MNI peak coordinates
    radius_mm: inclusion radius in mm

    Returns: sorted array of unique vertex indices
    """
    in_mask = np.zeros(len(coords), dtype=bool)
    for peak in mni_peaks:
        peak_arr = np.array(peak)
        dists    = np.linalg.norm(coords - peak_arr, axis=1)
        in_mask  |= (dists <= radius_mm)
    return np.where(in_mask)[0]


def build_region_indices(coords: np.ndarray) -> dict[str, np.ndarray]:
    """Build vertex index arrays for each named region."""
    region_indices = {}
    for region_name, peaks in REGION_MNI_COORDS.items():
        indices = mni_to_vertex_indices(coords, peaks)
        region_indices[region_name] = indices
        log.info(f"  Region '{region_name}': {len(indices)} vertices "
                 f"from {len(peaks)} peaks at r={MASK_RADIUS_MM}mm")
    return region_indices


def build_mask_indices(region_indices: dict[str, np.ndarray],
                       mask_name: str) -> np.ndarray:
    """Union of vertex indices for all regions in a mask."""
    regions = MASK_DEFINITIONS[mask_name]
    combined = np.concatenate([region_indices[r] for r in regions])
    unique   = np.unique(combined)
    return unique


def update_db_n_voxels(conn, mask_name: str, n_voxels: int):
    """Update mask_registry.n_voxels and mask_file_path after building."""
    mask_path = str(MASKS_DIR / f"{mask_name}.npy")
    with conn.cursor() as cur:
        cur.execute("""
            UPDATE mask_registry
            SET n_voxels = %s, mask_file_path = %s
            WHERE mask_name = %s
        """, (n_voxels, mask_path, mask_name))
    conn.commit()


def run_build(verify_only: bool = False):
    log.info("=" * 60)
    log.info("TRIBE v2 Topology Study — DMN Mask Builder")
    log.info("=" * 60)

    # Load surface coordinates
    coords, n_lh = get_fsaverage5_coordinates()
    log.info(f"\nBuilding region indices...")
    region_indices = build_region_indices(coords)

    log.info(f"\nBuilding mask files...")
    conn = psycopg2.connect(**DB_CONFIG)

    results = {}
    for mask_name in MASK_DEFINITIONS:
        indices = build_mask_indices(region_indices, mask_name)
        results[mask_name] = indices

        log.info(f"\n  Mask: {mask_name}")
        log.info(f"    Regions: {MASK_DEFINITIONS[mask_name]}")
        log.info(f"    Vertices: {len(indices)}")
        log.info(f"    LH vertices: {(indices < n_lh).sum()}")
        log.info(f"    RH vertices: {(indices >= n_lh).sum()}")
        log.info(f"    Index range: {indices.min()} – {indices.max()}")

        if not verify_only:
            out_path = MASKS_DIR / f"{mask_name}.npy"
            np.save(out_path, indices)
            log.info(f"    ✓ Saved to {out_path}")
            update_db_n_voxels(conn, mask_name, len(indices))
            log.info(f"    ✓ Updated mask_registry.n_voxels = {len(indices)}")

    conn.close()

    log.info("\n" + "=" * 60)
    log.info("Mask Summary")
    log.info("=" * 60)
    for name, indices in results.items():
        primary = " ← PRIMARY" if name == "andrews_hanna_core" else ""
        log.info(f"  {name:35s}: {len(indices):5d} vertices{primary}")

    if verify_only:
        log.info("\nVerify-only mode — no files written.")
    else:
        log.info(f"\nMask files written to: {MASKS_DIR}")
        log.info("Run tribe_inference.py next.")


def main():
    parser = argparse.ArgumentParser(description="Build DMN mask vertex index files")
    parser.add_argument(
        "--verify", action="store_true",
        help="Show vertex counts without writing files"
    )
    args = parser.parse_args()
    run_build(verify_only=args.verify)


if __name__ == "__main__":
    main()
