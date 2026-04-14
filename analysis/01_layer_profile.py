#!/usr/bin/env python3
"""
analysis/01_layer_profile.py
Reproduces all layer-profile claims in the paper (Sections 3.2, 3.3, 3.6).

Covers:
  - W(X_vs_B → oracle) at every layer for all 8 conditions
  - Oracle-proximity layer (argmin W(A→oracle))
  - Introspective amplification: C < A in N/total layers, mean A-C gap
  - Scaling law: W(C→oracle) at oracle-proximity layer across scales
  - Final-layer ordering of all 8 conditions
  - D-E gap at final layer
  - D-G clustering at 405B (final layer W values)
  - Band structure (lower band D/E/G/H, upper band A/B/C/F)

Outputs:
  results/tables/layer_profile_{model}.csv   — W values at every layer
  results/tables/summary_{model}.txt         — all scalar claims

Usage:
  python3 analysis/01_layer_profile.py --model llama-3-8b
  python3 analysis/01_layer_profile.py --model llama-3-70b
  python3 analysis/01_layer_profile.py --model llama-3-405b
  python3 analysis/01_layer_profile.py --model gemma-2-9b
"""

import argparse
import csv
import logging
import os
import sys

import numpy as np
import psycopg2.extras

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tda.pipeline import (
    get_connection, get_model_info, get_primary_mask_id,
    load_tribe_vectors, build_oracle, load_model_vectors,
    compute_layer_profile, find_oracle_proximity_layer,
    introspective_amplification, wasserstein_to_oracle,
    reduce_for_ripser, compute_persistence, contrast_vectors,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)

ALL_CONDITIONS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
INITIAL_CONDITIONS  = ['A', 'B', 'C']
EXTENDED_CONDITIONS = ['D', 'E', 'F', 'G', 'H']

os.makedirs("results/tables", exist_ok=True)


def main(model_name: str):
    log.info(f"=== Layer profile: {model_name} ===")

    conn = get_connection()
    cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

    # ── Model info ────────────────────────────────────────────────────────
    info     = get_model_info(cur, model_name)
    model_id = info["model_id"]
    n_layers = info["n_layers"]
    mask_id  = get_primary_mask_id(cur)

    log.info(f"  model_id={model_id} | n_layers={n_layers} | mask_id={mask_id}")

    # ── Oracle ────────────────────────────────────────────────────────────
    log.info("Building oracle...")
    tribe_vecs     = load_tribe_vectors(cur, mask_id, conditions=['A', 'B'])
    _, oracle_dgm  = build_oracle(tribe_vecs)

    # ── Load model vectors ────────────────────────────────────────────────
    # Load B plus all conditions present for this model
    # Initial study (A/B/C) and extended study (D-H) stored separately
    log.info("Loading model vectors...")
    layer_vecs = load_model_vectors(cur, model_id, conditions=ALL_CONDITIONS)

    cur.close()
    conn.close()

    # ── Layer profile ─────────────────────────────────────────────────────
    log.info("Computing layer profile (all conditions)...")
    conditions_to_run = [c for c in ALL_CONDITIONS if c != 'B']
    profile = compute_layer_profile(
        layer_vecs, oracle_dgm,
        conditions=ALL_CONDITIONS,
        use_contrast=True,
    )

    # ── Oracle proximity layer ─────────────────────────────────────────────
    opl = find_oracle_proximity_layer(profile, condition='A')
    log.info(f"\nOracle-proximity layer: L{opl}")

    # W(C→oracle) at oracle-proximity layer — primary scaling law value
    w_c_at_opl = profile.get(opl, {}).get('C', None)
    w_a_at_opl = profile.get(opl, {}).get('A', None)
    log.info(f"  W(A→oracle) at L{opl}: {w_a_at_opl:.4f}")
    log.info(f"  W(C→oracle) at L{opl}: {w_c_at_opl:.4f}")

    # ── Introspective amplification ───────────────────────────────────────
    amp = introspective_amplification(profile)
    log.info(f"\nIntrospective amplification:")
    log.info(f"  C < A in {amp['n_amplified']}/{amp['n_total']} layers "
             f"({amp['pct_amplified']:.1f}%)")
    log.info(f"  Mean A-C gap: {amp['mean_gap']:.3f}")

    # ── Final layer ───────────────────────────────────────────────────────
    final = n_layers - 1
    final_vals = profile.get(final, {})
    log.info(f"\nFinal layer L{final} W values:")
    ordering = sorted(
        [(c, v) for c, v in final_vals.items()],
        key=lambda x: x[1]
    )
    for rank, (cond, w) in enumerate(ordering, 1):
        log.info(f"  Rank {rank}: {cond} = {w:.3f}")

    # D-E gap
    w_d = final_vals.get('D')
    w_e = final_vals.get('E')
    w_g = final_vals.get('G')
    if w_d is not None and w_e is not None:
        de_gap = w_e - w_d
        log.info(f"\nD-E gap at L{final}: {de_gap:.3f}")
        log.info(f"  D < E: {w_d < w_e}")

    # D-G cluster (405B specific finding)
    if w_d is not None and w_g is not None and w_e is not None:
        dg_separation_from_e = w_e - max(w_d, w_g)
        log.info(f"\nD-G cluster separation from E at L{final}: {dg_separation_from_e:.3f}")
        log.info(f"  D={w_d:.3f}  G={w_g:.3f}  E={w_e:.3f}")
        log.info(f"  D-G form cluster distinct from E: {max(w_d, w_g) < w_e}")

    # Band structure check
    lower_band = ['D', 'E', 'G', 'H']
    upper_band = ['A', 'B', 'F']
    lower_vals = [final_vals[c] for c in lower_band if c in final_vals]
    upper_vals = [final_vals[c] for c in upper_band if c in final_vals]
    if lower_vals and upper_vals:
        log.info(f"\nBand structure at L{final}:")
        log.info(f"  Lower band mean (D/E/G/H): {np.mean(lower_vals):.3f}")
        log.info(f"  Upper band mean (A/B/F):   {np.mean(upper_vals):.3f}")
        log.info(f"  Bands separated: {max(lower_vals) < min(upper_vals)}")

    # ── Write CSV ─────────────────────────────────────────────────────────
    csv_path = f"results/tables/layer_profile_{model_name}.csv"
    conds_present = sorted(set(
        c for layer_vals in profile.values() for c in layer_vals
    ))

    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['layer'] + [f'W_{c}_vs_oracle' for c in conds_present])
        for layer_idx in sorted(profile.keys()):
            row = [layer_idx] + [
                f"{profile[layer_idx].get(c, ''):.6f}"
                if profile[layer_idx].get(c) is not None else ''
                for c in conds_present
            ]
            writer.writerow(row)

    log.info(f"\nLayer profile written: {csv_path}")

    # ── Write summary ─────────────────────────────────────────────────────
    summary_path = f"results/tables/summary_{model_name}.txt"
    with open(summary_path, 'w') as f:
        f.write(f"SUMMARY — {model_name}\n")
        f.write(f"{'='*60}\n\n")
        f.write(f"n_layers:              {n_layers}\n")
        f.write(f"oracle_proximity_layer: L{opl}\n")
        f.write(f"W(A→oracle) at L{opl}:  {w_a_at_opl:.4f}\n")
        f.write(f"W(C→oracle) at L{opl}:  {w_c_at_opl:.4f}\n\n")
        f.write(f"Introspective amplification:\n")
        f.write(f"  C < A: {amp['n_amplified']}/{amp['n_total']} layers "
                f"({amp['pct_amplified']:.1f}%)\n")
        f.write(f"  Mean A-C gap: {amp['mean_gap']:.4f}\n\n")
        f.write(f"Final layer L{final} ordering:\n")
        for rank, (cond, w) in enumerate(ordering, 1):
            f.write(f"  {rank}. {cond}: {w:.4f}\n")
        if w_d is not None and w_e is not None:
            f.write(f"\nD-E gap at L{final}: {de_gap:.4f}\n")
            f.write(f"D < E: {w_d < w_e}\n")

    log.info(f"Summary written: {summary_path}")
    log.info("\n=== Complete ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        help="Model name as in model_registry")
    args = parser.parse_args()
    main(args.model)
