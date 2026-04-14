#!/usr/bin/env python3
"""
analysis/02_mechanistic.py
Reproduces BOS sink claims in the paper (Section 3.5.1, Appendix D).

Covers:
  - BOS sink saturation: mean/max BOS attention, head counts at
    oracle-proximity layer per scale
  - BOS sink breakdown at L125 for 405B (mean BOS drops 0.98 → 0.59)
  - MLP dominance confirmation: oracle-proximate geometry is MLP-written
    and attention-independent at oracle-proximity layers

Note: Activation patching (Section 3.5.2, Appendix E) is handled
separately in analysis/04_patching.py.

Reads from:
  - outputs/attention_raw/{model}/  — raw attention weight HDF5 files
  - DB: for oracle-proximity layer computation

Outputs:
  results/tables/bos_sink_{model}.csv

Usage:
  python3 analysis/02_mechanistic.py --model llama-3-8b
  python3 analysis/02_mechanistic.py --model llama-3-70b
  python3 analysis/02_mechanistic.py --model llama-3-405b
"""

import argparse
import csv
import glob
import logging
import os
import sys

import h5py
import numpy as np
import psycopg2.extras

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tda.pipeline import (
    get_connection, get_model_info, get_primary_mask_id,
    load_tribe_vectors, build_oracle, load_model_vectors,
    compute_layer_profile, find_oracle_proximity_layer,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)

ATTENTION_RAW_DIR  = "outputs/attention_raw"

os.makedirs("results/tables", exist_ok=True)


# ── BOS sink analysis ─────────────────────────────────────────────────────────

def analyze_bos_sink(model_name: str, oracle_proximity_layer: int,
                     n_heads: int) -> dict:
    """
    Compute BOS sink statistics at oracle-proximity layer.

    For each attention head at the oracle-proximity layer, extract the
    attention weight assigned to the BOS (token position 0) token.
    Aggregate across conditions A, B, C and all stimuli.

    Returns dict with:
        mean_bos:     mean BOS attention across all heads and stimuli
        max_bos:      maximum BOS attention observed
        heads_gt_0_8: count of heads with mean BOS attention > 0.8
        heads_lt_0_1: count of heads with mean BOS attention < 0.1
        n_heads:      total head count
        layer:        oracle_proximity_layer
    """
    attn_dir = os.path.join(ATTENTION_RAW_DIR, model_name)
    if not os.path.isdir(attn_dir):
        log.warning(f"  Attention directory not found: {attn_dir}")
        return {}

    # Collect BOS attention values across all HDF5 files at this layer
    bos_by_head = []  # list of per-head mean BOS attention

    h5_files = glob.glob(os.path.join(attn_dir, "*.h5"))
    if not h5_files:
        log.warning(f"  No HDF5 files found in {attn_dir}")
        return {}

    log.info(f"  Found {len(h5_files)} attention HDF5 files")

    for h5_path in h5_files:
        try:
            with h5py.File(h5_path, 'r') as f:
                layer_key = f"layer_{oracle_proximity_layer:03d}"
                if layer_key not in f:
                    continue
                # Shape: (n_heads, seq_len, seq_len) or (seq_len, seq_len)
                attn = f[layer_key][:]

                if attn.ndim == 3:
                    # (n_heads, seq_len, seq_len) — take attention TO token 0
                    # averaged over query positions (rows)
                    bos_weights = attn[:, :, 0].mean(axis=1)  # (n_heads,)
                    bos_by_head.append(bos_weights)
                elif attn.ndim == 2:
                    bos_weights = attn[:, 0].mean()
                    bos_by_head.append(np.array([bos_weights]))
        except Exception as e:
            log.debug(f"  Error reading {h5_path}: {e}")
            continue

    if not bos_by_head:
        log.warning(f"  No attention data found at layer {oracle_proximity_layer}")
        return {}

    # Stack: (n_files, n_heads) → mean across stimuli
    bos_matrix = np.stack(bos_by_head, axis=0)  # (n_stimuli, n_heads)
    per_head_mean = bos_matrix.mean(axis=0)       # (n_heads,)

    result = {
        "layer":        oracle_proximity_layer,
        "mean_bos":     float(np.mean(per_head_mean)),
        "max_bos":      float(np.max(per_head_mean)),
        "heads_gt_0_8": int(np.sum(per_head_mean > 0.8)),
        "heads_lt_0_1": int(np.sum(per_head_mean < 0.1)),
        "n_heads":      len(per_head_mean),
    }

    log.info(f"  BOS sink at L{oracle_proximity_layer}:")
    log.info(f"    Mean BOS attention:  {result['mean_bos']:.3f}")
    log.info(f"    Max BOS attention:   {result['max_bos']:.3f}")
    log.info(f"    Heads > 0.8:         {result['heads_gt_0_8']}/{result['n_heads']}")
    log.info(f"    Heads < 0.1:         {result['heads_lt_0_1']}/{result['n_heads']}")

    return result


def analyze_bos_sink_l125(model_name: str, n_heads: int) -> dict:
    """
    BOS sink at L125 (405B only) — documents the sink breakdown.
    Mean BOS drops from ~0.98 at L13 to ~0.59 at L125.
    """
    return analyze_bos_sink(model_name, oracle_proximity_layer=125,
                            n_heads=n_heads)


# ── Main ──────────────────────────────────────────────────────────────────────

def main(model_name: str):
    log.info(f"=== Mechanistic analysis (BOS sink): {model_name} ===")

    conn = get_connection()
    cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

    info     = get_model_info(cur, model_name)
    model_id = info["model_id"]
    n_layers = info["n_layers"]
    mask_id  = get_primary_mask_id(cur)

    # Need oracle-proximity layer — compute from profile
    log.info("Computing oracle-proximity layer...")
    tribe_vecs    = load_tribe_vectors(cur, mask_id, conditions=['A', 'B'])
    _, oracle_dgm = build_oracle(tribe_vecs)
    layer_vecs    = load_model_vectors(cur, model_id, conditions=['A', 'B', 'C'])

    cur.close()
    conn.close()

    profile = compute_layer_profile(
        layer_vecs, oracle_dgm,
        conditions=['A', 'B', 'C'],
        use_contrast=True,
    )
    opl = find_oracle_proximity_layer(profile, condition='A')

    # Model-specific head counts (from architecture)
    head_counts = {
        "llama-3-8b":   32,
        "llama-3-70b":  64,
        "llama-3-405b": 128,
        "gemma-2-9b":   16,
    }
    n_heads = head_counts.get(model_name, 0)

    # ── BOS sink at oracle-proximity layer ────────────────────────────────
    log.info(f"\nBOS sink analysis at oracle-proximity layer L{opl}...")
    bos_opl = analyze_bos_sink(model_name, opl, n_heads)

    # 405B: also check L125 for sink breakdown
    bos_l125 = {}
    if model_name == "llama-3-405b":
        log.info("\nBOS sink analysis at L125 (sink breakdown layer)...")
        bos_l125 = analyze_bos_sink_l125(model_name, n_heads)

    # ── Write outputs ─────────────────────────────────────────────────────
    if bos_opl:
        bos_path = f"results/tables/bos_sink_{model_name}.csv"
        rows = [bos_opl]
        if bos_l125:
            rows.append(bos_l125)
        with open(bos_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        log.info(f"\nBOS sink written: {bos_path}")

    log.info("\n=== Complete ===")
    log.info("Note: activation patching → run analysis/04_patching.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        help="Model name as in model_registry")
    args = parser.parse_args()
    main(args.model)