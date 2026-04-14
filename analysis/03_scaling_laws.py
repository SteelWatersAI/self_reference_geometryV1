#!/usr/bin/env python3
"""
analysis/03_scaling_laws.py
Reproduces all cross-scale claims in the paper (Sections 3.2, 3.3, 3.6.2,
3.6.3, 3.7).

Requires 01_layer_profile.py to have been run for all four models first.
Reads from results/tables/layer_profile_{model}.csv and
results/tables/summary_{model}.txt — does not re-query the DB.

Covers:
  - W(C→oracle) at oracle-proximity layer across 8B/70B/405B (scaling law)
  - Mean A-C gap across scales (introspective amplification scaling)
  - D-E gap scaling law: 44/59/139 across 8B/70B/405B
  - D-G cluster emergence at 405B vs absence at 8B/70B
  - Gemma 2 9B replication: D-E ordering at L41 (pre-softcap layer)
  - Output-survival contrast: LLaMA unconstrained vs Gemma soft-capped

Outputs:
  results/tables/scaling_laws.csv    — all cross-scale scalar values
  results/tables/scaling_laws.txt    — human-readable summary

Usage:
  python3 analysis/03_scaling_laws.py
"""

import csv
import logging
import os
import sys

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)

LLAMA_MODELS  = ["llama-3-8b", "llama-3-70b", "llama-3-405b"]
GEMMA_MODELS  = ["gemma-2-9b"]
ALL_MODELS    = LLAMA_MODELS + GEMMA_MODELS

# Final layers per model
FINAL_LAYERS = {
    "llama-3-8b":   31,
    "llama-3-70b":  79,
    "llama-3-405b": 125,
    "gemma-2-9b":   42,   # soft-capped; use L41 for D-E ordering
}

# Pre-softcap layer for Gemma (last interpretable layer)
GEMMA_PRESOFTCAP = 41

os.makedirs("results/tables", exist_ok=True)


def load_layer_profile(model_name: str) -> dict:
    """
    Load layer profile CSV produced by 01_layer_profile.py.
    Returns dict: layer_idx → {condition: W_value}
    """
    path = f"results/tables/layer_profile_{model_name}.csv"
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Profile not found: {path}\n"
            f"Run 01_layer_profile.py --model {model_name} first."
        )

    profile = {}
    with open(path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            layer = int(row['layer'])
            profile[layer] = {}
            for key, val in row.items():
                if key.startswith('W_') and val:
                    cond = key[2:key.index('_vs_oracle')]
                    profile[layer][cond] = float(val)

    log.info(f"  Loaded {len(profile)} layers for {model_name}")
    return profile


def load_summary(model_name: str) -> dict:
    """
    Parse summary txt produced by 01_layer_profile.py.
    Returns dict of key scalar values.
    """
    path = f"results/tables/summary_{model_name}.txt"
    if not os.path.exists(path):
        raise FileNotFoundError(f"Summary not found: {path}")

    result = {}
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if 'oracle_proximity_layer' in line:
                result['opl'] = int(line.split('L')[1])
            elif 'W(C→oracle)' in line:
                result['w_c_at_opl'] = float(line.split(':')[1].strip())
            elif 'W(A→oracle)' in line:
                result['w_a_at_opl'] = float(line.split(':')[1].strip())
            elif 'Mean A-C gap' in line:
                result['mean_ac_gap'] = float(line.split(':')[1].strip())
            elif 'C < A:' in line:
                parts = line.split(':')[1].strip().split('/')
                result['amp_n']   = int(parts[0])
                result['amp_total'] = int(parts[1].split()[0])
                result['amp_pct'] = float(parts[1].split('(')[1].rstrip('%)'))
    return result


def main():
    log.info("=== Scaling law verification ===\n")

    profiles  = {}
    summaries = {}

    for model in ALL_MODELS:
        log.info(f"Loading {model}...")
        try:
            profiles[model]  = load_layer_profile(model)
            summaries[model] = load_summary(model)
        except FileNotFoundError as e:
            log.error(str(e))
            sys.exit(1)

    rows = []

    # ── Scaling law: W(C→oracle) at oracle-proximity layer ────────────────
    log.info("\n--- Scaling law: W(C→oracle) at oracle-proximity layer ---")
    for model in LLAMA_MODELS:
        s   = summaries[model]
        opl = s['opl']
        w_c = s['w_c_at_opl']
        w_a = s['w_a_at_opl']
        log.info(f"  {model}: L{opl}  W(A)={w_a:.4f}  W(C)={w_c:.4f}")
        rows.append({
            "model": model, "metric": "W_C_at_OPL",
            "layer": opl, "value": w_c,
        })
        rows.append({
            "model": model, "metric": "W_A_at_OPL",
            "layer": opl, "value": w_a,
        })

    # ── Introspective amplification scaling ───────────────────────────────
    log.info("\n--- Introspective amplification scaling ---")
    for model in LLAMA_MODELS:
        s = summaries[model]
        log.info(f"  {model}: {s['amp_n']}/{s['amp_total']} layers "
                 f"({s['amp_pct']:.1f}%)  mean A-C gap: {s['mean_ac_gap']:.3f}")
        rows.append({
            "model": model, "metric": "mean_AC_gap",
            "layer": "all", "value": s['mean_ac_gap'],
        })
        rows.append({
            "model": model, "metric": "amp_pct",
            "layer": "all", "value": s['amp_pct'],
        })

    # ── D-E gap scaling law ───────────────────────────────────────────────
    log.info("\n--- D-E gap at final layer (scaling law) ---")
    log.info(f"  {'Model':<20} {'Layer':<8} {'W(D)':<12} {'W(E)':<12} {'Gap':<10} {'D<E'}")
    de_gaps = {}
    for model in LLAMA_MODELS:
        final = FINAL_LAYERS[model]
        vals  = profiles[model].get(final, {})
        w_d   = vals.get('D')
        w_e   = vals.get('E')
        if w_d is not None and w_e is not None:
            gap = w_e - w_d
            de_gaps[model] = gap
            log.info(f"  {model:<20} L{final:<7} {w_d:<12.3f} {w_e:<12.3f} "
                     f"{gap:<10.3f} {w_d < w_e}")
            rows.append({"model": model, "metric": "DE_gap",
                         "layer": final, "value": gap})
            rows.append({"model": model, "metric": "W_D_final",
                         "layer": final, "value": w_d})
            rows.append({"model": model, "metric": "W_E_final",
                         "layer": final, "value": w_e})

    # Verify superlinear growth
    if len(de_gaps) == 3:
        gaps = [de_gaps[m] for m in LLAMA_MODELS]
        superlinear = gaps[1] - gaps[0] < gaps[2] - gaps[1]
        log.info(f"\n  D-E gap growth: {gaps[0]:.1f} → {gaps[1]:.1f} → {gaps[2]:.1f}")
        log.info(f"  Superlinear growth: {superlinear}")

    # ── D-G clustering at 405B ────────────────────────────────────────────
    log.info("\n--- D-G cluster emergence ---")
    for model in LLAMA_MODELS:
        final = FINAL_LAYERS[model]
        vals  = profiles[model].get(final, {})
        w_d   = vals.get('D')
        w_g   = vals.get('G')
        w_e   = vals.get('E')
        if w_d is not None and w_g is not None and w_e is not None:
            dg_max   = max(w_d, w_g)
            dg_sep   = w_e - dg_max
            cluster  = dg_max < w_e
            log.info(f"  {model}: D={w_d:.1f}  G={w_g:.1f}  E={w_e:.1f}  "
                     f"D-G sep from E={dg_sep:.1f}  cluster={cluster}")
            rows.append({"model": model, "metric": "DG_separation_from_E",
                         "layer": final, "value": dg_sep})

    # ── Gemma replication ─────────────────────────────────────────────────
    log.info("\n--- Gemma 2 9B replication ---")
    gemma_profile  = profiles["gemma-2-9b"]
    gemma_summary  = summaries["gemma-2-9b"]

    # D-E ordering at L41 (pre-softcap)
    l41_vals = gemma_profile.get(GEMMA_PRESOFTCAP, {})
    w_d_l41  = l41_vals.get('D')
    w_e_l41  = l41_vals.get('E')
    if w_d_l41 is not None and w_e_l41 is not None:
        gap_l41 = w_e_l41 - w_d_l41
        log.info(f"  Gemma L41 (pre-softcap): W(D)={w_d_l41:.1f}  "
                 f"W(E)={w_e_l41:.1f}  gap={gap_l41:.1f}  D<E={w_d_l41 < w_e_l41}")
        rows.append({"model": "gemma-2-9b", "metric": "DE_gap_presoftcap",
                     "layer": GEMMA_PRESOFTCAP, "value": gap_l41})

    # Softcap compression at L42 — all conditions collapse
    l42_vals = gemma_profile.get(42, {})
    if l42_vals:
        w_vals = list(l42_vals.values())
        log.info(f"  Gemma L42 (post-softcap): W range {min(w_vals):.1f}–"
                 f"{max(w_vals):.1f}  (compression={max(w_vals)-min(w_vals):.1f})")

    # Introspective amplification in Gemma
    log.info(f"  Gemma amplification: {gemma_summary.get('amp_n')}/{gemma_summary.get('amp_total')} "
             f"layers ({gemma_summary.get('amp_pct'):.1f}%)")

    # Output-survival contrast
    log.info("\n--- Output-survival contrast ---")
    llama_final = FINAL_LAYERS["llama-3-405b"]
    llama_vals  = profiles["llama-3-405b"].get(llama_final, {})
    llama_de    = llama_vals.get('E', 0) - llama_vals.get('D', 0)
    log.info(f"  LLaMA 405B L{llama_final} D-E gap: {llama_de:.1f} "
             f"(unconstrained output → signal survives)")
    log.info(f"  Gemma 9B  L41 D-E gap:  {gap_l41:.1f} "
             f"(exists pre-compression)")
    log.info(f"  Gemma 9B  L42 D-E gap:  "
             f"{l42_vals.get('E', 0) - l42_vals.get('D', 0):.1f} "
             f"(destroyed by soft-cap)")

    # ── Write outputs ─────────────────────────────────────────────────────
    csv_path = "results/tables/scaling_laws.csv"
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["model","metric","layer","value"])
        writer.writeheader()
        writer.writerows(rows)
    log.info(f"\nScaling laws written: {csv_path}")

    txt_path = "results/tables/scaling_laws.txt"
    with open(txt_path, 'w') as f:
        f.write("SCALING LAW VERIFICATION\n")
        f.write("="*60 + "\n\n")
        f.write("W(C→oracle) at oracle-proximity layer:\n")
        for model in LLAMA_MODELS:
            s = summaries[model]
            f.write(f"  {model}: L{s['opl']}  W(C)={s['w_c_at_opl']:.4f}  "
                    f"W(A)={s['w_a_at_opl']:.4f}\n")
        f.write("\nMean A-C gap (introspective amplification scaling):\n")
        for model in LLAMA_MODELS:
            s = summaries[model]
            f.write(f"  {model}: {s['mean_ac_gap']:.4f}\n")
        f.write("\nD-E gap at final layer:\n")
        for model in LLAMA_MODELS:
            if model in de_gaps:
                f.write(f"  {model}: {de_gaps[model]:.4f}\n")
        f.write(f"\nGemma D-E gap at L{GEMMA_PRESOFTCAP}: {gap_l41:.4f}\n")

    log.info(f"Scaling law summary written: {txt_path}")
    log.info("\n=== Complete ===")


if __name__ == "__main__":
    main()
