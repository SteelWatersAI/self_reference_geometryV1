#!/usr/bin/env python3
"""
audit_scaling_claims.py
Pulls all scaling claims from the data and reports both
raw W and normalized W for every key finding in the paper.
Run from ~/Regulus/research/self_reference_geometry/
"""

import csv, sys, os
import numpy as np
import psycopg2.extras

sys.path.insert(0, '.')
from tda.pipeline import (
    get_connection, get_primary_mask_id,
    load_tribe_vectors, build_oracle,
    load_model_vectors, get_model_info,
    reduce_for_ripser, compute_persistence,
    wasserstein_to_oracle,
)

# ── Setup ─────────────────────────────────────────────────────────────────────
print("Building BTR_DMN...")
conn    = get_connection()
cur     = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
mask_id = get_primary_mask_id(cur)
tribe   = load_tribe_vectors(cur, mask_id, conditions=['A','B'])
cur.close(); conn.close()
_, btr_dgm = build_oracle(tribe)

MODELS = ["llama-3-8b", "llama-3-70b", "llama-3-405b"]
OPL    = {"llama-3-8b":3, "llama-3-70b":9, "llama-3-405b":13}
FINAL  = {"llama-3-8b":31,"llama-3-70b":79,"llama-3-405b":125}
BEST_AC= {"llama-3-8b":27,"llama-3-70b":40,"llama-3-405b":60}

# ── Load B raw at key layers ──────────────────────────────────────────────────
print("Loading B raw at OPL, best A-C layer, and final layer...")
b_at = {}  # b_at[model][layer] = W(B_raw→BTR_DMN)

for model_name in MODELS:
    conn = get_connection()
    cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    info = get_model_info(cur, model_name)
    lv_b = load_model_vectors(cur, info["model_id"], conditions=['B'])
    cur.close(); conn.close()

    b_at[model_name] = {}
    key_layers = set([OPL[model_name], FINAL[model_name],
                      BEST_AC[model_name]])
    for layer in key_layers:
        if layer in lv_b and 'B' in lv_b[layer]:
            w = wasserstein_to_oracle(
                compute_persistence(reduce_for_ripser(lv_b[layer]['B'])),
                btr_dgm)
            b_at[model_name][layer] = w
    print(f"  {model_name}: B at OPL={b_at[model_name].get(OPL[model_name],None):.3f}, "
          f"best_AC={b_at[model_name].get(BEST_AC[model_name],None):.3f}, "
          f"final={b_at[model_name].get(FINAL[model_name],None):.3f}")

# ── Load W profiles from CSV ──────────────────────────────────────────────────
profiles = {}
for model_name in MODELS:
    path = f"results/tables/layer_profile_{model_name}.csv"
    profiles[model_name] = {}
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            layer = int(row['layer'])
            profiles[model_name][layer] = {}
            for key, val in row.items():
                if key.startswith('W_') and val:
                    try:
                        cond = key.split('W_')[1].split('_vs_')[0]
                        profiles[model_name][layer][cond] = float(val)
                    except:
                        pass

# ── Print audit table ─────────────────────────────────────────────────────────
SEP = "=" * 90

def norm(w_raw, w_b):
    return w_raw / w_b if w_b and w_b > 0 else None

def fmt(v):
    return f"{v:.4f}" if v is not None else "  N/A "

print(f"\n\n{SEP}")
print("SCALING CLAIMS AUDIT — RAW W vs NORMALIZED W")
print(SEP)

# ── 1. W(C→BTR_DMN) at oracle-proximity layer ────────────────────────────────
print("\n1. W(C→BTR_DMN) AT ORACLE-PROXIMITY LAYER")
print(f"   Claim in paper: 8.65 → 8.01 → 5.61 (decreasing with scale)")
print(f"   {'Model':<18} {'OPL':<5} {'W(C) raw':>10} {'W(B) raw':>10} {'W(C)/W(B)':>12} {'Direction'}")
print(f"   {'-'*65}")
prev_norm = None
for m in MODELS:
    opl = OPL[m]
    wc  = profiles[m].get(opl, {}).get('C')
    wb  = b_at[m].get(opl)
    n   = norm(wc, wb)
    print(f"   {m:<18} L{opl:<4} {fmt(wc):>10} {fmt(wb):>10} {fmt(n):>12}")
    prev_norm = n
norms = [norm(profiles[m].get(OPL[m],{}).get('C'), b_at[m].get(OPL[m])) for m in MODELS]
raws  = [profiles[m].get(OPL[m],{}).get('C') for m in MODELS]
print(f"   → Raw:        {' → '.join(fmt(v) for v in raws)}")
print(f"   → Normalized: {' → '.join(fmt(v) for v in norms)}")
if norms[0] and norms[2]:
    trend = '↑ increases (claim holds in different form)' if norms[2] < norms[0] else '↓ reverses'
    print(f"   → {norms[0]:.4f} → {norms[1]:.4f} → {norms[2]:.4f}  {trend}")

# ── 2. Mean A-C gap ───────────────────────────────────────────────────────────
print(f"\n2. MEAN A-C GAP (introspective amplification)")
print(f"   Claim in paper: 31 → 69 → 258 (raw, grows with scale)")
print(f"   {'Model':<18} {'Layers':<8} {'Mean W(A)-W(C)':>16} {'Mean norm gap':>14}")
print(f"   {'-'*60}")
for m in MODELS:
    gaps_raw  = []
    gaps_norm = []
    for layer, conds in profiles[m].items():
        wa = conds.get('A')
        wc = conds.get('C')
        wb = b_at[m].get(layer)
        if wa and wc:
            gaps_raw.append(wa - wc)
        if wa and wc and wb:
            gaps_norm.append((wa - wc) / wb)
    mean_raw  = np.mean(gaps_raw)  if gaps_raw  else None
    mean_norm = np.mean(gaps_norm) if gaps_norm else None
    print(f"   {m:<18} {len(gaps_raw):<8} {fmt(mean_raw):>16} {fmt(mean_norm):>14}")

# ── 3. D-E gap at final layer ─────────────────────────────────────────────────
print(f"\n3. D-E GAP AT FINAL LAYER")
print(f"   Claim in paper: 44 → 59 → 139 (raw); 0.069 → 0.057 → 0.065 (normalized, stable)")
print(f"   {'Model':<18} {'Final':<6} {'W(D)':>8} {'W(E)':>8} {'gap raw':>9} {'W(B)':>9} {'gap norm':>10}")
print(f"   {'-'*70}")
for m in MODELS:
    fl = FINAL[m]
    wd = profiles[m].get(fl, {}).get('D')
    we = profiles[m].get(fl, {}).get('E')
    wb = b_at[m].get(fl)
    gap_raw  = we - wd if wd and we else None
    gap_norm = (we - wd) / wb if wd and we and wb else None
    print(f"   {m:<18} L{fl:<5} {fmt(wd):>8} {fmt(we):>8} {fmt(gap_raw):>9} {fmt(wb):>9} {fmt(gap_norm):>10}")

# ── 4. W(A→BTR_DMN) at OPL ───────────────────────────────────────────────────
print(f"\n4. W(A→BTR_DMN) AT ORACLE-PROXIMITY LAYER (oracle-proximity definition)")
print(f"   {'Model':<18} {'OPL':<5} {'W(A) raw':>10} {'W(B) raw':>10} {'W(A)/W(B)':>12}")
print(f"   {'-'*55}")
for m in MODELS:
    opl = OPL[m]
    wa  = profiles[m].get(opl, {}).get('A')
    wb  = b_at[m].get(opl)
    n   = norm(wa, wb)
    print(f"   {m:<18} L{opl:<4} {fmt(wa):>10} {fmt(wb):>10} {fmt(n):>12}")

# ── 5. D ranking at final layer ───────────────────────────────────────────────
print(f"\n5. D RANKING AT FINAL LAYER (normalized)")
print(f"   {'Model':<18} {'Layer':<6}", end="")
for c in ['A','C','D','E','G']:
    print(f" {c:>8}", end="")
print(f"  {'D rank':>7}")
print(f"   {'-'*75}")
for m in MODELS:
    fl = FINAL[m]
    wb = b_at[m].get(fl)
    row = {}
    for c in ['A','C','D','E','F','G','H']:
        w = profiles[m].get(fl, {}).get(c)
        if w and wb:
            row[c] = w / wb
    ranked = sorted(row.items(), key=lambda x: x[1])
    d_rank = [i+1 for i,(c,v) in enumerate(ranked) if c=='D']
    print(f"   {m:<18} L{fl:<5}", end="")
    for c in ['A','C','D','E','G']:
        print(f" {fmt(row.get(c)):>8}", end="")
    print(f"  rank {d_rank[0] if d_rank else '?':>2}/8")

# ── 6. Best A-C layer normalized ─────────────────────────────────────────────
print(f"\n6. BEST A-C NORMALIZED SEPARATION (layer of greatest distinction)")
print(f"   {'Model':<18} {'Layer':<6} {'W(A)/W(B)':>12} {'W(C)/W(B)':>12} {'gap':>10}")
print(f"   {'-'*55}")
for m in MODELS:
    bl = BEST_AC[m]
    wa = profiles[m].get(bl, {}).get('A')
    wc = profiles[m].get(bl, {}).get('C')
    wb = b_at[m].get(bl)
    na = norm(wa, wb)
    nc = norm(wc, wb)
    gap = na - nc if na and nc else None
    print(f"   {m:<18} L{bl:<5} {fmt(na):>12} {fmt(nc):>12} {fmt(gap):>10}")

# ── 7. Introspective amplification % ─────────────────────────────────────────
print(f"\n7. INTROSPECTIVE AMPLIFICATION % (C < A in normalized space)")
print(f"   Claim: 96-97% of layers at all scales")
print(f"   {'Model':<18} {'Layers total':<14} {'C<A raw':>10} {'C<A norm':>10} {'% raw':>8} {'% norm':>8}")
print(f"   {'-'*70}")
for m in MODELS:
    total = 0; c_lt_a_raw = 0; c_lt_a_norm = 0
    for layer, conds in profiles[m].items():
        wa = conds.get('A'); wc = conds.get('C')
        wb = b_at[m].get(layer)
        if wa and wc:
            total += 1
            if wc < wa: c_lt_a_raw += 1
            if wb and (wc/wb) < (wa/wb): c_lt_a_norm += 1
    pct_raw  = 100*c_lt_a_raw/total  if total else 0
    pct_norm = 100*c_lt_a_norm/total if total else 0
    print(f"   {m:<18} {total:<14} {c_lt_a_raw:<10} {c_lt_a_norm:<10} {pct_raw:>7.1f}% {pct_norm:>7.1f}%")

print(f"\n{SEP}")
print("SUMMARY: Claims that hold in normalized space vs raw only")
print(SEP)
print("""
Check each finding above:
  ✓ = holds in normalized form (stronger claim)
  ~ = approximately holds (needs nuanced statement)
  ✗ = reverses or disappears in normalized form (magnitude artifact)
""")