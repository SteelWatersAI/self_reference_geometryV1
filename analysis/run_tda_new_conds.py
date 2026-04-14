import os
#!/usr/bin/env python3
"""
run_tda_new_conds.py  (v2 — corrected oracle)
TDA pipeline for extended conditions D, E, F, G, H.

METHODOLOGY (consistent with run_tda.py):
  Oracle:  tribe_A_vs_B — persistence diagram of TRIBE Condition A vectors
           with Condition B mean subtracted. Captures the topological shape
           of human self-reference ABOVE objective content baseline.

  Model:   For each condition X at each layer, compute X_vs_B:
           model Condition X vectors with model Condition B mean subtracted.
           Then measure W(X_vs_B → tribe_A_vs_B).

  This asks the same question the original study asked for Conditions A and C:
  how similar is this condition's signal above objective baseline to the
  biological self-reference signal above objective baseline?

WHAT CHANGED FROM v1:
  v1 compared raw condition clouds against raw oracle Condition A.
  v2 compares X_vs_B contrast clouds against tribe_A_vs_B contrast oracle.
  This is consistent with how run_tda.py computes the original A/B/C results.

Run on Regulus after import_activations.py is complete for all three models.
Usage:
    # edit MODEL_NAME below then run
    python3 run_tda_new_conds.py
    python3 run_tda_new_conds.py 2>&1 | tee ~/Regulus/research/tribe_topology_study/outputs/tda_new_conds_405b.txt
"""
import logging
import numpy as np
import psycopg2
import psycopg2.extras
from collections import defaultdict
from sklearn.decomposition import PCA
from ripser import ripser
from persim import wasserstein

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)

DB_CONFIG = {"host":"localhost","port":5432,
             "dbname":   os.getenv("DB_NAME", "self_reference_geometry"),"user":     os.getenv("DB_USER", ""),"password": os.getenv("DB_PASSWORD", "")}

# ── CONFIG — change this per run ──────────────────────────────────────────────
MODEL_NAME = "gemma-2-9b"
NEW_CONDS  = ['D','E','F','G','H']
RIPSER_DIM = 10
MAX_H_DIM  = 2

# ── Helpers ───────────────────────────────────────────────────────────────────

def parse(s):
    return np.array([float(x) for x in s.strip('[]').split(',')], dtype=np.float32)

def contrast_vectors(vecs_a, vecs_b):
    """Subtract mean of vecs_b from each vector in vecs_a."""
    mean_b = np.mean(vecs_b, axis=0, keepdims=True)
    return vecs_a - mean_b

def run_ripser(cloud):
    n = min(RIPSER_DIM, cloud.shape[1], cloud.shape[0]-1)
    return ripser(PCA(n_components=n).fit_transform(cloud), maxdim=MAX_H_DIM)['dgms']

def W(d1, d2):
    total = 0.0
    for i in range(MAX_H_DIM+1):
        try: total += wasserstein(d1[i], d2[i])
        except: pass
    return total

# ── Connect ───────────────────────────────────────────────────────────────────

conn = psycopg2.connect(**DB_CONFIG)
cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

cur.execute("SELECT model_id, n_layers FROM model_registry WHERE model_name=%s",
            (MODEL_NAME,))
row = cur.fetchone()
model_id, n_layers = row['model_id'], row['n_layers']

cur.execute("SELECT mask_id FROM mask_registry WHERE is_primary=TRUE LIMIT 1")
mask_id = cur.fetchone()['mask_id']

log.info(f"Model: {MODEL_NAME} | {n_layers} layers | mask_id={mask_id}")

# ── Build tribe_A_vs_B oracle ─────────────────────────────────────────────────
# Load raw TRIBE oracle vectors for conditions A and B
# Compute A_vs_B contrast (A with B mean subtracted)
# Run Ripser on the contrast cloud to get the oracle persistence diagram
# This matches exactly what run_tda.py does for the original study

log.info("Building tribe_A_vs_B oracle...")

cur.execute("""
    SELECT ts.condition, ta.masked_vector::text
    FROM tribe_activations ta
    JOIN tribe_stimuli ts ON ta.stimulus_id = ts.stimulus_id
    WHERE ta.mask_id = %s AND ts.condition IN ('A','B')
    ORDER BY ts.condition, ts.stimulus_id
""", (mask_id,))
rows = cur.fetchall()

tribe = {'A':[], 'B':[]}
for r in rows:
    tribe[r['condition']].append(parse(r['masked_vector'])[:616])
tribe = {c: np.stack(v) for c,v in tribe.items()}

log.info(f"  Tribe A: {tribe['A'].shape}  Tribe B: {tribe['B'].shape}")

# A_vs_B contrast — same as contrast_vectors(tribe['A'], tribe['B'])
tribe_A_vs_B = contrast_vectors(tribe['A'], tribe['B'])
log.info(f"  tribe_A_vs_B contrast cloud: {tribe_A_vs_B.shape}")

dgm_oracle = run_ripser(tribe_A_vs_B)
log.info(f"  Oracle persistence diagram computed")

# ── Load model vectors for all conditions ─────────────────────────────────────
# Load B along with new conditions — needed for contrast computation

log.info(f"\nLoading model vectors for conditions B + {NEW_CONDS}...")

all_conds_needed = ['B'] + NEW_CONDS

cur.execute("""
    SELECT la.layer_index, ts.condition, la.pca_vector::text
    FROM llama_activations la
    JOIN tribe_stimuli ts ON la.stimulus_id = ts.stimulus_id
    WHERE la.model_id = %s AND ts.condition = ANY(%s)
    ORDER BY la.layer_index, ts.condition, ts.stimulus_id
""", (model_id, all_conds_needed))

layer_data = defaultdict(lambda: defaultdict(list))
for r in cur.fetchall():
    layer_data[r['layer_index']][r['condition']].append(parse(r['pca_vector']))

log.info(f"Loaded {len(layer_data)} layers")
log.info(f"Conditions found: {set(c for ld in layer_data.values() for c in ld.keys())}")

# Verify B is present at all layers (needed for contrasts)
missing_B = [l for l in range(n_layers) if 'B' not in layer_data.get(l, {})]
if missing_B:
    log.warning(f"Condition B missing at {len(missing_B)} layers: {missing_B[:5]}")
else:
    log.info("Condition B present at all layers — contrasts will be computed correctly")

# ── Run TDA with contrast oracle ──────────────────────────────────────────────

log.info(f"\nRunning TDA (X_vs_B contrasts against tribe_A_vs_B oracle)...")
log.info(f"{'Layer':>6}  " + "  ".join(f"{c+'_vs_B':>12}" for c in NEW_CONDS))
log.info("-" * 75)

results = {}  # results[layer][cond] = W distance

for layer_idx in sorted(layer_data.keys()):
    conds = layer_data[layer_idx]

    # Need B to compute contrasts
    if 'B' not in conds:
        continue

    B_vecs = np.stack(conds['B'])
    results[layer_idx] = {}

    for cond in NEW_CONDS:
        if cond not in conds:
            continue

        X_vecs = np.stack(conds[cond])

        # Compute X_vs_B contrast — subtract B mean from X vectors
        X_vs_B = contrast_vectors(X_vecs, B_vecs)

        # Run Ripser on contrast cloud
        dgm_X = run_ripser(X_vs_B)

        # Measure W against tribe_A_vs_B oracle
        results[layer_idx][cond] = W(dgm_X, dgm_oracle)

    if layer_idx % 5 == 0:
        vals = "  ".join(
            f"{results[layer_idx].get(c, 0):>12.3f}"
            for c in NEW_CONDS
        )
        log.info(f"  L{layer_idx:03d}  {vals}")

cur.close()
conn.close()

# ── Results table ─────────────────────────────────────────────────────────────

print("\n" + "="*75)
print(f"RESULTS — {MODEL_NAME} | W(X_vs_B → tribe_A_vs_B oracle)")
print("Methodology: contrast vectors (X minus B mean) vs oracle contrast")
print("="*75)
header = f"{'L':>4}  " + "  ".join(f"{c:>10}" for c in NEW_CONDS)
print(header)
print("-"*60)

for layer_idx in sorted(results.keys()):
    row_str = f"  L{layer_idx:02d}  "
    row_str += "  ".join(
        f"{results[layer_idx].get(c, 0):>10.3f}"
        for c in NEW_CONDS
    )
    print(row_str)

# Final layer summary
final = n_layers - 1
print(f"\n  Final layer L{final}:")
final_vals = []
for cond in NEW_CONDS:
    if final in results and cond in results[final]:
        v = results[final][cond]
        final_vals.append((cond, v))
        print(f"    {cond}: {v:.3f}")

# Ordering
final_vals.sort(key=lambda x: x[1])
print(f"\n  Ordering at L{final} (closest→furthest from oracle):")
print(f"  " + " < ".join(f"{c}({v:.1f})" for c,v in final_vals))

# D-E gap
d_val = results[final].get('D') if final in results else None
e_val = results[final].get('E') if final in results else None
if d_val and e_val:
    print(f"\n  D-E gap at L{final}: {e_val - d_val:.3f}")
    print(f"  D < E: {d_val < e_val}")

# D rank 1 check
if final_vals:
    print(f"\n  D is rank 1 at final layer: {final_vals[0][0] == 'D'}")

# D < E count across all layers
d_lt_e_layers = sum(
    1 for l in results
    if results[l].get('D', 999) < results[l].get('E', 0)
)
total_layers = sum(1 for l in results if 'D' in results[l] and 'E' in results[l])
print(f"  D < E in {d_lt_e_layers}/{total_layers} layers "
      f"({100*d_lt_e_layers/total_layers:.1f}%)")

print("="*75)
