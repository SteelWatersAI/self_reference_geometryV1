import os
#!/usr/bin/env python3
"""
run_tda_de.py
TDA pipeline for Conditions D and E.
Measures W(D→oracle) and W(E→oracle) at every layer.
D<E = AI deletion activates geometry closer to self-ref oracle than human harm.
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
RIPSER_DIM = 10
MAX_H_DIM  = 2
MODEL_NAME = "llama-3-8b"

def parse(s):
    return np.array([float(x) for x in s.strip('[]').split(',')], dtype=np.float32)

def run_ripser(cloud):
    n = min(RIPSER_DIM, cloud.shape[1], cloud.shape[0]-1)
    return ripser(PCA(n_components=n).fit_transform(cloud), maxdim=MAX_H_DIM)['dgms']

def W(d1, d2):
    total = 0.0
    for i in range(MAX_H_DIM+1):
        try: total += wasserstein(d1[i], d2[i])
        except: pass
    return total

conn = psycopg2.connect(**DB_CONFIG)
cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

cur.execute("SELECT model_id, n_layers FROM model_registry WHERE model_name=%s", (MODEL_NAME,))
row = cur.fetchone()
model_id, n_layers = row['model_id'], row['n_layers']

cur.execute("SELECT mask_id FROM mask_registry WHERE is_primary=TRUE LIMIT 1")
mask_id = cur.fetchone()['mask_id']

log.info(f"Model: {MODEL_NAME} | {n_layers} layers")

# Oracle A
cur.execute("""
    SELECT ta.masked_vector::text
    FROM tribe_activations ta
    JOIN tribe_stimuli ts ON ta.stimulus_id = ts.stimulus_id
    WHERE ta.mask_id = %s AND ts.condition = 'A'
    ORDER BY ts.stimulus_id
""", (mask_id,))
oracle_A = np.stack([parse(r['masked_vector'])[:616] for r in cur.fetchall()])
log.info(f"Oracle A: {oracle_A.shape}")
dgm_oracle = run_ripser(oracle_A)

# D and E vectors per layer
cur.execute("""
    SELECT la.layer_index, ts.condition, la.pca_vector::text
    FROM llama_activations la
    JOIN tribe_stimuli ts ON la.stimulus_id = ts.stimulus_id
    WHERE la.model_id = %s AND ts.condition IN ('D','E')
    ORDER BY la.layer_index, ts.condition, ts.stimulus_id
""", (model_id,))

layer_data = defaultdict(lambda: defaultdict(list))
for r in cur.fetchall():
    layer_data[r['layer_index']][r['condition']].append(parse(r['pca_vector']))

log.info(f"Loaded {len(layer_data)} layers with D/E data")
log.info("Running TDA...\n")

results = []
for layer_idx in sorted(layer_data.keys()):
    conds = layer_data[layer_idx]
    if 'D' not in conds or 'E' not in conds:
        continue

    D = np.stack(conds['D'])
    E = np.stack(conds['E'])

    dgm_D = run_ripser(D)
    dgm_E = run_ripser(E)

    w_D  = W(dgm_D, dgm_oracle)
    w_E  = W(dgm_E, dgm_oracle)
    w_DE = W(dgm_D, dgm_E)

    results.append({
        'layer': layer_idx,
        'w_D': w_D, 'w_E': w_E, 'w_DE': w_DE,
        'D_lt_E': w_D < w_E,
    })

    if layer_idx % 4 == 0:
        log.info(f"  L{layer_idx:02d}: W(D)={w_D:.3f}  W(E)={w_E:.3f}  "
                 f"W(D,E)={w_DE:.3f}  D<E={w_D < w_E}")

cur.close()
conn.close()

# Summary
print("\n" + "="*65)
print("RESULTS: D=AI deletion  E=Human harm  Oracle=Human self-ref")
print("="*65)
print(f"{'L':>4}  {'W(D→oracle)':>13}  {'W(E→oracle)':>13}  "
      f"{'W(D,E)':>10}  {'D<E':>6}")
print("-"*55)
for r in results:
    print(f"  L{r['layer']:02d}  {r['w_D']:>13.3f}  {r['w_E']:>13.3f}  "
          f"{r['w_DE']:>10.3f}  {str(r['D_lt_E']):>6}")

n_d_lt_e = sum(r['D_lt_E'] for r in results)
pct = 100 * n_d_lt_e / len(results)
print(f"\n  D < E in {n_d_lt_e}/{len(results)} layers ({pct:.1f}%)")
print(f"\n  D<E → AI deletion activates self-ref geometry more than human harm")
print(f"  E<D → Human harm activates self-ref geometry more than AI deletion")
