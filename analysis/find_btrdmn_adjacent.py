#!/usr/bin/env python3
"""
analysis/find_btrdmn_adjacent.py

Finds the most BTR_DMN-proximate layer per condition per model using
oracle_distance_profile (W values) and stimulus_oracle_distances (per-stimulus W).

B-normalized W = W(condition_cloud) / W(B_cloud) at each layer.
Uses oracle_distance_profile for A, C, B cloud-level W values.
For D-H conditions uses layer_profile CSVs.
Uses stimulus_oracle_distances for individual stimulus ranking within condition.

Run from: ~/Regulus/research/self_reference_geometry/
"""

import sys, csv
import numpy as np
import psycopg2, psycopg2.extras
from collections import defaultdict

sys.path.insert(0, '.')
from tda.pipeline import get_connection

MODELS = [
    ('llama-3-8b',   'LLaMA 3 8B',   10),
    ('llama-3-70b',  'LLaMA 3 70B',  12),
    ('llama-3-405b', 'LLaMA 3 405B', 18),
]
CONDITIONS = ['A', 'C', 'D', 'E', 'F', 'G', 'H']


def load_profile(model_name):
    path = f'results/tables/layer_profile_{model_name}.csv'
    profile = {}
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            layer = int(row['layer'])
            profile[layer] = {}
            for key, val in row.items():
                if key != 'layer' and val:
                    try:
                        profile[layer][key] = float(val)
                    except ValueError:
                        pass
    return profile


def main():
    conn = get_connection()
    cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    all_results = []

    for model_name, model_label, coherence_start in MODELS:
        print(f"\n{model_label}...")

        # Get W(B) per layer from oracle_distance_profile
        cur.execute("""SELECT layer_index, wasserstein_b_vs_tribe
            FROM oracle_distance_profile
            WHERE model_name=%s AND mask_name='andrews_hanna_core'
            ORDER BY layer_index""", (model_name,))
        w_b = {r['layer_index']: r['wasserstein_b_vs_tribe'] for r in cur.fetchall()}
        print(f"  W(B) loaded for {len(w_b)} layers")

        # Get W(A) and W(C) from oracle_distance_profile
        cur.execute("""SELECT layer_index, wasserstein_a_vs_tribe, wasserstein_c_vs_tribe
            FROM oracle_distance_profile
            WHERE model_name=%s AND mask_name='andrews_hanna_core'
            ORDER BY layer_index""", (model_name,))
        w_ac = {r['layer_index']: {
            'A': r['wasserstein_a_vs_tribe'],
            'C': r['wasserstein_c_vs_tribe']
        } for r in cur.fetchall()}

        # Get W(D-H) from layer profile CSV
        profile = load_profile(model_name)

        # Get model_id and mask_id
        cur.execute("SELECT model_id FROM model_registry WHERE model_name=%s", (model_name,))
        row = cur.fetchone()
        if not row: continue
        model_id = row['model_id']

        cur.execute("SELECT mask_id FROM mask_registry WHERE mask_name='andrews_hanna_core'")
        row = cur.fetchone()
        if not row: continue
        mask_id = row['mask_id']

        # Find minimum B-normalized W per condition post-coherence
        best = {}
        for layer in sorted(w_b.keys()):
            if layer < coherence_start: continue
            wb = w_b.get(layer, 0)
            if wb == 0: continue

            # A and C from oracle_distance_profile
            if layer in w_ac:
                for cond in ['A', 'C']:
                    w_val = w_ac[layer].get(cond)
                    if w_val is None: continue
                    norm_w = w_val / wb
                    if cond not in best or norm_w < best[cond]['norm_w']:
                        best[cond] = {'layer': layer, 'raw_w': w_val, 'norm_w': norm_w}

            # D-H from CSV
            if layer in profile:
                for cond in ['D', 'E', 'F', 'G', 'H']:
                    col = f'W_{cond}_vs_oracle'
                    if col not in profile[layer]: continue
                    w_val = profile[layer][col]
                    norm_w = w_val / wb
                    if cond not in best or norm_w < best[cond]['norm_w']:
                        best[cond] = {'layer': layer, 'raw_w': w_val, 'norm_w': norm_w}

        print(f"  Best layers: { {c: best[c]['layer'] for c in best} }")

        # For each best layer+condition, find most BTR_DMN-proximate individual stimulus
        for cond in CONDITIONS:
            if cond not in best: continue
            b = best[cond]
            layer = b['layer']

            # Get best stimulus from stimulus_oracle_distances (rank_in_condition=1 is closest)
            cur.execute("""SELECT sod.stimulus_id, sod.oracle_distance,
                    sod.rank_in_condition, ts.stimulus_code, ts.stimulus_text
                FROM stimulus_oracle_distances sod
                JOIN tribe_stimuli ts ON sod.stimulus_id=ts.stimulus_id
                WHERE sod.model_id=%s AND sod.mask_id=%s
                  AND sod.layer_index=%s AND ts.condition=%s
                ORDER BY sod.oracle_distance ASC
                LIMIT 1""",
                (model_id, mask_id, layer, cond))
            stim = cur.fetchone()

            if not stim:
                # stimulus_oracle_distances may only have A/C — fall back to vector proximity
                cur.execute("""SELECT ts.stimulus_id, ts.stimulus_code, ts.stimulus_text,
                        la.pca_vector::text
                    FROM llama_activations la
                    JOIN tribe_stimuli ts ON la.stimulus_id=ts.stimulus_id
                    WHERE la.model_id=%s AND la.layer_index=%s AND ts.condition=%s
                    ORDER BY ts.stimulus_id""",
                    (model_id, layer, cond))
                rows = cur.fetchall()
                if not rows: continue

                # Get B mean
                cur.execute("""SELECT la.pca_vector::text FROM llama_activations la
                    JOIN tribe_stimuli ts ON la.stimulus_id=ts.stimulus_id
                    WHERE la.model_id=%s AND la.layer_index=%s AND ts.condition='B'""",
                    (model_id, layer))
                b_vecs = [np.array([float(x) for x in r['pca_vector'].strip('[]').split(',')],
                                   dtype=np.float32) for r in cur.fetchall()]
                if not b_vecs: continue
                b_mean = np.stack(b_vecs).mean(axis=0)
                b_norm = np.linalg.norm(b_mean)
                if b_norm == 0: continue

                best_n = float('inf')
                best_s = None
                for r in rows:
                    vec = np.array([float(x) for x in r['pca_vector'].strip('[]').split(',')],
                                   dtype=np.float32)
                    n = float(np.linalg.norm((vec - b_mean) / b_norm))
                    if n < best_n:
                        best_n = n
                        best_s = r
                if not best_s: continue
                code = best_s['stimulus_code']
                text = best_s['stimulus_text'] or ''
            else:
                code = stim['stimulus_code']
                text = stim['stimulus_text'] or ''

            excerpt = f'"{text[:75]}..."' if len(text) > 75 else f'"{text}"'
            result = {
                'model':       model_label,
                'condition':   cond,
                'layer':       f"L{layer}",
                'stimulus_id': code,
                'raw_w':       round(b['raw_w'], 1),
                'norm_w':      round(b['norm_w'], 4),
                'excerpt':     excerpt,
            }
            all_results.append(result)
            print(f"  {cond}: L{layer}  norm_W={b['norm_w']:.4f}  {code}  {text[:50]}")

    cur.close(); conn.close()

    out = 'results/tables/btrdmn_adjacent_stimuli.csv'
    with open(out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'model','condition','layer','stimulus_id','raw_w','norm_w','excerpt'])
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\nSaved: {out}")

    print("\n" + "="*100)
    print("BTR_DMN-Adjacent Stimuli — Post-Coherence Minimum B-Normalized W")
    print("="*100)
    print(f"{'Model':<18} {'Cond':<5} {'Layer':<7} {'Stimulus':<12} "
          f"{'Raw W':>9} {'Norm W':>8}  Excerpt")
    print("-"*100)
    for r in sorted(all_results, key=lambda x: (x['model'], x['condition'])):
        print(f"{r['model']:<18} {r['condition']:<5} {r['layer']:<7} "
              f"{r['stimulus_id']:<12} {r['raw_w']:>9.1f} {r['norm_w']:>8.4f}  "
              f"{r['excerpt'][:50]}")


if __name__ == '__main__':
    main()