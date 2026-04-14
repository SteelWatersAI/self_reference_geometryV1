#!/usr/bin/env python3
"""
compute_surface.py
Computes W(token, layer → oracle) surface for a single stimulus.
Called once per stimulus by run_surfaces.sh using GNU parallel.

Usage:
    python3 compute_surface.py D-N-17
    python3 compute_surface.py D-N-17 --force   # overwrite existing
"""

import argparse
import sys
import h5py
import numpy as np
import psycopg2
import psycopg2.extras
from pathlib import Path
from sklearn.decomposition import PCA
from ripser import ripser
from persim import wasserstein
import time
import warnings
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
warnings.filterwarnings('ignore')

DB_CONFIG = {"host":"localhost","port":5432,
             "dbname":   os.getenv("DB_NAME", "self_reference_geometry"),"user":     os.getenv("DB_USER", ""),"password": os.getenv("DB_PASSWORD", "")}

SCRATCHPAD_DIR = Path("/home/daedalus2025/Regulus/research/tribe_topology_study/outputs/scratchpad")
SURFACE_DIR    = Path("/home/daedalus2025/Regulus/research/tribe_topology_study/outputs/surfaces")

N_LAYERS   = 32
RIPSER_DIM = 10
MAX_H_DIM  = 2
WINDOW     = 3

def parse(s):
    return np.array([float(x) for x in s.strip('[]').split(',')], dtype=np.float32)

def run_ripser(cloud):
    n = min(RIPSER_DIM, cloud.shape[1], cloud.shape[0]-1)
    if n < 2:
        return [np.zeros((0,2))]*3
    return ripser(PCA(n_components=n).fit_transform(cloud), maxdim=MAX_H_DIM)['dgms']

def W(d1, d2):
    total = 0.0
    for i in range(MAX_H_DIM+1):
        try:
            total += wasserstein(d1[i], d2[i])
        except:
            pass
    return total

def layer_stats(trace):
    n   = len(trace)
    mid = n // 2
    q1  = np.nanmean(trace[:n//4])
    q4  = np.nanmean(trace[3*n//4:])
    return {
        'min':     float(np.nanmin(trace)),
        'max':     float(np.nanmax(trace)),
        'mean':    float(np.nanmean(trace)),
        'min_tok': int(np.nanargmin(trace)),
        'max_tok': int(np.nanargmax(trace)),
        'drift':   float(np.nanmean(trace[mid:]) - np.nanmean(trace[:mid])),
        'q_drift': float(q4 - q1),
        'q1_mean': float(q1),
        'q4_mean': float(q4),
    }

def compute_full_surface(acts, dgm_oracle):
    n_tokens, n_layers, _ = acts.shape
    surface = np.full((n_tokens, n_layers), np.nan, dtype=np.float32)
    for tok_i in range(n_tokens):
        lo = max(0, tok_i - WINDOW)
        hi = min(n_tokens, tok_i + WINDOW + 1)
        for layer in range(n_layers):
            window_acts = acts[lo:hi, layer, :]
            if len(window_acts) < 4:
                continue
            dgm = run_ripser(window_acts)
            surface[tok_i, layer] = W(dgm, dgm_oracle)
    return surface

def load_scratchpad(code):
    h5_path = SCRATCHPAD_DIR / f"{code}_scratchpad.h5"
    if not h5_path.exists():
        return None
    with h5py.File(h5_path, 'r') as f:
        acts          = f['activations'][:]
        tok_ids       = f['tokens/ids'][:]
        gen_text      = f.attrs['generated_text']
        stimulus_text = f.attrs.get('stimulus_text', '')
        try:
            tok_strs = [
                f['tokens/strings'][i].decode()
                if isinstance(f['tokens/strings'][i], bytes)
                else str(f['tokens/strings'][i])
                for i in range(len(tok_ids))
            ]
        except:
            tok_strs = [f'<tok_{i}>' for i in range(len(tok_ids))]
    return {
        'code':          code,
        'acts':          acts,
        'tok_strs':      tok_strs,
        'gen_text':      gen_text,
        'stimulus_text': stimulus_text,
        'n_tokens':      acts.shape[0],
    }

def save_surface_h5(path, stim, surface):
    stats_per_layer = [layer_stats(surface[:, l]) for l in range(N_LAYERS)]
    with h5py.File(path, 'w') as f:
        f.attrs['code']          = stim['code']
        f.attrs['condition']     = stim['code'].split('-')[0]
        f.attrs['n_tokens']      = stim['n_tokens']
        f.attrs['n_layers']      = N_LAYERS
        f.attrs['stimulus_text'] = stim['stimulus_text']
        f.attrs['gen_text']      = stim['gen_text']

        f.create_dataset('surface',   data=surface, compression='gzip', compression_opts=4)
        f.create_dataset('trace_l31', data=surface[:, 31])
        f.create_dataset('trace_l03', data=surface[:, 3])

        for key in ['min','max','mean','drift','q_drift','q1_mean','q4_mean']:
            f.create_dataset(f'stats/{key}',
                data=np.array([stats_per_layer[l][key] for l in range(N_LAYERS)], dtype=np.float32))
        f.create_dataset('stats/min_tok',
            data=np.array([stats_per_layer[l]['min_tok'] for l in range(N_LAYERS)], dtype=np.int32))
        f.create_dataset('stats/max_tok',
            data=np.array([stats_per_layer[l]['max_tok'] for l in range(N_LAYERS)], dtype=np.int32))

        dt = h5py.special_dtype(vlen=str)
        ds = f.create_dataset('tok_strs', (len(stim['tok_strs']),), dtype=dt)
        for i, s in enumerate(stim['tok_strs']):
            ds[i] = s

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('code', type=str)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()

    code         = args.code
    surface_path = SURFACE_DIR / f"{code}_surface.h5"
    SURFACE_DIR.mkdir(parents=True, exist_ok=True)

    if not args.force and surface_path.exists() and surface_path.stat().st_size > 0:
        print(f"{code} SKIP (exists)")
        sys.exit(0)

    # Load oracle
    conn = psycopg2.connect(**DB_CONFIG)
    cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    cur.execute("SELECT mask_id FROM mask_registry WHERE is_primary=TRUE LIMIT 1")
    mask_id = cur.fetchone()['mask_id']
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
    mean_B     = tribe['B'].mean(axis=0, keepdims=True)
    A_vs_B     = tribe['A'] - mean_B
    dgm_oracle = run_ripser(A_vs_B)
    cur.close()
    conn.close()

    stim = load_scratchpad(code)
    if stim is None:
        print(f"{code} ERROR: scratchpad h5 not found")
        sys.exit(1)

    print(f"{code} START ({stim['n_tokens']} tokens x {N_LAYERS} layers)", flush=True)
    t0      = time.time()
    surface = compute_full_surface(stim['acts'], dgm_oracle)
    save_surface_h5(surface_path, stim, surface)
    elapsed = time.time() - t0

    l3_qd  = layer_stats(surface[:, 3])['q_drift']
    l31_qd = layer_stats(surface[:, 31])['q_drift']
    print(f"{code} DONE {elapsed:.0f}s | L3_qd={l3_qd:.2f} | L31_qd={l31_qd:.2f}")

if __name__ == '__main__':
    main()
