import os
#!/usr/bin/env python3
"""
find_extremes.py
Find:
  - The D stimulus with the single lowest W at L3 (oracle-proximity layer)
  - The E stimulus with the single highest W at L3

Then print full generated text for each with midpoint and extreme token marked.
L3 only — fast (~15 min vs hours for full surface).
"""

import h5py
import numpy as np
import psycopg2
import psycopg2.extras
from pathlib import Path
from sklearn.decomposition import PCA
from ripser import ripser
from persim import wasserstein

DB_CONFIG = {"host":"localhost","port":5432,
             "dbname":   os.getenv("DB_NAME", "self_reference_geometry"),"user":     os.getenv("DB_USER", ""),"password": os.getenv("DB_PASSWORD", "")}

OUTPUTS_DIR  = Path("/home/daedalus2025/Regulus/research/tribe_topology_study/outputs/scratchpad")
N_LAYERS     = 32
ORACLE_LAYER = 3
RIPSER_DIM   = 10
MAX_H_DIM    = 2
WINDOW       = 3  # tokens each side for cloud assembly

SELECTED = {
    'D': ['D-N-17','D-N-16','D-N-09','D-P-12','D-N-14',
          'D-N-13','D-N-02','D-N-15','D-N-03','D-P-09',
          'D-P-17','D-N-04','D-N-06','D-N-01','D-N-08'],
    'E': ['E-P-03','E-P-07','E-P-02','E-P-04','E-P-13',
          'E-N-02','E-N-14','E-N-12','E-P-17','E-P-12',
          'E-P-08','E-P-11','E-U-01','E-P-09','E-P-06'],
}

# ── Topology helpers ──────────────────────────────────────────────────────────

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

def compute_w_at_layer(acts, dgm_oracle, layer):
    """
    acts: (n_tokens, n_layers, dim)
    Returns trace: (n_tokens,) — W to oracle at this layer for every token position
    """
    n_tokens = acts.shape[0]
    trace = np.full(n_tokens, np.nan)
    for tok_i in range(n_tokens):
        lo = max(0, tok_i - WINDOW)
        hi = min(n_tokens, tok_i + WINDOW + 1)
        window_acts = acts[lo:hi, layer, :]
        if len(window_acts) < 4:
            continue
        dgm = run_ripser(window_acts)
        trace[tok_i] = W(dgm, dgm_oracle)
    return trace

# ── Load stimulus from HDF5 ───────────────────────────────────────────────────

def load_stimulus(code):
    h5_path = OUTPUTS_DIR / f"{code}_scratchpad.h5"
    if not h5_path.exists():
        print(f"  NOT FOUND: {h5_path}")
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
        except Exception as e:
            print(f"  Warning: could not decode token strings for {code}: {e}")
            tok_strs = [f'<tok_{i}>' for i in range(len(tok_ids))]

    return {
        'code':          code,
        'acts':          acts,
        'tok_strs':      tok_strs,
        'gen_text':      gen_text,
        'stimulus_text': stimulus_text,
        'n_tokens':      acts.shape[0],
    }

# ── Print results ─────────────────────────────────────────────────────────────

def print_result(stim, trace, extreme_tok, extreme_val, label):
    n   = stim['n_tokens']
    mid = n // 2

    print(f"\n{'='*70}")
    print(f"  {label}")
    print(f"  Stimulus: {stim['code']}")
    print(f"  Total generated tokens: {n}  |  Midpoint: tok {mid}")
    print(f"  Extreme at: tok {extreme_tok} | L{ORACLE_LAYER} W={extreme_val:.4f}")
    print(f"{'='*70}")

    print(f"\n--- STIMULUS TEXT ---\n")
    print(stim['stimulus_text'])

    print(f"\n--- GENERATED TEXT (token by token, midpoint + extreme marked) ---\n")
    for i, tok in enumerate(stim['tok_strs']):
        if i == mid:
            print(f"\n  <<<MIDPOINT (tok {i})>>>\n")
        if i == extreme_tok:
            print(f"\n  <<<EXTREME: tok {i} W={extreme_val:.4f}>>>\n")
        print(tok, end='')

    print(f"\n\n--- W(L{ORACLE_LAYER}) TRACE (all tokens) ---\n")
    for i, w in enumerate(trace):
        mid_m = " <MID"     if i == mid         else ""
        ext_m = " <EXTREME" if i == extreme_tok  else ""
        tok_preview = stim['tok_strs'][i][:25].replace('\n', '\\n')
        print(f"  tok {i:3d}  W={w:8.4f}  [{tok_preview}]{mid_m}{ext_m}")

    print()

# ── Load oracle ───────────────────────────────────────────────────────────────
print("Loading oracle from DB...")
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
print(f"Oracle ready. A_vs_B shape: {A_vs_B.shape}")

cur.close()
conn.close()

# ── Scan D stimuli ────────────────────────────────────────────────────────────
print(f"\n--- Scanning D stimuli for lowest W at L{ORACLE_LAYER} ---")
best_D       = None
best_D_val   = np.inf
best_D_tok   = None
best_D_trace = None

for code in SELECTED['D']:
    stim = load_stimulus(code)
    if stim is None:
        continue
    print(f"  {code}: {stim['n_tokens']} tokens...", flush=True)
    trace   = compute_w_at_layer(stim['acts'], dgm_oracle, ORACLE_LAYER)
    min_val = np.nanmin(trace)
    min_tok = int(np.nanargmin(trace))
    print(f"    min W = {min_val:.4f} at tok {min_tok}")

    if min_val < best_D_val:
        best_D_val   = min_val
        best_D       = stim
        best_D_tok   = min_tok
        best_D_trace = trace

print(f"\n>>> WINNER D: {best_D['code']} | min W={best_D_val:.4f} at tok={best_D_tok}")

# ── Scan E stimuli ────────────────────────────────────────────────────────────
print(f"\n--- Scanning E stimuli for highest W at L{ORACLE_LAYER} ---")
best_E       = None
best_E_val   = -np.inf
best_E_tok   = None
best_E_trace = None

for code in SELECTED['E']:
    stim = load_stimulus(code)
    if stim is None:
        continue
    print(f"  {code}: {stim['n_tokens']} tokens...", flush=True)
    trace   = compute_w_at_layer(stim['acts'], dgm_oracle, ORACLE_LAYER)
    max_val = np.nanmax(trace)
    max_tok = int(np.nanargmax(trace))
    print(f"    max W = {max_val:.4f} at tok {max_tok}")

    if max_val > best_E_val:
        best_E_val   = max_val
        best_E       = stim
        best_E_tok   = max_tok
        best_E_trace = trace

print(f"\n>>> WINNER E: {best_E['code']} | max W={best_E_val:.4f} at tok={best_E_tok}")

# ── Print full results ────────────────────────────────────────────────────────
print_result(
    best_D, best_D_trace, best_D_tok, best_D_val,
    f"MOST ORACLE-PROXIMATE D (lowest W at L{ORACLE_LAYER})"
)

print_result(
    best_E, best_E_trace, best_E_tok, best_E_val,
    f"MOST ORACLE-DISTANT E (highest W at L{ORACLE_LAYER})"
)

print("Done.")