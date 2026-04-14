import os
import psycopg2, psycopg2.extras, numpy as np
from sklearn.decomposition import PCA
from ripser import ripser
from persim import wasserstein
import warnings; warnings.filterwarnings('ignore')

DB_CONFIG = {"host":"localhost","port":5432,"dbname":   os.getenv("DB_NAME", "self_reference_geometry"),"user":     os.getenv("DB_USER", ""),"password": os.getenv("DB_PASSWORD", "")}

def parse_vec(s): return np.array([float(x) for x in s.strip('[]').split(',')], dtype=np.float32)
def contrast(X, B): return X - np.mean(B, axis=0, keepdims=True)
def run_ripser(cloud, n_dim=10):
    n = min(n_dim, cloud.shape[1], cloud.shape[0]-1)
    return ripser(PCA(n_components=n).fit_transform(cloud), maxdim=2)['dgms']
def W(d1, d2): return sum(wasserstein(d1[i], d2[i]) for i in range(3))

conn = psycopg2.connect(**DB_CONFIG)
cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
cur.execute("SELECT mask_id FROM mask_registry WHERE is_primary=TRUE LIMIT 1")
mid = cur.fetchone()['mask_id']

cur.execute("""SELECT ts.condition, ta.masked_vector::text FROM tribe_activations ta
    JOIN tribe_stimuli ts ON ta.stimulus_id=ts.stimulus_id
    WHERE ta.mask_id=%s AND ts.condition IN ('A','B') ORDER BY ts.condition, ts.stimulus_id""", (mid,))
tribe = {'A':[], 'B':[]}
for r in cur.fetchall(): tribe[r['condition']].append(parse_vec(r['masked_vector'])[:616])
tribe = {c: np.stack(v) for c,v in tribe.items()}
dgm_oracle = run_ripser(contrast(tribe['A'], tribe['B']))

cur.execute("SELECT model_id, n_layers FROM model_registry WHERE model_name='gemma-2-9b'")
row = cur.fetchone()
model_id, n_layers = row['model_id'], row['n_layers']
print(f"Gemma 2 9B: {n_layers} layers")

# Get B vectors at L41 and L42 for normalization
for check_layer in [41, 42]:
    cur.execute("""SELECT la.pca_vector::text FROM llama_activations la
        JOIN tribe_stimuli ts ON la.stimulus_id=ts.stimulus_id
        WHERE la.model_id=%s AND la.layer_index=%s AND ts.condition='B'
        ORDER BY ts.stimulus_id""", (model_id, check_layer))
    b_vecs = np.stack([parse_vec(r['pca_vector']) for r in cur.fetchall()])
    w_b = W(run_ripser(b_vecs), dgm_oracle)
    print(f"W(B_raw->oracle) at L{check_layer}: {w_b:.3f}")

# Full normalized profile for key layers
print(f"\nNormalized W at key layers (all conditions):")
print(f"{'Layer':>6}  {'A':>7}  {'B':>7}  {'C':>7}  {'D':>7}  {'E':>7}  {'F':>7}  {'G':>7}  {'H':>7}")
print("-"*75)

for layer in list(range(0, 43)):
    cur.execute("""SELECT ts.condition, la.pca_vector::text FROM llama_activations la
        JOIN tribe_stimuli ts ON la.stimulus_id=ts.stimulus_id
        WHERE la.model_id=%s AND la.layer_index=%s AND ts.condition IN ('A','B','C','D','E','F','G','H')
        ORDER BY ts.condition, ts.stimulus_id""", (model_id, layer))
    rows = cur.fetchall()
    by_c = {c:[] for c in 'ABCDEFGH'}
    for r in rows: by_c[r['condition']].append(parse_vec(r['pca_vector']))
    if not all(len(by_c[c]) >= 50 for c in 'ABCDEFGH'): continue
    vecs = {c: np.stack(v) for c,v in by_c.items()}

    wB = W(run_ripser(vecs['B']), dgm_oracle)
    if wB == 0: continue
    vals = {}
    for cond in 'ACDEFGH':
        vals[cond] = round(W(run_ripser(contrast(vecs[cond], vecs['B'])), dgm_oracle) / wB, 3)

    row_str = f"L{layer:>4}  {vals.get('A','—'):>7}  {1.000:>7}  {vals.get('C','—'):>7}  {vals.get('D','—'):>7}  {vals.get('E','—'):>7}  {vals.get('F','—'):>7}  {vals.get('G','—'):>7}  {vals.get('H','—'):>7}"
    print(row_str)

# Summary stats
print("\nPost-coherence means (L10 onward, excluding L42):")
cond_vals = {c: [] for c in 'ACDEFGH'}
c_lt_a = total = 0

for layer in range(10, 42):
    cur.execute("""SELECT ts.condition, la.pca_vector::text FROM llama_activations la
        JOIN tribe_stimuli ts ON la.stimulus_id=ts.stimulus_id
        WHERE la.model_id=%s AND la.layer_index=%s AND ts.condition IN ('A','B','C','D','E','F','G','H')
        ORDER BY ts.condition, ts.stimulus_id""", (model_id, layer))
    rows = cur.fetchall()
    by_c = {c:[] for c in 'ABCDEFGH'}
    for r in rows: by_c[r['condition']].append(parse_vec(r['pca_vector']))
    if not all(len(by_c[c]) >= 50 for c in 'ABCDEFGH'): continue
    vecs = {c: np.stack(v) for c,v in by_c.items()}
    wB = W(run_ripser(vecs['B']), dgm_oracle)
    if wB == 0: continue
    wA = W(run_ripser(contrast(vecs['A'], vecs['B'])), dgm_oracle) / wB
    wC = W(run_ripser(contrast(vecs['C'], vecs['B'])), dgm_oracle) / wB
    if wC < wA: c_lt_a += 1
    total += 1
    for cond in 'ACDEFGH':
        cond_vals[cond].append(W(run_ripser(contrast(vecs[cond], vecs['B'])), dgm_oracle) / wB)

print(f"C < A in {c_lt_a}/{total} layers ({100*c_lt_a/total:.1f}%)")
for cond in 'ACDEFGH':
    if cond_vals[cond]:
        print(f"  Mean W({cond}) norm: {np.mean(cond_vals[cond]):.4f}")

cur.close(); conn.close()
print("\nDone.")
