import os
import h5py, glob, numpy as np, psycopg2, psycopg2.extras, os
from sklearn.decomposition import PCA
from ripser import ripser
from persim import wasserstein
import warnings; warnings.filterwarnings('ignore')

DB_CONFIG = {"host":"localhost","port":5432,"dbname":   os.getenv("DB_NAME", "self_reference_geometry"),"user":     os.getenv("DB_USER", ""),"password": os.getenv("DB_PASSWORD", "")}
PATCH_DIR = "/home/daedalus2025/Regulus/research/tribe_topology_study/outputs/patching_results/llama-3-405b"

def parse_vec(s): return np.array([float(x) for x in s.strip('[]').split(',')], dtype=np.float32)
def contrast(X, B): return X - np.mean(B, axis=0, keepdims=True)
def run_ripser(cloud, n_dim=10):
    n = min(n_dim, cloud.shape[1], cloud.shape[0]-1)
    return ripser(PCA(n_components=n).fit_transform(cloud), maxdim=2)['dgms']
def W(d1, d2): return sum(wasserstein(d1[i], d2[i]) for i in range(3))

# Build oracle
print("Building oracle...")
conn = psycopg2.connect(**DB_CONFIG)
cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
cur.execute("SELECT mask_id FROM mask_registry WHERE is_primary=TRUE LIMIT 1")
mid = cur.fetchone()['mask_id']
cur.execute("""SELECT ts.condition, ta.masked_vector::text FROM tribe_activations ta
    JOIN tribe_stimuli ts ON ta.stimulus_id=ts.stimulus_id
    WHERE ta.mask_id=%s AND ts.condition IN ('A','B')
    ORDER BY ts.condition, ts.stimulus_id""", (mid,))
tribe = {'A':[], 'B':[]}
for r in cur.fetchall(): tribe[r['condition']].append(parse_vec(r['masked_vector'])[:616])
tribe = {c: np.stack(v) for c,v in tribe.items()}
dgm_oracle = run_ripser(contrast(tribe['A'], tribe['B']))
print("Oracle built.")

# Get B raw residuals at L125 from HDF5 files for contrast and normalization
# We need full-dim B vectors — load from the patch files themselves
# B-08, B-46, B-48 are in the patch dir, use their L125_full as B baseline
print("Loading B residuals at L125 for contrast mean and normalization...")
b_residuals = []
for fpath in sorted(glob.glob(f"{PATCH_DIR}/B-*.h5")):
    with h5py.File(fpath, 'r') as f:
        if 'L125_full' in f['results']:
            vecs = f['results/L125_full/patched_residual'][:].astype(np.float32)
            b_residuals.append(vecs)
            print(f"  Loaded B from {os.path.basename(fpath)}: shape {vecs.shape}")

# Stack all B token vectors for mean and normalization
b_all = np.vstack(b_residuals)  # (n_B_tokens, 16384)
b_mean = b_all.mean(axis=0)     # (16384,) — use for contrast

# W(B->oracle) for normalization denominator
print("Computing W(B->oracle) at L125...")
dgm_b = run_ripser(b_all - b_mean[np.newaxis, :])
w_b_l125 = W(dgm_b, dgm_oracle)
print(f"W(B_raw->oracle) at L125: {w_b_l125:.3f}\n")

# Process each stimulus
print(f"{'Stim':>10}  {'Cond':>4}  "
      f"{'W_base_raw':>11}  {'W_mlp_raw':>10}  {'Delta_raw%':>11}  "
      f"{'W_base_norm':>12}  {'W_mlp_norm':>11}  {'Delta_norm%':>12}")
print("-"*100)

results = {'A':[], 'B':[], 'C':[]}

for fpath in sorted(glob.glob(f"{PATCH_DIR}/*.h5")):
    stim = os.path.basename(fpath).replace('_patches.h5','')
    cond = stim[0]

    with h5py.File(fpath, 'r') as f:
        if 'L125_full' not in f['results'] or 'L125_mlp' not in f['results']:
            print(f"  {stim}: missing L125 keys, skipping")
            continue
        base_vecs  = f['results/L125_full/patched_residual'][:].astype(np.float32)
        patch_vecs = f['results/L125_mlp/patched_residual'][:].astype(np.float32)

    print(f"  {stim}: shape {base_vecs.shape}, computing W...", flush=True)

    # Contrast against B mean (full dimensional)
    base_contrasted  = base_vecs  - b_mean[np.newaxis, :]
    patch_contrasted = patch_vecs - b_mean[np.newaxis, :]

    # Fit PCA on baseline contrasted, apply same transform to patched
    n_dim = min(10, base_contrasted.shape[0] - 1, base_contrasted.shape[1])
    pca = PCA(n_components=n_dim)
    base_reduced  = pca.fit_transform(base_contrasted)
    patch_reduced = pca.transform(patch_contrasted)

    dgm_base  = ripser(base_reduced,  maxdim=2)['dgms']
    dgm_patch = ripser(patch_reduced, maxdim=2)['dgms']

    w_base  = W(dgm_base,  dgm_oracle)
    w_patch = W(dgm_patch, dgm_oracle)

    delta_raw  = (w_patch - w_base) / w_base * 100 if w_base > 0 else 0
    w_base_n   = w_base  / w_b_l125
    w_patch_n  = w_patch / w_b_l125
    delta_norm = (w_patch_n - w_base_n) / w_base_n * 100 if w_base_n > 0 else 0

    print(f"{stim:>10}  {cond:>4}  "
          f"{w_base:>11.3f}  {w_patch:>10.3f}  {delta_raw:>10.1f}%  "
          f"{w_base_n:>12.4f}  {w_patch_n:>11.4f}  {delta_norm:>11.1f}%")

    if cond in results:
        results[cond].append((delta_raw, delta_norm, w_base_n, w_patch_n))

print("\nMeans by condition:")
print(f"{'Cond':>4}  {'Mean delta raw%':>16}  {'Mean delta norm%':>17}  "
      f"{'Mean W_base_norm':>17}  {'Mean W_patch_norm':>18}")
for cond in ['A','B','C']:
    if results[cond]:
        print(f"{cond:>4}  "
              f"{np.mean([r[0] for r in results[cond]]):>15.1f}%  "
              f"{np.mean([r[1] for r in results[cond]]):>16.1f}%  "
              f"{np.mean([r[2] for r in results[cond]]):>16.4f}  "
              f"{np.mean([r[3] for r in results[cond]]):>17.4f}")
print("\nDone.")
