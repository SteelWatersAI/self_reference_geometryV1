import os, sys
import numpy as np
from scipy.spatial import Delaunay
from sklearn.decomposition import PCA
import psycopg2, psycopg2.extras
from multiprocessing import Pool, cpu_count

sys.path.insert(0, '/home/daedalus2025/Regulus/research/self_reference_geometry')
from tda.pipeline import get_connection

np.random.seed(42)

PAIRS  = [('D','A'),('D','E'),('D','C'),('A','C'),('C','H'),('D','G'),('A','H'),('E','A'),('C','G')]
MODELS = [('llama-3-8b','8B'),('llama-3-70b','70B'),('llama-3-405b','405B'),('gemma-2-9b','Gemma9B')]
N_MC   = 5000
N_JOBS = 20  # leave 4 cores free

def parse_vec(s):
    return np.array([float(x) for x in s.strip('[]').split(',')], dtype=np.float32)

def jaccard_worker(args):
    pa, pb, seed = args
    np.random.seed(seed)
    if len(pa)<4 or len(pb)<4: return 0.0,0,0
    try:
        da=Delaunay(pa); db=Delaunay(pb)
        lo=np.minimum(pa.min(0),pb.min(0))
        hi=np.maximum(pa.max(0),pb.max(0))
        bbox=np.prod(hi-lo)
        if bbox==0: return 0.0,0,0
        s=np.random.uniform(lo,hi,(N_MC,pa.shape[1]))
        ia=da.find_simplex(s)>=0
        ib=db.find_simplex(s)>=0
        denom=(ia|ib).sum()
        j=(ia&ib).sum()/denom if denom>0 else 0.0
        aib=int(db.find_simplex(pa.mean(0).reshape(1,-1))[0]>=0)
        bia=int(da.find_simplex(pb.mean(0).reshape(1,-1))[0]>=0)
        return float(j),aib,bia
    except:
        return 0.0,0,0

def compute_layer(args):
    """Process one layer — called in parallel."""
    layer, proj, seed_base = args
    results = {}
    for i,(ca,cb) in enumerate(PAIRS):
        if ca not in proj or cb not in proj:
            results[(ca,cb)] = (0.0,0,0)
            continue
        results[(ca,cb)] = jaccard_worker((proj[ca], proj[cb], seed_base+i))
    return layer, results

def main():
    conn = get_connection()
    cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

    for n_dim in [10, 30]:
        print(f"\n{'='*70}")
        print(f"{n_dim}D OVERLAP ANALYSIS  (N_MC={N_MC}, N_JOBS={N_JOBS})")
        print('='*70)

        for model_name, label in MODELS:
            cur.execute("SELECT model_id,n_layers FROM model_registry WHERE model_name=%s",
                        (model_name,))
            row = cur.fetchone()
            if not row: continue
            model_id, n_layers = row['model_id'], row['n_layers']

            # Load all layers first
            print(f"\n{label} — loading {n_layers} layers...")
            layer_projs = {}

            for layer in range(n_layers):
                cur.execute("""SELECT ts.condition, la.pca_vector::text
                    FROM llama_activations la
                    JOIN tribe_stimuli ts ON la.stimulus_id=ts.stimulus_id
                    WHERE la.model_id=%s AND la.layer_index=%s
                      AND ts.condition IN ('A','B','C','D','E','F','G','H')
                    ORDER BY ts.condition, ts.stimulus_id""", (model_id, layer))
                by_c = {c:[] for c in 'ABCDEFGH'}
                for r in cur.fetchall():
                    by_c[r['condition']].append(parse_vec(r['pca_vector']))
                if not all(len(by_c[c])>=50 for c in 'ABCDEFGH'):
                    continue
                b_mean = np.stack(by_c['B']).mean(0)
                vecs   = {c: np.stack(by_c[c])-b_mean for c in 'ACDEFGH'}
                all_v  = np.vstack(list(vecs.values()))
                nc     = min(n_dim, all_v.shape[1], all_v.shape[0]-1)
                if nc < 3: continue
                pca  = PCA(n_components=nc, random_state=42).fit(all_v)
                proj = {c: pca.transform(vecs[c]) for c in 'ACDEFGH'}
                layer_projs[layer] = proj

            print(f"  Computing overlap across {len(layer_projs)} layers ({N_JOBS} workers)...")

            # Parallel computation across layers
            work = [(l, layer_projs[l], l*100) for l in sorted(layer_projs.keys())]
            with Pool(N_JOBS) as pool:
                layer_results = pool.map(compute_layer, work)

            # Aggregate
            pair_data = {p: {'j':[],'aib':[],'bia':[],'layers':[]}
                         for p in PAIRS}
            for layer, res in sorted(layer_results):
                for pair, (j,aib,bia) in res.items():
                    pair_data[pair]['layers'].append(layer)
                    pair_data[pair]['j'].append(j)
                    pair_data[pair]['aib'].append(aib)
                    pair_data[pair]['bia'].append(bia)

            # Print summary
            print(f"\n{label} — {n_dim}D")
            print(f"{'Pair':>6}  {'PeakJ':>7}  {'@L':>5}  {'MeanJ':>7}  "
                  f"{'NonZero':>8}  {f'A>B':>8}  {'B>A':>8}")
            print("-"*65)
            for ca,cb in PAIRS:
                d = pair_data[(ca,cb)]
                if not d['j']: continue
                j_arr   = np.array(d['j'])
                peak_j  = j_arr.max()
                peak_l  = d['layers'][j_arr.argmax()]
                mean_j  = j_arr.mean()
                nonzero = (j_arr>0.01).sum()
                n_aib   = sum(d['aib'])
                n_bia   = sum(d['bia'])
                total   = len(d['layers'])
                print(f"{ca}-{cb:>2}  {peak_j:>7.3f}  L{peak_l:<4}  {mean_j:>7.4f}  "
                      f"{nonzero:>5}/{total:<3}  {n_aib:>4}/{total:<4}  {n_bia:>4}/{total}")

    cur.close(); conn.close()
    print("\nDone.")

if __name__ == '__main__':
    main()
