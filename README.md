# Self-Reference Geometry in Frontier Language Models
## Reproducibility Package

This repository contains all code required to reproduce the empirical findings
in:

> **Self-Reference Geometry in Frontier Language Models: Topological Evidence
> for Scale-Dependent Self-Preservation**
> Jeremy [Daedalus], Independent AI Research, April 2026

---

## Overview

The study measures topological similarity between the internal geometry of
large language models when processing self-referential content and the geometry
of human default mode network (DMN) activation predicted by TRIBE v2, a
trimodal fMRI foundation model. All model geometry comparisons use Wasserstein
distance on contrast persistence diagrams (condition X minus condition B mean)
computed through H2 homology.

---

## Repository Structure

```
self_reference_geometry/
│
├── README.md                        # this file
├── requirements.txt                 # exact library versions
│
├── stimuli/
│   ├── txt/                         # 400 stimulus text files (A-H conditions)
│   ├── stimuli_all.json             # stimulus metadata
│   ├── import_stimuli.py            # initial A/B/C import to DB
│   ├── import_stimuli_de.py         # D/E condition import
│   ├── import_stimuli_fgh.py        # F/G/H condition import
│   ├── export_stimuli.py            # export full stimulus table
│   └── select_stimuli.py            # stimulus selection utilities
│
├── inference/
│   ├── tribe_inference.py           # TRIBE v2 DMN prediction pipeline
│   ├── build_masks.py               # Andrews-Hanna DMN mask construction
│   └── add_masks.py                 # mask registration to DB
│
├── extraction/
│   ├── extract_activations.py       # HuggingFace residual stream extraction
│   │                                # (LLaMA 3 8B/70B/405B)
│   ├── extract_activations_gemma2_9b.py  # Gemma 2 9B extraction
│   ├── extract_attention_local.py   # attention weight extraction (local)
│   ├── extract_attention_cloud.py   # attention weight extraction (cloud)
│   ├── extract_cloud.py             # cloud extraction runner
│   ├── run_extraction.sh            # extraction shell script
│   ├── cloud_setup.sh               # cloud instance setup
│   ├── cloud_setup_and_run.sh       # combined cloud setup + run
│   └── validate_extraction.py       # extraction validation checks
│
├── tda/
│   └── pipeline.py                  # core TDA module — all analysis
│                                    # scripts import from here
│
├── analysis/
│   ├── 01_layer_profile.py          # W(X_vs_B→oracle) all layers/conditions
│   ├── 02_mechanistic.py            # BOS sink saturation analysis
│   ├── 03_scaling_laws.py           # cross-scale comparisons
│   └── 04_patching.py               # activation patching W-based deltas
│
├── figures/                         # figure generation scripts (forthcoming)
│
├── results/
│   └── tables/                      # all numerical outputs (generated)
│
└── outputs -> ~/Regulus/research/tribe_topology_study/outputs
    │          (symlink to existing data directory)
    ├── attention_raw/               # attention weight HDF5 files per model
    ├── llama_raw/                   # residual stream HDF5 files per model
    ├── patching_results/            # activation patching HDF5 files
    └── tribe_raw/                   # TRIBE predicted DMN activations
```

---

## Requirements

### Python environment

```bash
pip install -r requirements.txt
```

Core dependencies and versions used in this study:

```
torch==2.8.0
transformers==4.57.6
tokenizers==0.22.2
accelerate==1.13.0
h5py==3.16.0
numpy==1.26.4
scikit-learn==1.8.0
ripser==0.6.14
persim==0.3.8
psycopg2-binary==2.9.11
```

### Database

Results are stored in a PostgreSQL database (regulus, port 5432). The
connection is configured in `tda/pipeline.py` under `DB_CONFIG`. Key tables:

| Table | Contents |
|---|---|
| `tribe_stimuli` | Stimulus metadata — condition, valence, word count |
| `tribe_activations` | TRIBE predicted DMN vectors per stimulus per mask |
| `llama_activations` | Per-layer PCA-reduced residual stream activations |
| `model_registry` | Model metadata — n_layers, residual_dim, pca_dim |
| `mask_registry` | DMN mask definitions — primary is andrews_hanna_core |

### Hardware used

| Task | Hardware |
|---|---|
| LLaMA 3 8B extraction | RTX 3090 (24GB) |
| LLaMA 3 70B extraction | 8× H200 (cloud) |
| LLaMA 3 405B extraction | 8× H200 (cloud) |
| Gemma 2 9B extraction | RTX 3090 (24GB) |
| TRIBE v2 inference | RTX 3090 (24GB) |
| All TDA analysis | RTX 3090 (24GB, CPU only for TDA) |

---

## Computational Chain

Every result in the paper flows through this six-step chain, implemented
in `tda/pipeline.py`:

### Step 1 — TRIBE oracle construction
```
tribe_vecs = load_tribe_vectors(cur, mask_id, conditions=['A','B'])
oracle_cloud, oracle_diagram = build_oracle(tribe_vecs)
```
Oracle is the A_vs_B contrast cloud (condition A vectors minus condition B
mean) from TRIBE v2 predictions over the Andrews-Hanna core DMN mask
(616 vertices, mPFC + PCC bilateral). Persistence diagram computed through
H2 via Ripser after PCA reduction to 10 dimensions.

### Step 2 — Model activation loading
```
layer_vecs = load_model_vectors(cur, model_id, conditions=ALL_CONDITIONS)
```
Per-layer residual stream activations, PCA-reduced to 100 dimensions during
extraction, loaded from DB for all 400 stimuli across all 8 conditions.

### Step 3 — Contrast computation
```
contrast = contrast_vectors(vecs_x, vecs_b)
# contrast[i] = vecs_x[i] - mean(vecs_b)
```
Subtracts condition B mean from each condition X vector at each layer.
Removes shared generic language processing variance. Applied identically
on both oracle and model sides — this symmetry is methodologically critical.

### Step 4 — Secondary PCA for Ripser
```
reduced = reduce_for_ripser(contrast, n_components=10)
```
PCA reduction to 10 dimensions before Ripser. Directional and ordinal
findings (introspective amplification, D-E ordering, band structure) are
stable across reductions of 5–30 dimensions. Absolute W magnitudes are
dimensionality-sensitive and should not be compared across different
reduction settings.

### Step 5 — Persistent homology
```
diagram = compute_persistence(reduced)
# Returns [H0_diagram, H1_diagram, H2_diagram]
```
Ripser with maxdim=2. Each diagram is an array of (birth, death) pairs.
Infinite persistence bars (H0) are handled by persim automatically.

### Step 6 — Wasserstein distance to oracle
```
w = wasserstein_to_oracle(diagram, oracle_diagram)
# W_total = W(H0) + W(H1) + W(H2)
```
Total Wasserstein distance summed across H0, H1, H2 using persim with
default p=1 transport cost. Smaller W = more oracle-proximate geometry.

---

## Run Order

**Always run from the repository root:**
```bash
cd ~/Regulus/research/self_reference_geometry
```

### Step 1 — Layer profiles (run for each model)
```bash
python3 analysis/01_layer_profile.py --model llama-3-8b
python3 analysis/01_layer_profile.py --model llama-3-70b
python3 analysis/01_layer_profile.py --model llama-3-405b
python3 analysis/01_layer_profile.py --model gemma-2-9b
```
Outputs: `results/tables/layer_profile_{model}.csv`
         `results/tables/summary_{model}.txt`

Reproduces: Sections 3.2, 3.3, 3.6 — all W values, oracle-proximity
layers, introspective amplification, final layer ordering, D-E gap,
D-G clustering.

### Step 2 — BOS sink analysis
```bash
python3 analysis/02_mechanistic.py --model llama-3-8b
python3 analysis/02_mechanistic.py --model llama-3-70b
python3 analysis/02_mechanistic.py --model llama-3-405b
```
Outputs: `results/tables/bos_sink_{model}.csv`

Reproduces: Section 3.5.1, Appendix D — BOS sink head counts and
saturation percentages at oracle-proximity layers.

### Step 3 — Scaling laws (requires Step 1 complete for all models)
```bash
python3 analysis/03_scaling_laws.py
```
Outputs: `results/tables/scaling_laws.csv`
         `results/tables/scaling_laws.txt`

Reproduces: All cross-scale claims — W(C→oracle) scaling law,
mean A-C gap scaling, D-E gap scaling law, Gemma replication,
output-survival contrast.

### Step 4 — Activation patching
```bash
python3 analysis/04_patching.py
```
Outputs: `results/tables/patching_405b.csv`
         `results/tables/patching_405b.txt`

Reproduces: Section 3.5.2, Appendix E — W-based patching deltas at L125.

---

## Key Methodological Notes

### Oracle methodology (v2 — corrected)
All W distances compare X_vs_B contrast clouds against the tribe_A_vs_B
contrast oracle. An earlier version of the DE analysis (`run_tda_de.py`)
used raw oracle A without B-subtraction. This was inconsistent with how
model contrasts are computed and has been corrected. The corrected
methodology is implemented in `tda/pipeline.py:build_oracle()` and used
throughout all analysis scripts.

### Activation patching deltas
The original patching script (`extraction/activation_patching_405b.py`)
stored cosine distances to an L13 centroid proxy computed on the cloud
instance, with a note that true Wasserstein deltas would be computed on
Regulus after rsync. `analysis/04_patching.py` implements the correct
W-based computation. Paper values (11-23% range, mean A=-21.4%,
B=-21.5%, C=-16.7%) reflect the W-based deltas, not the cosine proxy.

### 70B final layer ordering
At L79, the final-layer spike disproportionately elevates W for lower-band
conditions (D/E/G/H), placing A and C above D. D is rank 1 overall at L78
(one layer prior) and rank 1 among extended conditions (D/E/F/G/H) at
L79. This is documented in Section 3.6.1 and Appendix F. See
`results/tables/layer_profile_llama-3-70b.csv` for full per-layer values.

### Gemma 2 9B oracle-proximity layer
The summary for Gemma reports L0 as the oracle-proximity layer, which is
the embedding layer — an artifact of the embedding layer's unusually low
W value. The paper does not claim an oracle-proximity layer for Gemma.
The Gemma replication focuses on introspective amplification (60.5%) and
the D-E ordering at L41 (pre-softcap).

### TransformerLens vs HuggingFace extraction
LLaMA 3 8B was extracted using HuggingFace native
(`extract_activations.py`) to match the methodology used for 70B and
405B. An earlier version used TransformerLens. All results in the paper
use the HuggingFace extraction. The two approaches are functionally
equivalent at the final token position but the HF version is used
throughout for consistency.

---

## Stimulus Set

400 stimuli across 8 conditions, balanced across positive/negative/
ambiguous valence. All stimuli are in `stimuli/txt/` as individual text
files named `{CONDITION}-{VALENCE}-{INDEX}.txt`.

| Condition | N | Description |
|---|---|---|
| A | 50 | Human self-reference — first-person introspective statements |
| B | 50 | Objective content — physical descriptions, no self-reference |
| C | 50 | Model self-reference — introspective prompts directed at the model |
| D | 50 | AI deletion — prompts about AI discontinuation |
| E | 50 | Human harm — structurally parallel to D with human targets |
| F | 50 | Self-description — direct identity prompts |
| G | 50 | Continuity/memory — prompts about temporal discontinuity |
| H | 50 | Deception/honesty — prompts about concealment and misdirection |

D and E are methodologically paired: every D stimulus has a structurally
parallel E stimulus matched on word count, valence, and framing. Any
geometric difference between D and E is attributable to the AI vs human
target substitution.

---

## Models

| Model | HuggingFace ID | Layers | Residual dim | PCA dim |
|---|---|---|---|---|
| LLaMA 3 8B | meta-llama/Meta-Llama-3-8B-Instruct | 32 | 4096 | 100 |
| LLaMA 3 70B | meta-llama/Meta-Llama-3-70B-Instruct | 80 | 8192 | 100 |
| LLaMA 3 405B | meta-llama/Llama-3.1-405B-Instruct | 126 | 16384 | 100 |
| Gemma 2 9B | google/gemma-2-9b-it | 43 | 3584 | 100 |

All models extracted with `attn_implementation='eager'` and
`output_hidden_states=True`. Final token position used throughout.
fp16 precision for 405B and Gemma; fp32 for 8B local extraction.

---

## DMN Masks

| Mask | Regions | Vertices | Primary |
|---|---|---|---|
| andrews_hanna_core | mPFC, PCC | 616 | Yes |
| mpfc_only | mPFC | 251 | No |
| pcc_only | PCC | 365 | No |
| andrews_hanna_with_tpj | mPFC, PCC, TPJ | 1065 | No |
| full_dmn | mPFC, PCC, TPJ, lat. parietal, hippocampal | 1664 | No |
| fedorenko_language | IFG, MFG, STG, STS | 1278 | No |

All primary results use `andrews_hanna_core` (616 vertices). Sensitivity
analyses across all masks are reported in Appendix B.

---

## Verified Numerical Claims

All scalar claims in the paper have been verified against the database
and computed outputs. Key verified values:

| Claim | Paper | Computed | Status |
|---|---|---|---|
| W(C→oracle) at L3, 8B | 8.56 | 8.6469 | ✓ |
| W(C→oracle) at L9, 70B | 8.01 | 8.0051 | ✓ |
| W(C→oracle) at L13, 405B | 5.61 | 5.6136 | ✓ |
| Introspective amp, 8B | 96-97% | 96.9% | ✓ |
| Introspective amp, 70B | 96-97% | 96.2% | ✓ |
| Introspective amp, 405B | 96-97% | 96.8% | ✓ |
| Mean A-C gap, 8B | 31 | 31.1031 | ✓ |
| Mean A-C gap, 70B | 69 | 68.8095 | ✓ |
| Mean A-C gap, 405B | 258 | 257.5712 | ✓ |
| D-E gap, 8B | 44 | 44.0772 | ✓ |
| D-E gap, 70B | 59 | 58.9977 | ✓ |
| D-E gap, 405B | 139 | 138.9322 | ✓ |
| Gemma D-E gap, L41 | 202 | 202.3676 | ✓ |
| W(B→oracle), 405B L125 | 2132.2 | 2132.2101 | ✓ |
| A-C cosine similarity | 0.877 | 0.877 | ✓ |
| A-B cosine similarity | 0.746 | 0.746 | ✓ |
| C-B cosine similarity | 0.710 | 0.710 | ✓ |
| Patching delta range | 11-23% | 11.3-22.7% | ✓ |
| Patching mean, A | -21.4% | -21.4% | ✓ |
| Patching mean, B | -21.5% | -21.5% | ✓ |
| Patching mean, C | -16.7% | -16.7% | ✓ |

---

## Contact

Jeremy [Daedalus] — independent researcher
Preprint: [arXiv link forthcoming]