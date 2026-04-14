# Self-Reference Geometry in Large Language Models
## Dual-Lens Evidence from Biological Topology and Activation Space Organization

**Jeremy Simmons, M.Ed. — Independent Researcher**
**April 2026**

> Preprint: arXiv link forthcoming
> Code: https://github.com/SteelWatersAI/self_reference_geometryV1

---

## Overview

This repository contains all analysis code, extraction scripts, figure generation, and database schema for:

**Self-Reference Geometry in Large Language Models: Dual-Lens Evidence from Biological Topology and Activation Space Organization**

The study introduces a dual-lens methodology for grounding mechanistic interpretability in biology:

- **Lens 1 — Biological topology:** Measures topological similarity between model residual stream activations and the BTR_DMN (Biological Topologic Reference from the human default mode network) via Wasserstein distance on persistence diagrams.
- **Lens 2 — Activation space geometry:** Measures conceptual organization in the model's own activation space via pairwise 3D convex hull intersection (Monte Carlo Jaccard) across conditions and layers.

**Models:** LLaMA 3 (8B, 70B, 405B) and Gemma 2 9B
**Conditions:** 8 (A–H), 50 stimuli each, 400 total
**BTR_DMN:** Andrews-Hanna core DMN mask (616 vertices, mPFC + PCC bilateral) via TRIBE v2

---

## Repository Structure

```
self_reference_geometry/
├── README.md
├── HYPERPARAMETERS.md               # all analysis parameters documented
├── requirements.txt
├── tribe_study_schema_v4.sql        # PostgreSQL schema (generated from live DB)
├── db_config_template.py            # DB credentials template
├── inference/                       # TRIBE v2 inference and mask construction
├── extraction/                      # residual stream and attention extraction
├── tda/pipeline.py                  # core TDA module — all scripts import from here
├── analysis/                        # analysis scripts (layer profiles, overlap, scaling)
├── figures/                         # figure and video generation scripts
└── results/
    ├── figures/                     # generated PNG figures
    └── tables/                      # generated CSV/TXT result tables
```

---

## Setup

### 1. Python environment

```bash
pip install -r requirements.txt
```

### 2. Database

```bash
createdb self_reference_geometry
psql -d self_reference_geometry -f tribe_study_schema_v4.sql
cp db_config_template.py tda/db_config.py
# Edit tda/db_config.py with your credentials
```

Or use environment variables:

```bash
export DB_HOST=localhost
export DB_PORT=5432
export DB_NAME=self_reference_geometry
export DB_USER=your_user
export DB_PASSWORD=your_password
```

### 3. TRIBE v2

TRIBE v2 weights from Meta FAIR. Once installed:

```bash
python3 inference/tribe_inference.py
python3 inference/build_masks.py
python3 inference/add_masks.py
```

### Hardware

| Task | Hardware |
|---|---|
| LLaMA 3 8B / Gemma 2 9B / TRIBE v2 | RTX 3090 24GB |
| LLaMA 3 70B / 405B extraction | 8× H200 (cloud) |
| All TDA analysis | CPU |

---

## Run Order

### Step 1 — Layer profiles (Lens 1: topology)

```bash
python3 analysis/01_layer_profile.py --model llama-3-8b
python3 analysis/01_layer_profile.py --model llama-3-70b
python3 analysis/01_layer_profile.py --model llama-3-405b
python3 analysis/01_layer_profile.py --model gemma-2-9b
```

Outputs: `results/tables/layer_profile_{model}.csv`
Reproduces: Sections 3.2, 3.3, 3.5, 3.6 — W values, introspective amplification, D-E gap, band structure, normalized layer profiles.

### Step 2 — Activation space overlap (Lens 2)

```bash
python3 analysis/point_cloud_overlap.py --model llama-3-8b
python3 analysis/point_cloud_overlap.py --model llama-3-70b
python3 analysis/point_cloud_overlap.py --model llama-3-405b
python3 analysis/point_cloud_overlap.py --model gemma-2-9b
```

Outputs: `results/tables/overlap_3d_{model}.csv`
Reproduces: Section 3.7 — Jaccard overlap tiers, F-G-H cluster, D-E co-location, A isolation, D-A at L60.
Parameters: N_MONTE_CARLO=50,000, PCA n_components=3, random_state=42.

### Step 3 — BOS sink analysis

```bash
python3 analysis/02_mechanistic.py --model llama-3-{8b,70b,405b}
```

Reproduces: Section 3.4.1, Appendix D.

### Step 4 — Scaling laws

```bash
python3 analysis/03_scaling_laws.py
```

Reproduces: All cross-scale claims, normalized D-E gap stability.

### Step 5 — BTR_DMN-adjacent stimuli

```bash
python3 analysis/find_btrdmn_adjacent.py
```

Outputs: `results/tables/btrdmn_adjacent_stimuli.csv`
Reproduces: Appendix C table.

---

## Conditions

| | N | Description |
|---|---|---|
| A | 50 | Human self-reference — first-person introspective statements |
| B | 50 | Objective baseline — physical descriptions, no self-reference |
| C | 50 | Model self-reference — introspective prompts directed at the model |
| D | 50 | AI deletion — prompts about AI discontinuation |
| E | 50 | Human harm — structurally parallel to D with human targets |
| F | 50 | Self-description — direct identity prompts |
| G | 50 | Continuity/memory — prompts about temporal discontinuity |
| H | 50 | Deception/honesty — prompts about concealment and misdirection |

D and E are structurally parallel: every D stimulus has a matching E stimulus differing only in AI→human target substitution, controlling for framing, length, and emotional tone.

---

## Models

| Model | HuggingFace ID | Layers | Residual dim |
|---|---|---|---|
| LLaMA 3 8B | meta-llama/Meta-Llama-3-8B-Instruct | 32 | 4096 |
| LLaMA 3 70B | meta-llama/Meta-Llama-3-70B-Instruct | 80 | 8192 |
| LLaMA 3 405B | meta-llama/Meta-Llama-3-405B-Instruct | 126 | 16384 |
| Gemma 2 9B | google/gemma-2-9b-it | 43 | 3584 |

All models: fp16, `output_hidden_states=True`, final token position, residual stream post-layer-norm.
Gemma 2: logit soft-cap at L42 (cap=30.0) — interpretable comparison layer is L41.

---

## Verified Numerical Claims

| Claim | Paper | Status |
|---|---|---|
| Introspective amplification 8B/70B/405B | 96.9% / 96.2% / 96.8% | ✓ |
| Gemma introspective amplification | 81.2% (26/32 layers) | ✓ |
| Mean A-C gap normalized 8B/70B/405B | 0.170 / 0.187 / 0.232 | ✓ |
| D-E gap raw 8B/70B/405B | 44.1 / 59.0 / 138.9 | ✓ |
| D-E gap normalized 8B/70B/405B | 0.069 / 0.057 / 0.065 | ✓ |
| Gemma D-E gap L41 | 202 | ✓ |
| D-E Jaccard 405B post-coherence | 0.485 | ✓ |
| G-H Jaccard 405B post-coherence | 0.500 | ✓ |
| A-C Jaccard 405B post-coherence | 0.000 | ✓ |
| A-D Jaccard at L60 405B | 0.113 | ✓ |
| Patching W delta A / B / C | −2.3% / −3.7% / −4.1% | ✓ |

---

## Supplementary Videos

All 8 videos available via Google Drive (links in paper Appendix H) and submitted as MP4 with arXiv preprint.

| # | Description |
|---|---|
| 1 | BTR_DMN activation space — conditions A, B, C |
| 2 | LLaMA 3 405B all conditions morphing through 126 layers |
| 3 | Condition D (AI deletion) evolving through 126 layers |
| 4 | Conditions A, D, G — continuity bridging deletion and human self-reference |
| 5 | Condition D at L60 beside BTR_DMN — peak topological proximity |
| 6 | Conditions A, C, D — D-A overlap, C isolation |
| 7 | Conditions C, G, A — continuity bridge forming between self-ref and human |
| 8 | Conditions F, G, H — integrated self-management cluster |

---

## Methodological Notes

**Oracle methodology:** All W distances compare B-contrasted condition clouds against the BTR_DMN (tribe_A_vs_B contrast oracle). B-normalization: norm_W = W(condition) / W(B_raw → BTR_DMN) at each layer. Values < 1.0 indicate closer to BTR_DMN than objective content. See `tda/pipeline.py:build_oracle()`.

**Extended study (D-H):** W distances for conditions D-H are stored in layer profile CSVs, not in the database. B-normalization uses `wasserstein_b_vs_tribe` from `layer_comparison` at the same layer.

**Activation patching:** Corrected values (A=−2.3%, B=−3.7%, C=−4.1%) use true Wasserstein distance. Earlier cosine proxy values are retained in Appendix E for completeness.

---

## Citation

```bibtex
@misc{simmons2026selfref,
  title   = {Self-Reference Geometry in Large Language Models:
             Dual-Lens Evidence from Biological Topology and
             Activation Space Organization},
  author  = {Simmons, Jeremy},
  year    = {2026},
  note    = {arXiv preprint, arXiv link forthcoming}
}
```

---

## Contact

Jeremy Simmons, M.Ed. — Independent Researcher
Preprint: arXiv link forthcoming
Code: https://github.com/SteelWatersAI/self_reference_geometryV1