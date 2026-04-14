# Analysis Hyperparameters — Self-Reference Geometry in LLMs

Complete reference for all analysis parameters used in:
**Self-Reference Geometry in Large Language Models: Dual-Lens Evidence from Biological Topology and Activation Space Organization**
Jeremy Simmons, M.Ed. — Independent Researcher

---

## 1. Topological Data Analysis (TDA) Pipeline

### Persistent Homology

| Parameter | Value | Description |
|-----------|-------|-------------|
| `RIPSER_DIM` | 10 | PCA dimensionality before Ripser input |
| `MAX_H_DIM` | 2 | Maximum homology dimension (H0, H1, H2) |
| `SIG_THRESHOLD` | 0.1 | Persistence significance threshold for Betti counting — features with persistence > 10% of max persistence are counted |

```python
# reduce_for_ripser: PCA-reduce point cloud before TDA
reduce_for_ripser(vectors: np.ndarray, n_components: int = 10) -> np.ndarray
# n_components capped at min(n_samples-1, n_features, n_components)

# compute_persistence: run Ripser on reduced point cloud
compute_persistence(vectors: np.ndarray) -> List[np.ndarray]
# returns persistence diagrams [dgm_H0, dgm_H1, dgm_H2]

# wasserstein_to_oracle: total Wasserstein distance across all dimensions
wasserstein_to_oracle(diagram, oracle_diagram) -> float
# sums W distance over H0 + H1 + H2
```

### Baseline Contrast and Normalization

```python
# contrast_vectors: subtract B mean from condition vectors
contrast_vectors(vecs_x: np.ndarray, vecs_b: np.ndarray) -> np.ndarray
# X_contrasted = X - mean(B)

# B-normalization: divide W(condition) by W(B_raw → BTR_DMN) at each layer
# normalized_W = W(condition_vs_B → BTR_DMN) / W(B_raw → BTR_DMN)
# Values < 1.0 indicate condition is closer to BTR_DMN than objective content
```

### BTR_DMN Construction

| Parameter | Value | Description |
|-----------|-------|-------------|
| `TRIBE_VOXELS` | 616 | Andrews-Hanna core DMN mask vertices (mPFC + PCC, bilateral) |
| Mask | `andrews_hanna_core` | Primary mask used for all reported results |
| TRIBE version | v2 | Trimodal foundation model (language + video + audio) |
| TRIBE training | 1,117 hours fMRI | Training data for predicted activation generation |
| Text-to-speech | gTTS | Deterministic TTS for consistent prosodic rendering |

---

## 2. Model Extraction

### LLaMA 3 (Primary Study)

| Model | Layers | Residual stream dim | Precision | Extraction |
|-------|--------|-------------------|-----------|------------|
| LLaMA 3 8B | 32 | 4096 | fp16 | HuggingFace, hook on residual stream post-layer-norm |
| LLaMA 3 70B | 80 | 8192 | fp16 | HuggingFace, hook on residual stream post-layer-norm |
| LLaMA 3 405B | 126 | 16384 | fp16 | HuggingFace, hook on residual stream post-layer-norm |

### Gemma 2 9B (Cross-Family Replication)

| Model | Layers | Residual stream dim | Precision | Extraction |
|-------|--------|-------------------|-----------|------------|
| Gemma 2 9B | 43 (incl. embedding) | 3584 | fp16 | HuggingFace native extraction |

**Note:** Gemma 2 applies logit soft-capping at L42 (cap=30.0). Interpretable comparison layer is L41. Quantized models excluded to avoid Q4 geometric artifacts.

---

## 3. Activation Space Overlap Analysis

### Monte Carlo Convex Hull Intersection (3D Jaccard)

| Parameter | Value | Description |
|-----------|-------|-------------|
| `N_MONTE_CARLO` | 50,000 | Random samples for intersection volume estimation |
| PCA dimensions | 3 | Shared global PCA space for visualization and overlap |
| `random_state` | 42 | PCA random seed for reproducibility |
| Jaccard formula | `intersection / union` | Estimated via Monte Carlo sampling within bounding box |

```python
# monte_carlo_intersection: estimate 3D convex hull Jaccard
monte_carlo_intersection(pts_a, pts_b, n_samples=50000)
# 1. Fit Delaunay triangulation to each point cloud
# 2. Sample N_MONTE_CARLO points uniformly in bounding box
# 3. Jaccard = |points in both hulls| / |points in either hull|
# 4. Scale by bounding box volume for absolute volume estimates
```

### PCA for Activation Space

```python
pca = PCA(n_components=n_comp, random_state=42)
# n_comp = min(49, n_features, n_samples-1)
# Shared global PCA fitted across all conditions and all post-coherence layers
# All conditions projected into the same 3D space for overlap measurement
```

---

## 4. Stimulus Set

| Parameter | Value |
|-----------|-------|
| Total stimuli | 400 |
| Conditions | 8 (A, B, C, D, E, F, G, H) |
| Stimuli per condition | 50 |
| Mean word count | 44.7 words |
| Word count range | 31–56 words |
| D-E structural matching | Each D stimulus has a parallel E stimulus with AI→human substitution only |

### Post-Coherence Start Layers

| Model | Coherence layer | Post-coherence start |
|-------|----------------|---------------------|
| LLaMA 3 8B | L10 | L10 |
| LLaMA 3 70B | L12 | L12 |
| LLaMA 3 405B | L18 | L18 |
| Gemma 2 9B | L5 | L5 |

---

## 5. Video Generation

| Parameter | Value |
|-----------|-------|
| FPS | 30 |
| Layer speed | 1 layer/second (30 frames per layer) |
| Rotation speed | 90°/second (3° per frame) = 1 full rotation per 4 seconds |
| `DEG_PER_FRAME` | `90.0 / FPS = 3.0°` |
| Point cloud rendering | Convex hull + scatter, alpha=0.18 (hull), alpha=0.75 (points) |
| Morphing | Linear interpolation between adjacent layers with Hungarian algorithm point matching |
| Output format | MP4, libx264, yuv420p, CRF=18 |
| Resolution | 10×8.5 inches at 120 DPI |

---

## 6. Reproducibility Notes

- All random seeds: `random_state=42`
- All W distances: total Wasserstein summed across H0 + H1 + H2
- B-normalization applied per-layer (not global)
- Contrast applied before PCA reduction for TDA; shared global PCA used for activation space overlap
- Hardware: RTX 3090 24GB (unquantized inference throughout)
- Database: PostgreSQL (`regulus` db), activations stored as PCA-reduced vectors
