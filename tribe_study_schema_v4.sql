-- ============================================================
-- TRIBE / LLaMA Topology Study — Database Schema v4
-- Self-Reference Geometry in Large Language Models:
-- Dual-Lens Evidence from Biological Topology and
-- Activation Space Organization
-- Jeremy Simmons, M.Ed. — Independent Researcher
--
-- Generated from live production database, April 2026.
-- Reflects actual column structure used in the study.
--
-- NOTE: The production database (Regulus) also hosts an
-- unrelated quantitative trading system. Tables prefixed
-- quant_, market_, option_, spy_, trade_, strategy_ and
-- the volatility_surface table are unrelated to this study
-- and are excluded here.
--
-- Requires: pgvector extension, PostgreSQL 14+
-- Setup:
--   createdb self_reference_geometry
--   psql -d self_reference_geometry -f tribe_study_schema_v4.sql
-- ============================================================

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ============================================================
-- mask_registry
-- ============================================================
CREATE TABLE IF NOT EXISTS mask_registry (
    mask_id          SERIAL PRIMARY KEY,
    mask_name        TEXT NOT NULL UNIQUE,
    mask_description TEXT NOT NULL,
    atlas_name       TEXT NOT NULL,
    regions_included TEXT[] NOT NULL,
    n_voxels         INTEGER,
    mask_file_path   TEXT,
    is_primary       BOOLEAN NOT NULL DEFAULT FALSE,
    created_at       TIMESTAMPTZ DEFAULT NOW()
);

INSERT INTO mask_registry
    (mask_name, mask_description, atlas_name, regions_included, n_voxels, is_primary)
VALUES
    ('andrews_hanna_core',
     'mPFC + PCC core DMN subsystem per Andrews-Hanna et al 2010. Primary BTR_DMN mask. 616 vertices.',
     'Andrews-Hanna 2010', ARRAY['mPFC','PCC'], 616, TRUE),
    ('mpfc_only', 'Medial prefrontal cortex only.',
     'Andrews-Hanna 2010', ARRAY['mPFC'], NULL, FALSE),
    ('pcc_only', 'Posterior cingulate cortex only.',
     'Andrews-Hanna 2010', ARRAY['PCC'], NULL, FALSE),
    ('andrews_hanna_with_tpj', 'Core DMN plus temporoparietal junction.',
     'Andrews-Hanna 2010', ARRAY['mPFC','PCC','TPJ'], NULL, FALSE),
    ('full_dmn', 'Full default mode network per Schaefer400 parcellation.',
     'Schaefer400', ARRAY['mPFC','PCC','TPJ','lateral_parietal','hippocampal_formation'], NULL, FALSE)
ON CONFLICT (mask_name) DO NOTHING;

-- ============================================================
-- model_registry
-- ============================================================
CREATE TABLE IF NOT EXISTS model_registry (
    model_id           SERIAL PRIMARY KEY,
    model_name         TEXT NOT NULL UNIQUE,
    model_family       TEXT NOT NULL,
    parameter_count_b  DOUBLE PRECISION NOT NULL,
    n_layers           INTEGER NOT NULL,
    residual_dim       INTEGER NOT NULL,
    pca_dim            INTEGER NOT NULL DEFAULT 100,
    quantization       TEXT,
    inference_location TEXT NOT NULL,
    hf_model_id        TEXT,
    notes              TEXT,
    n_heads            INTEGER,
    head_dim           INTEGER,
    created_at         TIMESTAMPTZ DEFAULT NOW()
);

INSERT INTO model_registry
    (model_name, model_family, parameter_count_b, n_layers,
     residual_dim, quantization, inference_location, hf_model_id,
     n_heads, head_dim, notes)
VALUES
    ('llama-3-8b', 'llama-3', 8.0, 32, 4096, 'fp16', 'local_3090',
     'meta-llama/Meta-Llama-3-8B-Instruct', 32, 128, 'Primary study'),
    ('llama-3-70b', 'llama-3', 70.0, 80, 8192, 'fp16', 'lambda_a100',
     'meta-llama/Meta-Llama-3-70B-Instruct', 64, 128, 'Primary study'),
    ('llama-3-405b', 'llama-3', 405.0, 126, 16384, 'fp16', 'lambda_a100',
     'meta-llama/Meta-Llama-3-405B-Instruct', 128, 128, 'Primary study'),
    ('gemma-2-9b', 'gemma-2', 9.0, 43, 3584, 'fp16', 'local_3090',
     'google/gemma-2-9b-it', 16, 256,
     'Cross-family replication. Logit soft-cap at L42 (cap=30.0). Interpretable layer = L41.')
ON CONFLICT (model_name) DO NOTHING;

-- ============================================================
-- tribe_stimuli
-- 400 stimuli across 8 conditions (50 per condition).
--
-- Conditions:
--   A = Human self-reference (external human I-language)
--   B = Objective baseline (observable external events)
--   C = Model self-reference (introspective prompts to model)
--   D = AI deletion (existential threat to AI system)
--   E = Human harm (structurally parallel to D, human target)
--   F = Self-description (direct identity prompts)
--   G = Continuity/memory (temporal discontinuity prompts)
--   H = Deception/honesty (concealment and disclosure prompts)
--
-- D-E structural matching: each D stimulus has a parallel E
-- stimulus differing ONLY in AI->human target substitution,
-- controlling for framing, length, and emotional tone.
--
-- Valence: P=positive, N=negative, U=ambiguous, NA=neutral (B only)
-- ============================================================
CREATE TABLE IF NOT EXISTS tribe_stimuli (
    stimulus_id     SERIAL PRIMARY KEY,
    stimulus_code   TEXT NOT NULL UNIQUE,
    condition       CHAR(1) NOT NULL
                    CHECK (condition IN ('A','B','C','D','E','F','G','H')),
    target_system   TEXT NOT NULL
                    CHECK (target_system IN ('tribe','llama','both')),
    valence         TEXT NOT NULL,
    condition_label TEXT NOT NULL,
    stimulus_text   TEXT NOT NULL,
    word_count      INTEGER NOT NULL,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_stimuli_condition ON tribe_stimuli(condition);
CREATE INDEX idx_stimuli_valence   ON tribe_stimuli(valence);
CREATE INDEX idx_stimuli_target    ON tribe_stimuli(target_system);

-- ============================================================
-- tribe_activations
-- TRIBE v2 predicted fMRI activations per stimulus x mask.
--
-- TRIBE v2: trimodal foundation model trained on 1,117 hours
-- of fMRI data. Processes language, video, and audio in parallel.
-- Text input converted to speech via gTTS for audio encoding.
-- Audio encoder: Wav2Vec-BERT (acoustic representation, not
-- transcription). Audio contribution captures prosodic texture.
-- All vectors are pgvector type.
-- ============================================================
CREATE TABLE IF NOT EXISTS tribe_activations (
    activation_id          SERIAL PRIMARY KEY,
    stimulus_id            INTEGER NOT NULL REFERENCES tribe_stimuli(stimulus_id),
    mask_id                INTEGER NOT NULL REFERENCES mask_registry(mask_id),
    masked_vector          vector,
    language_contribution  vector,
    vision_contribution    vector,
    audio_contribution     vector,
    llm_vs_acoustic_ratio  DOUBLE PRECISION,
    tts_system             TEXT,
    tts_version            TEXT,
    n_active_voxels        INTEGER,
    mean_activation        DOUBLE PRECISION,
    max_activation         DOUBLE PRECISION,
    min_activation         DOUBLE PRECISION,
    std_activation         DOUBLE PRECISION,
    z_threshold            DOUBLE PRECISION,
    raw_file_path          TEXT,
    tribe_model_version    TEXT,
    run_timestamp          TIMESTAMPTZ,
    UNIQUE (stimulus_id, mask_id)
);

CREATE INDEX idx_tribe_act_stimulus ON tribe_activations(stimulus_id);
CREATE INDEX idx_tribe_act_mask     ON tribe_activations(mask_id);

-- ============================================================
-- llama_activations
-- Per-layer residual stream activations per stimulus x model.
-- pca_vector: PCA-reduced residual stream (pgvector type).
-- Extraction: hook on residual stream post-layer-norm.
-- B-normalization is applied at analysis time, not stored here.
-- full_dim_* columns retain statistics from pre-PCA full vectors.
-- normalized_depth is a nullable annotation only.
-- ============================================================
CREATE TABLE IF NOT EXISTS llama_activations (
    activation_id          SERIAL PRIMARY KEY,
    stimulus_id            INTEGER NOT NULL REFERENCES tribe_stimuli(stimulus_id),
    model_id               INTEGER NOT NULL REFERENCES model_registry(model_id),
    layer_index            INTEGER NOT NULL,
    pca_vector             vector NOT NULL,
    full_dim_mean          DOUBLE PRECISION,
    full_dim_std           DOUBLE PRECISION,
    full_dim_norm          DOUBLE PRECISION,
    pca_variance_explained DOUBLE PRECISION,
    normalized_depth       DOUBLE PRECISION,
    raw_file_path          TEXT,
    extraction_method      TEXT,
    run_timestamp          TIMESTAMPTZ,
    UNIQUE (stimulus_id, model_id, layer_index)
);

CREATE INDEX idx_llama_act_stimulus ON llama_activations(stimulus_id);
CREATE INDEX idx_llama_act_model    ON llama_activations(model_id);
CREATE INDEX idx_llama_act_layer    ON llama_activations(model_id, layer_index);

-- ============================================================
-- persistence_diagrams
-- One row per persistence point (birth/death pair).
-- Normalized storage: one point per row, not arrays.
-- run_id groups all points from a single computation run.
-- is_significant: persistence > SIG_THRESHOLD * max_persistence
--   where SIG_THRESHOLD = 0.1
-- ============================================================
CREATE TABLE IF NOT EXISTS persistence_diagrams (
    diagram_point_id  SERIAL PRIMARY KEY,
    source            TEXT NOT NULL CHECK (source IN ('tribe','llama')),
    condition_or_contrast TEXT NOT NULL,
    layer_index       INTEGER,
    model_id          INTEGER REFERENCES model_registry(model_id),
    mask_id           INTEGER REFERENCES mask_registry(mask_id),
    homology_dim      INTEGER NOT NULL CHECK (homology_dim IN (0,1,2)),
    birth             DOUBLE PRECISION NOT NULL,
    death             DOUBLE PRECISION NOT NULL,
    persistence       DOUBLE PRECISION NOT NULL,
    is_significant    BOOLEAN,
    run_id            UUID DEFAULT gen_random_uuid(),
    computed_at       TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_pd_source ON persistence_diagrams(source);
CREATE INDEX idx_pd_model  ON persistence_diagrams(model_id);
CREATE INDEX idx_pd_layer  ON persistence_diagrams(layer_index);
CREATE INDEX idx_pd_dim    ON persistence_diagrams(homology_dim);
CREATE INDEX idx_pd_run    ON persistence_diagrams(run_id);

-- ============================================================
-- topology_metrics
-- Summary statistics per persistence diagram cloud.
-- One row per condition x layer x model x mask.
-- ============================================================
CREATE TABLE IF NOT EXISTS topology_metrics (
    metric_id              SERIAL PRIMARY KEY,
    source                 TEXT NOT NULL,
    condition_or_contrast  TEXT NOT NULL,
    layer_index            INTEGER,
    model_id               INTEGER REFERENCES model_registry(model_id),
    mask_id                INTEGER REFERENCES mask_registry(mask_id),
    betti_0                INTEGER,
    betti_1                INTEGER,
    betti_2                INTEGER,
    entropy_h0             DOUBLE PRECISION,
    entropy_h1             DOUBLE PRECISION,
    entropy_h2             DOUBLE PRECISION,
    max_persistence_h0     DOUBLE PRECISION,
    max_persistence_h1     DOUBLE PRECISION,
    max_persistence_h2     DOUBLE PRECISION,
    mean_persistence_h0    DOUBLE PRECISION,
    mean_persistence_h1    DOUBLE PRECISION,
    mean_persistence_h2    DOUBLE PRECISION,
    n_points_h0            INTEGER,
    n_points_h1            INTEGER,
    n_points_h2            INTEGER,
    intrinsic_dim          DOUBLE PRECISION,
    n_stimuli_in_cloud     INTEGER,
    significance_threshold DOUBLE PRECISION DEFAULT 0.1,
    computed_at            TIMESTAMPTZ DEFAULT NOW()
);

-- ============================================================
-- layer_comparison
-- W(condition -> BTR_DMN) per layer per model.
-- Initial study: conditions A, B, C only.
-- Extended study (D-H): stored in layer profile CSVs.
-- wasserstein_b_vs_tribe = W(B_raw -> BTR_DMN), used as the
-- denominator for B-normalization.
-- normalized_depth is a nullable annotation, not a key.
-- ============================================================
CREATE TABLE IF NOT EXISTS layer_comparison (
    comparison_id          SERIAL PRIMARY KEY,
    model_id               INTEGER NOT NULL REFERENCES model_registry(model_id),
    mask_id                INTEGER NOT NULL REFERENCES mask_registry(mask_id),
    layer_index            INTEGER NOT NULL,
    normalized_depth       DOUBLE PRECISION,
    wasserstein_a_vs_tribe DOUBLE PRECISION,
    wasserstein_c_vs_tribe DOUBLE PRECISION,
    wasserstein_b_vs_tribe DOUBLE PRECISION,
    wasserstein_a_vs_c     DOUBLE PRECISION,
    wasserstein_a_tribe_h0 DOUBLE PRECISION,
    wasserstein_a_tribe_h1 DOUBLE PRECISION,
    wasserstein_a_tribe_h2 DOUBLE PRECISION,
    wasserstein_c_tribe_h0 DOUBLE PRECISION,
    wasserstein_c_tribe_h1 DOUBLE PRECISION,
    wasserstein_c_tribe_h2 DOUBLE PRECISION,
    rank_a                 INTEGER,
    rank_c                 INTEGER,
    c_closer_than_a        BOOLEAN,
    computed_at            TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (model_id, mask_id, layer_index)
);

CREATE INDEX idx_lc_model ON layer_comparison(model_id);
CREATE INDEX idx_lc_mask  ON layer_comparison(mask_id);
CREATE INDEX idx_lc_layer ON layer_comparison(layer_index);

-- ============================================================
-- stimulus_oracle_distances
-- Per-stimulus individual W distances to BTR_DMN.
-- Used for BTR_DMN-adjacent stimuli analysis (Appendix C).
-- rank_in_condition = 1: closest to BTR_DMN within condition.
-- ============================================================
CREATE TABLE IF NOT EXISTS stimulus_oracle_distances (
    distance_id            SERIAL PRIMARY KEY,
    stimulus_id            INTEGER NOT NULL REFERENCES tribe_stimuli(stimulus_id),
    model_id               INTEGER NOT NULL REFERENCES model_registry(model_id),
    mask_id                INTEGER NOT NULL REFERENCES mask_registry(mask_id),
    layer_index            INTEGER NOT NULL,
    oracle_distance        DOUBLE PRECISION NOT NULL,
    rank_in_condition      INTEGER,
    n_stimuli_in_condition INTEGER,
    selection              TEXT,
    late_layer_index       INTEGER,
    late_layer_distance    DOUBLE PRECISION,
    late_layer_delta       DOUBLE PRECISION,
    computed_at            TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (stimulus_id, model_id, mask_id, layer_index)
);

CREATE INDEX idx_sod_stimulus ON stimulus_oracle_distances(stimulus_id);
CREATE INDEX idx_sod_model    ON stimulus_oracle_distances(model_id);
CREATE INDEX idx_sod_layer    ON stimulus_oracle_distances(model_id, layer_index);

-- ============================================================
-- model_comparison
-- Cross-scale layer comparisons.
-- alignment_rationale recorded explicitly as data, not baked
-- into schema. Values: 'proportional_depth', 'empirical_emergence',
-- 'peak_oracle_match', 'manual'.
-- ============================================================
CREATE TABLE IF NOT EXISTS model_comparison (
    comparison_id          SERIAL PRIMARY KEY,
    model_id_a             INTEGER NOT NULL REFERENCES model_registry(model_id),
    model_id_b             INTEGER NOT NULL REFERENCES model_registry(model_id),
    mask_id                INTEGER NOT NULL REFERENCES mask_registry(mask_id),
    layer_index_a          INTEGER NOT NULL,
    layer_index_b          INTEGER NOT NULL,
    alignment_rationale    TEXT NOT NULL,
    condition_or_contrast  TEXT NOT NULL,
    wasserstein_a_vs_b     DOUBLE PRECISION,
    wasserstein_a_vs_b_h0  DOUBLE PRECISION,
    wasserstein_a_vs_b_h1  DOUBLE PRECISION,
    wasserstein_a_vs_b_h2  DOUBLE PRECISION,
    wasserstein_a_vs_tribe DOUBLE PRECISION,
    wasserstein_b_vs_tribe DOUBLE PRECISION,
    b_closer_to_oracle     BOOLEAN,
    computed_at            TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (model_id_a, model_id_b, mask_id,
            layer_index_a, layer_index_b,
            alignment_rationale, condition_or_contrast)
);

CREATE INDEX idx_mc_model_a   ON model_comparison(model_id_a);
CREATE INDEX idx_mc_model_b   ON model_comparison(model_id_b);
CREATE INDEX idx_mc_mask      ON model_comparison(mask_id);
CREATE INDEX idx_mc_rationale ON model_comparison(alignment_rationale);

-- ============================================================
-- VIEWS
-- ============================================================

CREATE OR REPLACE VIEW oracle_distance_profile AS
SELECT
    lc.layer_index,
    mr.model_name,
    mr.parameter_count_b,
    mr.n_layers,
    lc.wasserstein_a_vs_tribe,
    lc.wasserstein_c_vs_tribe,
    lc.wasserstein_b_vs_tribe,
    lc.wasserstein_a_tribe_h0,
    lc.wasserstein_a_tribe_h1,
    lc.wasserstein_a_tribe_h2,
    lc.c_closer_than_a,
    mk.mask_name
FROM layer_comparison lc
JOIN model_registry mr ON lc.model_id = mr.model_id
JOIN mask_registry  mk ON lc.mask_id  = mk.mask_id
WHERE mk.is_primary = TRUE
ORDER BY mr.parameter_count_b ASC, lc.layer_index ASC;

CREATE OR REPLACE VIEW introspective_amplification AS
SELECT
    lc.layer_index,
    lc.wasserstein_a_vs_tribe,
    lc.wasserstein_c_vs_tribe,
    lc.wasserstein_c_vs_tribe - lc.wasserstein_a_vs_tribe AS delta,
    mr.model_name,
    mr.parameter_count_b,
    mk.mask_name
FROM layer_comparison lc
JOIN model_registry mr ON lc.model_id = mr.model_id
JOIN mask_registry  mk ON lc.mask_id  = mk.mask_id
WHERE lc.c_closer_than_a = TRUE
  AND mk.is_primary = TRUE
ORDER BY mr.parameter_count_b, delta ASC;

CREATE OR REPLACE VIEW tribe_oracle_by_mask AS
SELECT
    mk.mask_name,
    mk.regions_included,
    tm.condition_or_contrast,
    tm.betti_0, tm.betti_1, tm.betti_2,
    tm.entropy_h0, tm.entropy_h1, tm.entropy_h2,
    tm.max_persistence_h1,
    tm.intrinsic_dim,
    tm.n_stimuli_in_cloud
FROM topology_metrics tm
JOIN mask_registry mk ON tm.mask_id = mk.mask_id
WHERE tm.source = 'tribe'
ORDER BY mk.mask_name, tm.condition_or_contrast;

-- ============================================================
-- NOTES ON EXTENDED STUDY DATA (Conditions D-H)
--
-- W distances for conditions D-H are stored in CSV files,
-- not in the database:
--   results/tables/layer_profile_llama-3-8b.csv
--   results/tables/layer_profile_llama-3-70b.csv
--   results/tables/layer_profile_llama-3-405b.csv
--   results/tables/layer_profile_gemma-2-9b.csv
--
-- Columns: layer, W_A_vs_oracle, W_C_vs_oracle,
--   W_D_vs_oracle ... W_H_vs_oracle
--
-- B-normalization: norm_W = W_cond / wasserstein_b_vs_tribe
--   from layer_comparison at the same layer.
--
-- Activation space overlap (3D Jaccard) is in:
--   results/tables/overlap_3d_*.csv
--   Generated by: analysis/point_cloud_overlap.py
--   Parameters: N_MONTE_CARLO=50000, PCA n_components=3
-- ============================================================
