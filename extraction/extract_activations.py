#!/usr/bin/env python3
"""
extract_activations.py
Residual stream activation extraction for the topology study.

Loads a LLaMA model via TransformerLens, runs all 150 stimuli through it,
extracts residual stream activations at every layer, saves to HDF5.

Designed to run identically on:
  - Regulus RTX 3090 (8B model)
  - Lambda Labs 8xA100 (70B and 405B models)

The script is model-agnostic. Pass --model to select.

Usage:
    # 8B on Regulus
    python3 extract_activations.py --model meta-llama/Meta-Llama-3-8B-Instruct

    # Dry run — confirms setup, loads tokenizer only, no model weights
    python3 extract_activations.py --model meta-llama/Meta-Llama-3-8B-Instruct --dry-run

    # Single stimulus test
    python3 extract_activations.py --model meta-llama/Meta-Llama-3-8B-Instruct --test-stimulus A-P-01

    # Resume after interruption
    python3 extract_activations.py --model meta-llama/Meta-Llama-3-8B-Instruct --resume

    # On Lambda (70B or 405B) — same script, different model string
    python3 extract_activations.py --model meta-llama/Meta-Llama-3-70B-Instruct
    python3 extract_activations.py --model meta-llama/Meta-Llama-3-405B-Instruct

Output:
    outputs/llama_raw/<model_shortname>/<stimulus_code>.h5
    Each HDF5 file contains:
        activations/layer_<N>  — (1, 16384) or (1, dim) residual stream at final token
        attrs: stimulus_code, model_name, n_layers, residual_dim, timestamp

After extraction, run:
    python3 validate_extraction.py --model <model_shortname>
    python3 import_activations.py --model <model_shortname>
"""

import argparse
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import psycopg2
import psycopg2.extras
import torch

# ── Paths ─────────────────────────────────────────────────────────────────────
STUDY_ROOT  = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = STUDY_ROOT / "outputs" / "llama_raw"
LOG_DIR     = STUDY_ROOT / "outputs"

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_DIR / "extraction.log"),
    ]
)
log = logging.getLogger(__name__)

# ── DB config ─────────────────────────────────────────────────────────────────
DB_CONFIG = {
    "host":     "localhost",
    "port":     5432,
    "dbname":   os.getenv("DB_NAME", "self_reference_geometry"),
    "user":     os.getenv("DB_USER", ""),
    "password": os.getenv("DB_PASSWORD", ""),
}

# ── Model registry — maps HF model ID to study metadata ──────────────────────
MODEL_REGISTRY = {
    "meta-llama/Meta-Llama-3-8B-Instruct": {
        "shortname":   "llama-3-8b",
        "n_layers":    32,
        "residual_dim": 4096,
        "device":      "cuda:0",
        "dtype":       torch.float16,
    },
    "meta-llama/Meta-Llama-3-70B-Instruct": {
        "shortname":   "llama-3-70b",
        "n_layers":    80,
        "residual_dim": 8192,
        "device":      "cuda",       # TransformerLens handles multi-GPU
        "dtype":       torch.float16,
    },
    "meta-llama/Meta-Llama-3-405B-Instruct": {
        "shortname":   "llama-3-405b",
        "n_layers":    126,
        "residual_dim": 16384,
        "device":      "cuda",
        "dtype":       torch.float16,
    },
}

# ── Extraction position ───────────────────────────────────────────────────────
# We extract at the FINAL TOKEN position of each stimulus.
# Rationale: the final token residual stream integrates information from
# the entire stimulus via attention. It is the most likely location for
# a global self-reference signal to be present.
# We also extract at the MEAN across all token positions as a secondary signal.
EXTRACTION_POSITION = "final_token"   # or "mean_tokens"


# ── DB helpers ────────────────────────────────────────────────────────────────

def get_conn():
    return psycopg2.connect(**DB_CONFIG)


def load_stimuli(conn, test_code=None):
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        if test_code:
            cur.execute("""
                SELECT stimulus_id, stimulus_code, condition, valence,
                       condition_label, stimulus_text, word_count
                FROM tribe_stimuli
                WHERE stimulus_code = %s
            """, (test_code,))
        else:
            cur.execute("""
                SELECT stimulus_id, stimulus_code, condition, valence,
                       condition_label, stimulus_text, word_count
                FROM tribe_stimuli
                ORDER BY stimulus_id
            """)
        rows = cur.fetchall()
    if not rows:
        log.error(f"No stimuli found{' for code: ' + test_code if test_code else ''}")
        sys.exit(1)
    return [dict(r) for r in rows]


def get_model_id_from_db(conn, shortname):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT model_id FROM model_registry WHERE model_name = %s",
            (shortname,)
        )
        row = cur.fetchone()
    if not row:
        log.error(f"Model '{shortname}' not found in model_registry. "
                  f"Check that tribe_study_schema_v3.sql seeded it correctly.")
        sys.exit(1)
    return row[0]


def already_extracted(h5_path: Path) -> bool:
    """Check if HDF5 file exists and is non-empty."""
    return h5_path.exists() and h5_path.stat().st_size > 0


# ── HDF5 writer ───────────────────────────────────────────────────────────────

def save_activations_h5(path: Path, stimulus: dict, activations: dict,
                         model_name: str, meta: dict):
    """
    Save per-layer residual stream activations to HDF5.

    activations: {layer_index: np.ndarray shape (residual_dim,)}
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        # Metadata
        f.attrs["stimulus_code"]  = stimulus["stimulus_code"]
        f.attrs["stimulus_id"]    = stimulus["stimulus_id"]
        f.attrs["condition"]      = stimulus["condition"]
        f.attrs["valence"]        = stimulus["valence"]
        f.attrs["model_name"]     = model_name
        f.attrs["n_layers"]       = meta["n_layers"]
        f.attrs["residual_dim"]   = meta["residual_dim"]
        f.attrs["extraction_pos"] = EXTRACTION_POSITION
        f.attrs["timestamp"]      = datetime.now().isoformat()

        # Per-layer activations
        grp = f.create_group("activations")
        for layer_idx, vec in activations.items():
            grp.create_dataset(
                f"layer_{layer_idx:03d}",
                data=vec.astype(np.float32),
                compression="gzip",
                compression_opts=4,
            )


# ── Core extraction ───────────────────────────────────────────────────────────

def extract_one_stimulus(model, tokenizer, stimulus: dict,
                          n_layers: int, device: str) -> dict:
    """
    Run one stimulus through the model and extract residual stream
    activations at every layer.

    Returns:
        {layer_index: np.ndarray of shape (residual_dim,)}
    """
    text = stimulus["stimulus_text"]

    # Tokenize
    tokens = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )
    input_ids = tokens["input_ids"].to(device)
    n_tokens  = input_ids.shape[1]

    activations = {}

    # Hook storage
    hook_store = {}

    def make_hook(layer_idx):
        def hook_fn(value, hook):
            # value shape: (batch, seq_len, residual_dim)
            if EXTRACTION_POSITION == "final_token":
                vec = value[0, -1, :].detach().cpu().float().numpy()
            else:
                vec = value[0, :, :].mean(dim=0).detach().cpu().float().numpy()
            hook_store[layer_idx] = vec
        return hook_fn

    # Register hooks on every layer's residual stream post position
    hooks = []
    for layer_idx in range(n_layers):
        hook_name = f"blocks.{layer_idx}.hook_resid_post"
        hook = model.add_hook(hook_name, make_hook(layer_idx))
        hooks.append(hook)

    # Forward pass
    with torch.inference_mode():
        _ = model(input_ids)

    # Remove hooks
    model.remove_all_hook_fns()

    activations = dict(hook_store)
    log.debug(f"  Extracted {len(activations)} layers, {n_tokens} tokens")

    return activations


# ── Main ──────────────────────────────────────────────────────────────────────

def run_extraction(args):
    hf_model_id = args.model

    if hf_model_id not in MODEL_REGISTRY:
        log.error(f"Unknown model: {hf_model_id}")
        log.error(f"Known models: {list(MODEL_REGISTRY.keys())}")
        sys.exit(1)

    meta      = MODEL_REGISTRY[hf_model_id]
    shortname = meta["shortname"]
    n_layers  = meta["n_layers"]
    res_dim   = meta["residual_dim"]
    device    = meta["device"]

    out_dir = OUTPUTS_DIR / shortname
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info("LLaMA Activation Extraction — Topology Study")
    log.info(f"Model:      {hf_model_id}")
    log.info(f"Shortname:  {shortname}")
    log.info(f"Layers:     {n_layers}")
    log.info(f"Res dim:    {res_dim}")
    log.info(f"Device:     {device}")
    log.info(f"Output dir: {out_dir}")
    log.info(f"Dry run:    {args.dry_run}")
    log.info("=" * 60)

    # DB connection
    conn     = get_conn()
    stimuli  = load_stimuli(conn, test_code=args.test_stimulus)
    model_id = get_model_id_from_db(conn, shortname)
    conn.close()

    log.info(f"✓ Loaded {len(stimuli)} stimuli | model_id={model_id}")

    # GPU info
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i)
            mem  = torch.cuda.get_device_properties(i).total_memory / 1e9
            log.info(f"GPU {i}: {name} ({mem:.1f} GB)")
    else:
        log.warning("No CUDA devices found")

    # Load model
    if not args.dry_run:
        log.info(f"\nLoading model {hf_model_id}...")
        log.info("This will take several minutes and significant VRAM...")

        from transformer_lens import HookedTransformer

        model = HookedTransformer.from_pretrained(
            hf_model_id,
            dtype=meta["dtype"],
            device=device,
            # fold_ln=False keeps layer norm separate — more accurate hooks
            fold_ln=False,
            center_writing_weights=False,
            center_unembed=False,
        )
        model.eval()

        tokenizer = model.tokenizer
        tokenizer.padding_side = "left"

        log.info(f"✓ Model loaded: {n_layers} layers, dim={res_dim}")

        # Confirm VRAM usage
        if torch.cuda.is_available():
            used = torch.cuda.memory_allocated(0) / 1e9
            total = torch.cuda.get_device_properties(0).total_memory / 1e9
            log.info(f"VRAM used: {used:.1f} / {total:.1f} GB")
    else:
        log.info("DRY RUN — model not loaded")
        model     = None
        tokenizer = None

    # Extraction loop
    total     = len(stimuli)
    completed = 0
    skipped   = 0
    errors    = 0
    start     = time.time()

    log.info(f"\nExtracting activations: {total} stimuli × {n_layers} layers\n")

    for i, stimulus in enumerate(stimuli):
        code    = stimulus["stimulus_code"]
        h5_path = out_dir / f"{code}.h5"

        # Resume check
        if args.resume and already_extracted(h5_path):
            log.info(f"  [{i+1:03d}/{total}] {code} — skipped (already extracted)")
            skipped += 1
            continue

        if args.dry_run:
            log.info(f"  [{i+1:03d}/{total}] {code} — DRY RUN "
                     f"(would extract {n_layers} layers × {res_dim} dims)")
            completed += 1
            continue

        try:
            t0 = time.time()
            log.info(f"  [{i+1:03d}/{total}] {code} "
                     f"({stimulus['condition']}/{stimulus['valence']}, "
                     f"{stimulus['word_count']} words)...")

            layer_activations = extract_one_stimulus(
                model, tokenizer, stimulus, n_layers, device
            )

            save_activations_h5(
                h5_path, stimulus, layer_activations,
                hf_model_id, meta
            )

            elapsed = time.time() - t0
            size_mb = h5_path.stat().st_size / 1e6
            log.info(f"    ✓ {len(layer_activations)} layers saved "
                     f"({size_mb:.1f} MB) in {elapsed:.1f}s")
            completed += 1

        except Exception as e:
            log.error(f"    ✗ Failed for {code}: {e}")
            errors += 1
            continue

        # Progress every 25 stimuli
        if (i + 1) % 25 == 0:
            elapsed   = time.time() - start
            rate      = completed / elapsed if elapsed > 0 else 0
            remaining = (total - completed - skipped) / rate if rate > 0 else 0
            log.info(
                f"\n  Progress: {completed}/{total} | "
                f"skipped={skipped} errors={errors} | "
                f"rate={rate:.2f}/s | ETA={remaining/60:.1f}min\n"
            )

    # Summary
    elapsed = time.time() - start
    log.info("\n" + "=" * 60)
    log.info("Extraction Complete")
    log.info(f"  Model:      {shortname}")
    log.info(f"  Completed:  {completed}")
    log.info(f"  Skipped:    {skipped}")
    log.info(f"  Errors:     {errors}")
    log.info(f"  Total time: {elapsed/60:.1f} minutes")

    if not args.dry_run and completed > 0:
        total_size = sum(
            (out_dir / f"{s['stimulus_code']}.h5").stat().st_size
            for s in stimuli
            if (out_dir / f"{s['stimulus_code']}.h5").exists()
        ) / 1e9
        log.info(f"  Total size: {total_size:.2f} GB")
        log.info(f"  Output dir: {out_dir}")
        log.info(f"\n  Next: python3 validate_extraction.py --model {shortname}")

    log.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Extract LLaMA residual stream activations for topology study"
    )
    parser.add_argument(
        "--model", type=str,
        required=True,
        help="HuggingFace model ID (e.g. meta-llama/Meta-Llama-3-8B-Instruct)"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Confirm setup without loading model or writing files"
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip stimuli with existing HDF5 files"
    )
    parser.add_argument(
        "--test-stimulus", type=str, default=None,
        help="Run a single stimulus by code (e.g. A-P-01)"
    )
    args = parser.parse_args()
    run_extraction(args)


if __name__ == "__main__":
    main()
