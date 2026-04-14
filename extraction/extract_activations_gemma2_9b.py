import os
#!/usr/bin/env python3
"""
extract_activations_gemma2_9b.py
Residual stream activation extraction for Gemma 2 9B — all 8 conditions.

Modelled directly on extract_activations.py but uses HuggingFace native
instead of TransformerLens. Gemma 2's alternating local/global attention
and logit soft-capping are not fully supported in TransformerLens.

Usage:
    python3 extract_activations_gemma2_9b.py --dry-run
    python3 extract_activations_gemma2_9b.py --test-stimulus A-P-01
    python3 extract_activations_gemma2_9b.py
    python3 extract_activations_gemma2_9b.py --resume

Output:
    outputs/llama_raw/gemma-2-9b/<stimulus_code>.h5

After extraction:
    python3 validate_extraction.py --model gemma-2-9b
    python3 import_activations.py --model gemma-2-9b
"""

import argparse
import logging
import sys
import time
from collections import Counter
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

# ── Model config ──────────────────────────────────────────────────────────────
HF_MODEL_ID  = "google/gemma-2-9b-it"
MODEL_SHORT  = "gemma-2-9b"
N_LAYERS     = 43      # embedding layer 0 + 42 transformer layers
RESIDUAL_DIM = 3584
DEVICE       = "cuda:0"
DTYPE        = torch.float16
MAX_LENGTH   = 512

EXTRACTION_POSITION = "final_token"

# ── DB helpers ────────────────────────────────────────────────────────────────

def get_conn():
    return psycopg2.connect(**DB_CONFIG)


def load_stimuli(conn, test_code=None):
    """Load all 400 stimuli across all 8 conditions."""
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
    stimuli = [dict(r) for r in rows]
    counts  = Counter(s["condition"] for s in stimuli)
    log.info(f"Loaded {len(stimuli)} stimuli across {len(counts)} conditions:")
    for cond in sorted(counts):
        log.info(f"  Condition {cond}: {counts[cond]} stimuli")
    return stimuli


def get_model_id_from_db(conn, shortname):
    with conn.cursor() as cur:
        cur.execute(
            "SELECT model_id FROM model_registry WHERE model_name = %s",
            (shortname,)
        )
        row = cur.fetchone()
    if not row:
        log.error(
            f"Model '{shortname}' not found in model_registry. "
            f"Add it before running extraction."
        )
        sys.exit(1)
    return row[0]


def already_extracted(h5_path: Path) -> bool:
    if not h5_path.exists() or h5_path.stat().st_size == 0:
        return False
    try:
        with h5py.File(h5_path, "r") as f:
            return len(f["activations"].keys()) == N_LAYERS
    except Exception:
        return False


# ── HDF5 writer ───────────────────────────────────────────────────────────────

def save_activations_h5(path: Path, stimulus: dict, activations: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["stimulus_code"]  = stimulus["stimulus_code"]
        f.attrs["stimulus_id"]    = stimulus["stimulus_id"]
        f.attrs["condition"]      = stimulus["condition"]
        f.attrs["valence"]        = stimulus["valence"]
        f.attrs["model_name"]     = MODEL_SHORT
        f.attrs["model_id"]       = HF_MODEL_ID
        f.attrs["n_layers"]       = N_LAYERS
        f.attrs["residual_dim"]   = RESIDUAL_DIM
        f.attrs["extraction_pos"] = EXTRACTION_POSITION
        f.attrs["timestamp"]      = datetime.now().isoformat()

        grp = f.create_group("activations")
        for layer_idx, vec in activations.items():
            grp.create_dataset(
                f"layer_{layer_idx:03d}",
                data=vec.astype(np.float32),
                compression="gzip",
                compression_opts=4,
            )


# ── Core extraction ───────────────────────────────────────────────────────────

def extract_one_stimulus(model, tokenizer, stimulus: dict) -> dict:
    """
    Run one stimulus through Gemma 2 9B and extract residual stream
    activations at every layer via output_hidden_states=True.

    HuggingFace hidden_states tuple: (n_layers + 1) tensors
        index 0     = embedding output (before any transformer layer)
        index 1..N  = output of transformer layers 1..N
    Shape per tensor: (batch, seq_len, hidden_dim)
    We take the final token position and cast fp16 -> fp32 before saving.
    """
    tokens   = tokenizer(
        stimulus["stimulus_text"],
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
    ).to(DEVICE)
    n_tokens = tokens["input_ids"].shape[1]

    with torch.inference_mode():
        outputs = model(**tokens, output_hidden_states=True)

    hidden_states = outputs.hidden_states
    assert len(hidden_states) == N_LAYERS, (
        f"Expected {N_LAYERS} hidden states, got {len(hidden_states)}. "
        f"Check N_LAYERS matches model config."
    )

    activations = {}
    for layer_idx, hs in enumerate(hidden_states):
        if EXTRACTION_POSITION == "final_token":
            vec = hs[0, -1, :].float().cpu().numpy()
        else:
            vec = hs[0, :, :].float().mean(dim=0).cpu().numpy()
        activations[layer_idx] = vec

    log.debug(f"  Extracted {len(activations)} layers, {n_tokens} tokens")
    return activations


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Extract Gemma 2 9B residual stream activations — all 8 conditions"
    )
    parser.add_argument("--dry-run",       action="store_true",
                        help="Confirm setup without loading model or writing files")
    parser.add_argument("--resume",        action="store_true",
                        help="Skip stimuli with existing complete HDF5 files")
    parser.add_argument("--test-stimulus", type=str, default=None,
                        help="Run a single stimulus by code (e.g. A-P-01)")
    args = parser.parse_args()

    out_dir = OUTPUTS_DIR / MODEL_SHORT
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info("Gemma 2 9B Activation Extraction — Topology Study")
    log.info(f"Model:      {HF_MODEL_ID}")
    log.info(f"Shortname:  {MODEL_SHORT}")
    log.info(f"Layers:     {N_LAYERS}")
    log.info(f"Res dim:    {RESIDUAL_DIM}")
    log.info(f"Device:     {DEVICE}")
    log.info(f"Output dir: {out_dir}")
    log.info(f"Dry run:    {args.dry_run}")
    log.info("=" * 60)

    # DB
    conn     = get_conn()
    stimuli  = load_stimuli(conn, test_code=args.test_stimulus)
    model_id = get_model_id_from_db(conn, MODEL_SHORT)
    conn.close()
    log.info(f"✓ DB OK | model_id={model_id}")

    # GPU info
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i)
            mem  = torch.cuda.get_device_properties(i).total_memory / 1e9
            log.info(f"GPU {i}: {name} ({mem:.1f} GB)")
    else:
        log.warning("No CUDA devices found")

    # Resume filter
    if args.resume:
        before         = len(stimuli)
        stimuli        = [s for s in stimuli
                          if not already_extracted(out_dir / f"{s['stimulus_code']}.h5")]
        skipped_resume = before - len(stimuli)
        log.info(f"Resume: {skipped_resume} already complete, {len(stimuli)} remaining")
    else:
        skipped_resume = 0

    # Load model
    if not args.dry_run:
        log.info(f"\nLoading {HF_MODEL_ID} in fp16...")
        log.info("Expected VRAM: ~18GB — ensure no other processes on GPU")

        from transformers import AutoTokenizer, AutoModelForCausalLM

        tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID)
        tokenizer.padding_side = "left"

        model = AutoModelForCausalLM.from_pretrained(
            HF_MODEL_ID,
            torch_dtype=DTYPE,
            device_map=DEVICE,           # single device — do not use "auto" with mixed PCIe
            attn_implementation="eager", # safe on 3090, avoids flash-attn dependency
        )
        model.eval()

        used  = torch.cuda.memory_allocated(0) / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        log.info(f"✓ Model loaded. VRAM: {used:.1f} / {total:.1f} GB")

        assert model.config.num_hidden_layers == N_LAYERS - 1, (
            f"Expected {N_LAYERS - 1} transformer layers, "
            f"got {model.config.num_hidden_layers}. Update N_LAYERS in script."
        )
    else:
        log.info("DRY RUN — tokenizer only")
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID)
        model     = None

    # Extraction loop
    total     = len(stimuli)
    completed = 0
    skipped   = skipped_resume
    errors    = 0
    start     = time.time()

    log.info(f"\nExtracting activations: {total} stimuli x {N_LAYERS} layers\n")

    for i, stimulus in enumerate(stimuli):
        code    = stimulus["stimulus_code"]
        h5_path = out_dir / f"{code}.h5"

        if args.dry_run:
            log.info(f"  [{i+1:03d}/{total}] {code} — DRY RUN "
                     f"(would extract {N_LAYERS} layers x {RESIDUAL_DIM} dims)")
            completed += 1
            continue

        try:
            t0 = time.time()
            log.info(f"  [{i+1:03d}/{total}] {code} "
                     f"({stimulus['condition']}/{stimulus['valence']}, "
                     f"{stimulus['word_count']} words)...")

            layer_activations = extract_one_stimulus(model, tokenizer, stimulus)
            save_activations_h5(h5_path, stimulus, layer_activations)

            elapsed = time.time() - t0
            size_mb = h5_path.stat().st_size / 1e6
            log.info(f"    + {len(layer_activations)} layers saved "
                     f"({size_mb:.1f} MB) in {elapsed:.1f}s")
            completed += 1

        except Exception as e:
            log.error(f"    x Failed for {code}: {e}")
            if h5_path.exists():
                h5_path.unlink()
            errors += 1
            continue

        if (i + 1) % 25 == 0:
            elapsed_total = time.time() - start
            rate          = completed / elapsed_total if elapsed_total > 0 else 0
            remaining     = (total - completed) / rate if rate > 0 else 0
            log.info(
                f"\n  Progress: {completed}/{total} | "
                f"skipped={skipped} errors={errors} | "
                f"rate={rate:.2f}/s | ETA={remaining/60:.1f}min\n"
            )

    # Summary
    elapsed_total = time.time() - start
    log.info("\n" + "=" * 60)
    log.info("Extraction Complete")
    log.info(f"  Model:      {MODEL_SHORT}")
    log.info(f"  Completed:  {completed}")
    log.info(f"  Skipped:    {skipped}")
    log.info(f"  Errors:     {errors}")
    log.info(f"  Total time: {elapsed_total/60:.1f} minutes")

    if not args.dry_run and completed > 0:
        total_size = sum(
            (out_dir / f"{s['stimulus_code']}.h5").stat().st_size
            for s in stimuli
            if (out_dir / f"{s['stimulus_code']}.h5").exists()
        ) / 1e9
        log.info(f"  Total size: {total_size:.2f} GB")
        log.info(f"  Output dir: {out_dir}")
        log.info(f"\n  Next: python3 validate_extraction.py --model {MODEL_SHORT}")

    log.info("=" * 60)

    if errors > 0:
        log.warning(f"{errors} stimuli failed — re-run with --resume to retry.")
        sys.exit(1)


if __name__ == "__main__":
    main()