#!/usr/bin/env python3
"""
extract_cloud.py  —  TRIBE topology study, cloud extraction
HuggingFace native only. No TransformerLens dependency.
Designed for Vast.ai / RunPod 8x H200 instance.

Loads stimuli from stimuli_all.json (generated on Regulus via export_stimuli.py).
This means all conditions A-H are automatically included without modifying this file.

Usage:
    python3 extract_cloud.py --model meta-llama/Llama-3.1-405B-Instruct
    python3 extract_cloud.py --model meta-llama/Llama-3.1-405B-Instruct --dry-run
    python3 extract_cloud.py --model meta-llama/Llama-3.1-405B-Instruct --resume
    python3 extract_cloud.py --model meta-llama/Llama-3.1-405B-Instruct --test-stimulus A-P-01
    python3 extract_cloud.py --model meta-llama/Llama-3.1-405B-Instruct --conditions D E F G H

Output:
    ~/outputs/llama_raw/<shortname>/<stimulus_code>.h5

Transfer to Regulus after completion:
    rsync -avz --progress --partial ~/outputs/ \\
        daedalus2025@<REGULUS_IP>:~/Regulus/research/tribe_topology_study/outputs/

Then on Regulus:
    python3 import_activations.py --model llama-3-405b --resume
"""

import argparse
import gc
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── Paths ─────────────────────────────────────────────────────────────────────
OUTPUTS_DIR  = Path.home() / "outputs" / "llama_raw"
LOG_DIR      = Path.home() / "logs"
STIMULI_FILE = Path(__file__).parent / "stimuli_all.json"

LOG_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Logging ───────────────────────────────────────────────────────────────────
log_file = LOG_DIR / f"extraction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_file),
    ]
)
log = logging.getLogger(__name__)

# ── Model registry ────────────────────────────────────────────────────────────
MODEL_REGISTRY = {
    "meta-llama/Llama-3.1-405B-Instruct": {
        "shortname":    "llama-3-405b",
        "n_layers":     126,
        "residual_dim": 16384,
        "dtype":        torch.float16,
    },
    "meta-llama/Llama-3.1-70B-Instruct": {
        "shortname":    "llama-3-70b",
        "n_layers":     80,
        "residual_dim": 8192,
        "dtype":        torch.float16,
    },
    "meta-llama/Meta-Llama-3-8B-Instruct": {
        "shortname":    "llama-3-8b",
        "n_layers":     32,
        "residual_dim": 4096,
        "dtype":        torch.float16,
    },
}


# ── Stimulus loading ──────────────────────────────────────────────────────────

def load_stimuli(conditions=None, test_stimulus=None):
    """
    Load stimuli from stimuli_all.json.
    Each row: [code, condition, target_system, valence, label, text]

    conditions: optional list of condition letters to filter (e.g. ['D','E'])
    test_stimulus: optional single stimulus code to run
    """
    if not STIMULI_FILE.exists():
        log.error(f"Stimuli file not found: {STIMULI_FILE}")
        log.error("Generate it on Regulus with:")
        log.error("  python3 export_stimuli.py")
        log.error("Then upload alongside this script.")
        sys.exit(1)

    with open(STIMULI_FILE) as f:
        all_stimuli = json.load(f)

    log.info(f"Loaded {len(all_stimuli)} stimuli from {STIMULI_FILE}")

    if test_stimulus:
        filtered = [s for s in all_stimuli if s[0] == test_stimulus]
        if not filtered:
            log.error(f"Stimulus '{test_stimulus}' not found in stimuli file.")
            sys.exit(1)
        log.info(f"[TEST] Single stimulus: {test_stimulus}")
        return filtered

    if conditions:
        filtered = [s for s in all_stimuli if s[1] in conditions]
        log.info(f"Filtered to conditions {conditions}: {len(filtered)} stimuli")
        return filtered

    return all_stimuli


# ── GPU memory helpers ────────────────────────────────────────────────────────

def get_gpu_memory_map():
    mem = {}
    for i in range(torch.cuda.device_count()):
        total_gb = torch.cuda.get_device_properties(i).total_memory / (1024**3)
        mem[i] = f"{int(total_gb - 3)}GiB"
    return mem


def build_device_map_kwargs(meta):
    n_gpus = torch.cuda.device_count()
    if n_gpus == 0:
        return {"device_map": "cpu"}
    mem_map = get_gpu_memory_map()
    log.info(f"  GPUs available: {n_gpus}")
    for idx, mem in mem_map.items():
        log.info(f"    GPU {idx}: {mem} usable")
    return {"device_map": "auto", "max_memory": mem_map}


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model_and_tokenizer(hf_model_id, meta):
    log.info(f"Loading tokenizer: {hf_model_id}")
    tokenizer = AutoTokenizer.from_pretrained(hf_model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device_kwargs = build_device_map_kwargs(meta)
    log.info(f"Loading model weights ({meta['dtype']}) with device_map=auto ...")
    t0 = time.time()

    model = AutoModelForCausalLM.from_pretrained(
        hf_model_id,
        torch_dtype=meta["dtype"],
        output_hidden_states=True,
        **device_kwargs,
    )
    model.eval()

    log.info(f"  Loaded in {(time.time()-t0)/60:.1f} minutes.")
    if torch.cuda.device_count() > 0:
        log.info("  VRAM per GPU:")
        for i in range(torch.cuda.device_count()):
            used  = torch.cuda.memory_allocated(i) / (1024**3)
            total = torch.cuda.get_device_properties(i).total_memory / (1024**3)
            log.info(f"    GPU {i}: {used:.1f} / {total:.1f} GiB")

    return model, tokenizer


# ── Extraction ────────────────────────────────────────────────────────────────

def extract_one_stimulus(model, tokenizer, text, n_layers):
    tokens = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    first_param = next(model.parameters())
    input_ids   = tokens["input_ids"].to(first_param.device)

    with torch.inference_mode():
        outputs = model(input_ids, output_hidden_states=True)

    hidden_states = outputs.hidden_states
    activations   = {}
    for layer_idx in range(n_layers):
        hs_idx = layer_idx + 1
        if hs_idx >= len(hidden_states):
            break
        vec = hidden_states[hs_idx][0, -1, :].detach().cpu().float().numpy()
        activations[layer_idx] = vec

    return activations


def save_activations_h5(h5_path, stimulus, layer_acts, hf_model_id, meta):
    code, cond, target, valence, label, text = stimulus
    h5_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(h5_path, "w") as f:
        f.attrs["stimulus_code"]  = code
        f.attrs["condition"]      = cond
        f.attrs["target_system"]  = target
        f.attrs["valence"]        = valence
        f.attrs["category"]       = label
        f.attrs["text"]           = text
        f.attrs["model_name"]     = hf_model_id
        f.attrs["shortname"]      = meta["shortname"]
        f.attrs["n_layers"]       = meta["n_layers"]
        f.attrs["residual_dim"]   = meta["residual_dim"]
        f.attrs["extraction_pos"] = "final_token"
        f.attrs["timestamp"]      = datetime.utcnow().isoformat()

        grp = f.create_group("activations")
        for layer_idx, vec in layer_acts.items():
            grp.create_dataset(
                f"layer_{layer_idx:03d}",
                data=vec,
                compression="gzip",
                compression_opts=4,
            )


# ── Main loop ─────────────────────────────────────────────────────────────────

def run_extraction(hf_model_id, resume, conditions, test_stimulus, dry_run):
    if hf_model_id not in MODEL_REGISTRY:
        log.error(f"Unknown model: {hf_model_id}")
        log.error(f"Available: {list(MODEL_REGISTRY.keys())}")
        sys.exit(1)

    meta      = MODEL_REGISTRY[hf_model_id]
    shortname = meta["shortname"]
    n_layers  = meta["n_layers"]
    out_dir   = OUTPUTS_DIR / shortname

    log.info("=" * 60)
    log.info("TRIBE Topology Study — Cloud Extraction")
    log.info(f"  Model:      {hf_model_id}")
    log.info(f"  Shortname:  {shortname}")
    log.info(f"  Layers:     {n_layers}")
    log.info(f"  Conditions: {conditions or 'ALL'}")
    log.info(f"  Dry run:    {dry_run}")
    log.info(f"  Resume:     {resume}")
    log.info("=" * 60)

    stimuli = load_stimuli(conditions=conditions, test_stimulus=test_stimulus)

    # Condition breakdown
    from collections import Counter
    cond_counts = Counter(s[1] for s in stimuli)
    log.info(f"Stimulus breakdown: {dict(sorted(cond_counts.items()))}")

    if dry_run:
        log.info(f"\n[DRY RUN] Would extract {len(stimuli)} stimuli × {n_layers} layers")
        log.info(f"[DRY RUN] GPUs available: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            log.info(f"  GPU {i}: {p.name}, {p.total_memory/(1024**3):.0f} GiB")
        log.info("[DRY RUN] Complete — no weights loaded.")
        return

    model, tokenizer = load_model_and_tokenizer(hf_model_id, meta)

    total     = len(stimuli)
    completed = 0
    skipped   = 0
    errors    = 0
    start     = time.time()

    for i, stimulus in enumerate(stimuli):
        code    = stimulus[0]
        h5_path = out_dir / f"{code}.h5"

        if resume and h5_path.exists() and h5_path.stat().st_size > 0:
            log.info(f"  [{i+1:03d}/{total}] {code} — SKIP")
            skipped += 1
            continue

        try:
            text = stimulus[5]
            log.info(f"  [{i+1:03d}/{total}] {code} "
                     f"[{stimulus[1]}/{stimulus[3]}] {len(text.split())}w ...")

            t0         = time.time()
            layer_acts = extract_one_stimulus(model, tokenizer, text, n_layers)
            save_activations_h5(h5_path, stimulus, layer_acts, hf_model_id, meta)

            elapsed = time.time() - t0
            size_mb = h5_path.stat().st_size / 1e6
            log.info(f"    ✓ {len(layer_acts)} layers  {size_mb:.1f} MB  {elapsed:.1f}s")
            completed += 1

        except Exception as e:
            log.error(f"    ✗ {code}: {e}", exc_info=True)
            errors += 1
            continue

        if (i + 1) % 10 == 0:
            elapsed_t = time.time() - start
            rate      = completed / elapsed_t if elapsed_t > 0 else 0
            remaining = (total - completed - skipped) / rate if rate > 0 else 0
            log.info(f"\n  Progress: {completed}/{total} | "
                     f"skipped={skipped} errors={errors} | "
                     f"rate={rate:.2f}/s | ETA={remaining/60:.1f}min\n")

    elapsed_total = time.time() - start
    total_gb = sum(
        (out_dir / f"{s[0]}.h5").stat().st_size
        for s in stimuli if (out_dir / f"{s[0]}.h5").exists()
    ) / 1e9

    log.info("\n" + "=" * 60)
    log.info("Extraction Complete")
    log.info(f"  Completed:  {completed}")
    log.info(f"  Skipped:    {skipped}")
    log.info(f"  Errors:     {errors}")
    log.info(f"  Time:       {elapsed_total/60:.1f} minutes")
    log.info(f"  Size:       {total_gb:.2f} GB in {out_dir}")
    log.info("")
    log.info("Transfer to Regulus:")
    log.info(f"  rsync -avz --progress --partial ~/outputs/ \\")
    log.info(f"    daedalus2025@<REGULUS_IP>:"
             f"~/Regulus/research/tribe_topology_study/outputs/")
    log.info(f"  # Then: python3 import_activations.py --model {shortname} --resume")
    log.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="TRIBE topology study — HF-native cloud extraction"
    )
    parser.add_argument("--model", required=True,
                        help="HuggingFace model ID")
    parser.add_argument("--dry-run", action="store_true",
                        help="Check setup without loading weights")
    parser.add_argument("--resume", action="store_true",
                        help="Skip stimuli with existing HDF5 files")
    parser.add_argument("--test-stimulus", type=str, default=None,
                        help="Run single stimulus by code")
    parser.add_argument("--conditions", nargs="+", default=None,
                        help="Only extract these conditions e.g. --conditions D E F G H")
    args = parser.parse_args()

    run_extraction(
        hf_model_id=args.model,
        resume=args.resume,
        conditions=args.conditions,
        test_stimulus=args.test_stimulus,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()