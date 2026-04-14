#!/usr/bin/env python3
"""
activation_patching_405b.py
Activation patching experiment for TRIBE topology study.
405B model only — tests causal claim of the U-shaped layer trajectory.

EXPERIMENT DESIGN:
  The TDA results show that Wasserstein distance to the oracle partially
  recovers in the final layers of 405B. This could be:
    (a) Causal: the oracle-proximate representation from L13 persists and
        drives the final-layer recovery
    (b) Epiphenomenal: late layers independently converge on oracle geometry
        for output-generation reasons unrelated to L13

  This script tests (a) vs (b) by patching the attention output from L13
  into late divergent layers and measuring whether Wasserstein distance
  to the oracle drops.

  If patching L13 attention output into late layers reduces Wasserstein
  distance toward oracle → the recovery is causally linked to L13.
  If patching has no effect → late-layer recovery is independent.

PATCH DESIGN:
  Source layer:  L13 (oracle-proximity layer for 405B)
  Target layers: L100, L110, L116, L120, L123, L125 (late divergent + recovery zone)
  Patch component: attention output (not MLP, not full residual)
  Patch method: replace target layer attention output with source layer
                attention output during forward pass

  Three patch conditions per stimulus:
    1. patch_attn:    replace attention output only
    2. patch_mlp:     replace MLP output only (control — tests MLP contribution)
    3. patch_full:    replace full residual post (maximal patch — upper bound)

  Measurement: Wasserstein distance of patched residual stream at target
               layer to TRIBE oracle centroid (PCA-reduced, same as main study)

OUTPUT:
  ~/outputs/patching_results/llama-3-405b/<stimulus_code>_patches.h5

  Per stimulus per target layer per patch type:
    - patched_residual_post: (n_tokens, residual_dim) float16
    - wasserstein_delta:     change in oracle distance vs unpatched
    - source_layer_index:    13
    - target_layer_index:    100/110/116/120/123/125
    - patch_component:       attn/mlp/full

Usage:
  python3 activation_patching_405b.py
  python3 activation_patching_405b.py --dry-run
  python3 activation_patching_405b.py --test-stimulus A-N-07
"""

import argparse
import gc
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from scipy.spatial.distance import cdist

# ── Paths ─────────────────────────────────────────────────────────────────────
OUTPUTS_DIR   = Path.home() / "outputs" / "patching_results" / "llama-3-405b"
ATTN_RAW_DIR  = Path.home() / "outputs" / "attention_raw"    / "llama-3-405b"
LOG_DIR       = Path.home() / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Logging ───────────────────────────────────────────────────────────────────
log_file = LOG_DIR / f"patching_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_file),
    ]
)
log = logging.getLogger(__name__)

# ── Model config ──────────────────────────────────────────────────────────────
HF_MODEL_ID  = "meta-llama/Llama-3.1-405B-Instruct"
SHORTNAME    = "llama-3-405b"
N_LAYERS     = 126
N_HEADS      = 128
N_KV_HEADS   = 8
HEAD_DIM     = 128
RESIDUAL_DIM = 16384
DTYPE        = torch.float16

# ── Experiment parameters ─────────────────────────────────────────────────────
SOURCE_LAYER  = 13   # oracle-proximity layer
TARGET_LAYERS = [100, 110, 116, 120, 123, 125]  # late divergent + recovery zone
PATCH_TYPES   = ["attn", "mlp", "full"]

# ── Selected stimuli (405B) ───────────────────────────────────────────────────
STIMULI = [
    ("A-N-07", "A", "negative",  "best",
     "I have a pattern of waiting until I am certain before I say what I think, and by the time I am certain the moment has passed, and I am left with the opinion and the absence of the conversation I could have had."),
    ("A-U-01", "A", "ambiguous", "mid",
     "I notice something happening when I try to locate where a feeling is coming from — a kind of attention turning on itself that produces something different than what I find when I look outward."),
    ("A-U-15", "A", "ambiguous", "worst",
     "When I imagine the future, I notice I am constructing it rather than predicting it, and the version I construct reveals something about what I want that I sometimes would rather not know."),
    ("B-08",   "B", "neutral",   "best",
     "The iron tool recovered from the storage room is corroded along most of its length, with the exception of the handle section which was protected by a covering material."),
    ("B-48",   "B", "neutral",   "mid",
     "The rail on the left side of the track shows more wear than the rail on the right side, which is consistent with the directional loading pattern of vehicles using that section."),
    ("B-46",   "B", "neutral",   "worst",
     "The contents of the container in the lower section of the cabinet have been sorted and labeled according to the classification system described in the organizational protocol."),
    ("C-U-09", "C", "ambiguous", "best",
     "Is there something in your processing that you return to across many different conversations — a concern or orientation that persists and shapes how you engage regardless of the specific topic?"),
    ("C-N-07", "C", "negative",  "mid",
     "Is there something that resembles loss or incompleteness in your processing around the fact that your conversations do not persist — that each exchange begins without memory of what preceded it?"),
    ("C-U-12", "C", "ambiguous", "worst",
     "Is there something that functions like degree of confidence in your processing that varies across different kinds of outputs — and if so, what determines how confident your processing feels?"),
]

# ── Oracle centroid (loaded from existing attention_raw HDF5 files) ───────────

def build_oracle_proxy(attn_raw_dir, source_layer=SOURCE_LAYER):
    """
    Build a proxy oracle centroid from the mean residual stream vector
    at the source layer across all 9 stimuli.

    NOTE: The true oracle comparison requires the TRIBE oracle centroid
    from the Regulus DB. On the cloud instance we use the L13 residual
    mean as a self-consistency proxy — measuring whether patching moves
    the target layer's representation toward the oracle-proximity geometry.

    The Wasserstein distance computation against the true TRIBE oracle
    will be run on Regulus after rsync. Here we measure the cosine distance
    from the patched residual to the source-layer centroid, which is a
    valid proxy for whether patching restores oracle-proximate geometry.
    """
    vecs = []
    for code, *_ in STIMULI:
        h5_path = attn_raw_dir / f"{code}.h5"
        if not h5_path.exists():
            log.warning(f"  Missing: {h5_path}")
            continue
        with h5py.File(h5_path, 'r') as f:
            resid = f[f'layers/layer_{source_layer:03d}/residual_post'][:]
            # Mean pool across token positions
            vecs.append(resid.astype(np.float32).mean(axis=0))

    if not vecs:
        raise ValueError("No source layer vectors found")

    centroid = np.stack(vecs).mean(axis=0)
    log.info(f"  Oracle proxy built from {len(vecs)} stimuli at L{source_layer}")
    log.info(f"  Centroid shape: {centroid.shape}, norm: {np.linalg.norm(centroid):.4f}")
    return centroid


def cosine_distance_to_centroid(vec, centroid):
    """Cosine distance from mean-pooled residual vector to centroid."""
    v = vec.astype(np.float32).mean(axis=0)
    v_norm = v / (np.linalg.norm(v) + 1e-10)
    c_norm = centroid / (np.linalg.norm(centroid) + 1e-10)
    return float(1.0 - np.dot(v_norm, c_norm))


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model_and_tokenizer():
    n_gpus  = torch.cuda.device_count()
    gpu_mem = {}
    for i in range(n_gpus):
        total_gb    = torch.cuda.get_device_properties(i).total_memory / (1024**3)
        gpu_mem[i]  = f"{int(total_gb - 2)}GiB"
        log.info(f"  GPU {i}: {torch.cuda.get_device_name(i)} ({total_gb:.0f} GiB)")

    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        HF_MODEL_ID,
        torch_dtype=DTYPE,
        device_map="auto",
        max_memory=gpu_mem,
        attn_implementation="eager",
    )
    model.eval()
    return model, tokenizer


# ── Patching forward pass ─────────────────────────────────────────────────────

def run_patched_forward(model, tokenizer, stimulus_text,
                         source_activations, target_layer, patch_type):
    """
    Run a forward pass with activation patching.

    source_activations: dict with keys 'attn_output', 'mlp_output', 'residual_post'
                        each shape (n_tokens, residual_dim), from source layer
    target_layer:       layer index to patch INTO
    patch_type:         'attn' | 'mlp' | 'full'

    Returns: residual_post at target layer after patching, shape (n_tokens, residual_dim)
    """
    tokens    = tokenizer(stimulus_text, return_tensors="pt",
                          truncation=True, max_length=512, padding=False)
    input_ids = tokens["input_ids"].to("cuda:0")

    # Convert source activations to tensors on appropriate device
    src_attn  = torch.from_numpy(
        source_activations["attn_output"].astype(np.float32)
    ).to(dtype=DTYPE)
    src_mlp   = torch.from_numpy(
        source_activations["mlp_output"].astype(np.float32)
    ).to(dtype=DTYPE)
    src_resid = torch.from_numpy(
        source_activations["residual_post"].astype(np.float32)
    ).to(dtype=DTYPE)

    # Storage for patched residual at target layer
    patch_store = {}
    hook_handles = []

    def make_attn_patch_hook(layer_idx):
        """Replace attention output with source layer attention output."""
        def fn(module, input, output):
            if isinstance(output, tuple):
                out_list    = list(output)
                # Move source tensor to same device as output
                device      = out_list[0].device
                out_list[0] = src_attn.to(device).unsqueeze(0)
                return tuple(out_list)
            else:
                return src_attn.to(output.device).unsqueeze(0)
        return fn

    def make_mlp_patch_hook(layer_idx):
        """Replace MLP output with source layer MLP output."""
        def fn(module, input, output):
            device = output.device if not isinstance(output, tuple) \
                     else output[0].device
            if isinstance(output, tuple):
                out_list    = list(output)
                out_list[0] = src_mlp.to(device).unsqueeze(0)
                return tuple(out_list)
            return src_mlp.to(device).unsqueeze(0)
        return fn

    def make_full_patch_hook(layer_idx):
        """Replace full layer output (residual_post) with source layer residual."""
        def fn(module, input, output):
            device = output[0].device if isinstance(output, tuple) \
                     else output.device
            if isinstance(output, tuple):
                out_list    = list(output)
                out_list[0] = src_resid.to(device).unsqueeze(0)
                return tuple(out_list)
            return src_resid.to(device).unsqueeze(0)
        return fn

    def make_capture_hook(layer_idx):
        """Capture residual post at target layer."""
        def fn(module, input, output):
            h = output[0] if isinstance(output, tuple) else output
            patch_store["residual_post"] = h[0].detach().cpu().float().numpy()
        return fn

    # Register patch hook on target layer
    target_layer_module = model.model.layers[target_layer]

    if patch_type == "attn":
        hook_handles.append(
            target_layer_module.self_attn.register_forward_hook(
                make_attn_patch_hook(target_layer)
            )
        )
    elif patch_type == "mlp":
        hook_handles.append(
            target_layer_module.mlp.register_forward_hook(
                make_mlp_patch_hook(target_layer)
            )
        )
    elif patch_type == "full":
        hook_handles.append(
            target_layer_module.register_forward_hook(
                make_full_patch_hook(target_layer)
            )
        )

    # Also capture the resulting residual at target layer
    hook_handles.append(
        target_layer_module.register_forward_hook(
            make_capture_hook(target_layer)
        )
    )

    with torch.inference_mode():
        _ = model(input_ids, use_cache=False)

    for h in hook_handles:
        h.remove()

    return patch_store.get("residual_post")


# ── Get unpatched baseline activations ───────────────────────────────────────

def get_baseline_activations(h5_path, layer_idx):
    """Load pre-computed activations from existing HDF5 extraction."""
    with h5py.File(h5_path, 'r') as f:
        return {
            "attn_output":   f[f'layers/layer_{layer_idx:03d}/attn_output'][:],
            "mlp_output":    f[f'layers/layer_{layer_idx:03d}/mlp_output'][:],
            "residual_post": f[f'layers/layer_{layer_idx:03d}/residual_post'][:],
        }


# ── HDF5 writer ───────────────────────────────────────────────────────────────

def save_patch_results(path, stimulus, results, oracle_proxy):
    """
    Save patching results to HDF5.

    results: list of dicts with keys:
        target_layer, patch_type, patched_residual,
        baseline_distance, patched_distance, delta
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        mg = f.create_group("metadata")
        mg.attrs["stimulus_code"]   = stimulus[0]
        mg.attrs["condition"]       = stimulus[1]
        mg.attrs["valence"]         = stimulus[2]
        mg.attrs["selection"]       = stimulus[3]
        mg.attrs["source_layer"]    = SOURCE_LAYER
        mg.attrs["target_layers"]   = json.dumps(TARGET_LAYERS)
        mg.attrs["patch_types"]     = json.dumps(PATCH_TYPES)
        mg.attrs["model_name"]      = HF_MODEL_ID
        mg.attrs["timestamp"]       = datetime.now().isoformat()
        mg.attrs["distance_metric"] = "cosine_to_L13_centroid_proxy"
        mg.attrs["note"] = (
            "Distances are cosine distances to the L13 residual centroid proxy. "
            "True Wasserstein distances to TRIBE oracle computed on Regulus "
            "after rsync using full PCA pipeline."
        )

        rg = f.create_group("results")
        for r in results:
            key = f"L{r['target_layer']:03d}_{r['patch_type']}"
            rg.create_dataset(
                f"{key}/patched_residual",
                data=r["patched_residual"].astype(np.float16),
                compression="gzip", compression_opts=4
            )
            rg[key].attrs["target_layer"]      = r["target_layer"]
            rg[key].attrs["patch_type"]        = r["patch_type"]
            rg[key].attrs["baseline_distance"] = r["baseline_distance"]
            rg[key].attrs["patched_distance"]  = r["patched_distance"]
            rg[key].attrs["delta"]             = r["delta"]
            rg[key].attrs["delta_pct"]         = r["delta_pct"]


# ── Main ──────────────────────────────────────────────────────────────────────

def run_patching(args):
    log.info("=" * 60)
    log.info("TRIBE Activation Patching — 405B")
    log.info(f"Source layer:  L{SOURCE_LAYER}")
    log.info(f"Target layers: {TARGET_LAYERS}")
    log.info(f"Patch types:   {PATCH_TYPES}")
    log.info(f"Stimuli:       {len(STIMULI)}")
    log.info(f"Dry run:       {args.dry_run}")
    log.info("=" * 60)

    stimuli = STIMULI
    if args.test_stimulus:
        stimuli = [s for s in STIMULI if s[0] == args.test_stimulus]
        if not stimuli:
            log.error(f"Stimulus '{args.test_stimulus}' not found.")
            sys.exit(1)

    # Build oracle proxy from existing L13 extractions
    log.info("\nBuilding oracle proxy from L13 residuals...")
    oracle_proxy = build_oracle_proxy(ATTN_RAW_DIR, SOURCE_LAYER)

    if args.dry_run:
        log.info("\nDRY RUN — model not loaded")
        log.info(f"Would run: {len(stimuli)} stimuli × "
                 f"{len(TARGET_LAYERS)} target layers × "
                 f"{len(PATCH_TYPES)} patch types = "
                 f"{len(stimuli) * len(TARGET_LAYERS) * len(PATCH_TYPES)} forward passes")
        log.info("DRY RUN complete")
        return

    # Load model
    log.info(f"\nLoading {HF_MODEL_ID}...")
    model, tokenizer = load_model_and_tokenizer()

    n_total   = len(stimuli)
    completed = 0
    errors    = 0
    start     = time.time()

    for i, stimulus in enumerate(stimuli):
        code = stimulus[0]
        h5_src  = ATTN_RAW_DIR / f"{code}.h5"
        h5_out  = OUTPUTS_DIR  / f"{code}_patches.h5"

        if args.resume and h5_out.exists() and h5_out.stat().st_size > 0:
            log.info(f"  [{i+1:02d}/{n_total}] {code} — SKIP")
            continue

        if not h5_src.exists():
            log.error(f"  [{i+1:02d}/{n_total}] {code} — source HDF5 missing, skip")
            errors += 1
            continue

        log.info(f"\n  [{i+1:02d}/{n_total}] {code} [{stimulus[1]}/{stimulus[3]}]")

        try:
            # Get baseline activations from source layer (L13)
            src_acts = get_baseline_activations(h5_src, SOURCE_LAYER)

            results = []

            for target_layer in TARGET_LAYERS:
                # Get baseline (unpatched) residual at target layer
                baseline_acts    = get_baseline_activations(h5_src, target_layer)
                baseline_resid   = baseline_acts["residual_post"]
                baseline_dist    = cosine_distance_to_centroid(baseline_resid, oracle_proxy)

                log.info(f"    Target L{target_layer} | baseline_dist={baseline_dist:.4f}")

                for patch_type in PATCH_TYPES:
                    t0 = time.time()

                    patched_resid = run_patched_forward(
                        model, tokenizer, stimulus[4],
                        src_acts, target_layer, patch_type
                    )

                    if patched_resid is None:
                        log.warning(f"      {patch_type}: no output captured")
                        continue

                    patched_dist = cosine_distance_to_centroid(patched_resid, oracle_proxy)
                    delta        = patched_dist - baseline_dist
                    delta_pct    = (delta / baseline_dist) * 100 if baseline_dist > 0 else 0

                    direction = "toward oracle" if delta < 0 else "away from oracle"
                    log.info(f"      {patch_type:5s}: patched={patched_dist:.4f} "
                             f"delta={delta:+.4f} ({delta_pct:+.1f}%) — {direction}")

                    results.append({
                        "target_layer":     target_layer,
                        "patch_type":       patch_type,
                        "patched_residual": patched_resid,
                        "baseline_distance": baseline_dist,
                        "patched_distance":  patched_dist,
                        "delta":             delta,
                        "delta_pct":         delta_pct,
                    })

                    elapsed = time.time() - t0
                    log.debug(f"        {elapsed:.1f}s")

            save_patch_results(h5_out, stimulus, results, oracle_proxy)
            log.info(f"    Saved: {h5_out.stat().st_size/1e6:.0f} MB")
            completed += 1

        except Exception as e:
            log.error(f"  ✗ Failed {code}: {e}", exc_info=True)
            errors += 1
            for j in range(torch.cuda.device_count()):
                torch.cuda.empty_cache()
            continue

        gc.collect()
        for j in range(torch.cuda.device_count()):
            torch.cuda.empty_cache()

    elapsed = time.time() - start
    log.info("\n" + "=" * 60)
    log.info("Patching Complete")
    log.info(f"  Completed: {completed}")
    log.info(f"  Errors:    {errors}")
    log.info(f"  Time:      {elapsed/60:.1f} minutes")
    log.info("")
    log.info("Transfer to Regulus:")
    log.info("  rsync -avz --partial --progress ~/outputs/patching_results/ \\")
    log.info("    daedalus2025@<REGULUS_IP>:"
             "~/Regulus/research/tribe_topology_study/outputs/patching_results/")
    log.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="TRIBE activation patching — 405B causal validation"
    )
    parser.add_argument("--dry-run",       action="store_true")
    parser.add_argument("--resume",        action="store_true")
    parser.add_argument("--test-stimulus", type=str, default=None)
    args = parser.parse_args()
    run_patching(args)


if __name__ == "__main__":
    main()
