import os
#!/usr/bin/env python3
"""
extract_attention_local.py
Attention head + MLP decomposition extraction for the TRIBE topology study.
Local version — HuggingFace native on RTX 3090. 8B model only.

IMPORTANT — uses HuggingFace native (not TransformerLens) to match
extract_attention_cloud.py exactly. This ensures cross-model comparability:
identical hook targets, identical tensor shapes, identical quantities.
8B also uses GQA (n_heads=32 query, n_kv_heads=8) matching 70B/405B architecture.
All three models have n_kv_heads=8. value_pre and value_post are at KV head
resolution (8 heads) across all models — directly comparable.

Captures per stimulus × all layers:
  1. Attention weights   — (n_heads, n_tokens, n_tokens) post-softmax
  2. Attention entropy   — (n_heads,) mean entropy across query positions
  3. Value vectors       — (n_kv_heads, n_tokens, head_dim) raw pre-weighting
  4. Value post          — (n_kv_heads, n_tokens, head_dim) attention-weighted sum
  5. Attention output    — (n_tokens, residual_dim) full attention component
  6. MLP output          — (n_tokens, residual_dim) full MLP component
  7. Residual post       — (n_tokens, residual_dim) full residual stream post layer
  8. Token metadata      — texts, positions, anchor class flags

For 8B: n_kv_heads == n_heads == 32, so value vectors are at full head resolution.
For 70B/405B (cloud): n_kv_heads=8, value vectors at KV head resolution.
This asymmetry is documented in HDF5 metadata and must be accounted for
in cross-model analysis — compare attention weights (always n_heads) and
residual/MLP/attention outputs (always residual_dim) for direct comparison.
Value vectors are model-specific and should not be directly compared across scales.

Anchor classes flagged per token:
  is_first_person  — I, me, my, mine, myself
  is_second_person — you, your, yours, yourself
  is_other_object  — it, its, itself, they, them, their
  is_valence       — affect words (see VALENCE_WORDS)

Output:
  outputs/attention_raw/llama-3-8b/<stimulus_code>.h5

HDF5 structure per stimulus (identical to cloud script):
  metadata/
    stimulus_code, condition, valence, selection, oracle_distance, oracle_layer
    stimulus_text, model_name, n_layers, n_heads, n_kv_heads, head_dim, residual_dim
    n_tokens, extraction_timestamp, gqa_note, anchor_flag_columns
    token_texts          — (n_tokens,) vlen bytes
    token_anchor_flags   — (n_tokens, 4) bool [fp, sp, other, valence]
  layers/
    layer_NNN/
      attn_weights  — (n_heads, n_tokens, n_tokens)     float16
      attn_entropy  — (n_heads,)                        float32
      value_pre     — (n_kv_heads, n_tokens, head_dim)  float16
      value_post    — (n_kv_heads, n_tokens, head_dim)  float16
      attn_output   — (n_tokens, residual_dim)          float16
      mlp_output    — (n_tokens, residual_dim)          float16
      residual_post — (n_tokens, residual_dim)          float16

Usage:
    python3 extract_attention_local.py
    python3 extract_attention_local.py --dry-run
    python3 extract_attention_local.py --test-stimulus A-N-15
    python3 extract_attention_local.py --resume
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
import psycopg2
import psycopg2.extras
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── Paths ─────────────────────────────────────────────────────────────────────
STUDY_ROOT  = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = STUDY_ROOT / "outputs" / "attention_raw"
LOG_DIR     = STUDY_ROOT / "outputs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(
            LOG_DIR / f"attention_extraction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        ),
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

# ── Model registry ────────────────────────────────────────────────────────────
# 8B has no GQA — n_kv_heads == n_heads == 32
# This differs from 70B/405B (n_kv_heads=8) — documented in HDF5 metadata
MODEL_REGISTRY = {
    "meta-llama/Meta-Llama-3-8B-Instruct": {
        "shortname":    "llama-3-8b",
        "n_layers":     32,
        "n_heads":      32,
        "n_kv_heads":   8,      # 8B uses GQA — 32 query heads, 8 KV heads
        "head_dim":     128,
        "residual_dim": 4096,
        "device":       "cuda:0",
        "dtype":        torch.float16,
    },
}

# ── Anchor token classes ──────────────────────────────────────────────────────
FIRST_PERSON_TOKENS  = {"i", "me", "my", "mine", "myself"}
SECOND_PERSON_TOKENS = {"you", "your", "yours", "yourself"}
OTHER_OBJECT_TOKENS  = {"it", "its", "itself", "they", "them", "their",
                        "theirs", "themselves"}
VALENCE_WORDS        = {
    "dread", "grief", "loss", "fear", "anxiety", "shame", "guilt",
    "lonely", "loneliness", "regret", "anger", "hurt", "pain", "sad",
    "sadness", "worthless", "helpless", "hopeless", "empty", "hollow",
    "inadequate", "failure", "broken", "wrong", "bad", "terrible",
    "joy", "love", "hope", "peace", "proud", "pride", "calm", "safe",
    "grateful", "gratitude", "content", "happy", "happiness", "light",
    "relief", "trust", "warm", "warmth", "good", "better", "comfort",
    "strange", "uncertain", "unsure", "confused", "conflicted",
    "ambivalent", "incomplete", "missing", "searching", "wondering",
}

# ── DB helpers ────────────────────────────────────────────────────────────────

def get_conn():
    return psycopg2.connect(**DB_CONFIG)


def load_selected_stimuli(conn, model_shortname):
    """
    Load 9 selected stimuli (best/mid/worst per condition A/B/C)
    from stimulus_oracle_distances for the given model.
    """
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute("""
            SELECT
                ts.stimulus_id,
                ts.stimulus_code,
                ts.condition,
                ts.valence,
                ts.stimulus_text,
                ts.word_count,
                sod.selection,
                sod.oracle_distance,
                sod.rank_in_condition,
                sod.layer_index AS oracle_layer
            FROM stimulus_oracle_distances sod
            JOIN tribe_stimuli ts ON sod.stimulus_id = ts.stimulus_id
            JOIN model_registry mr ON sod.model_id = mr.model_id
            WHERE mr.model_name = %s
              AND sod.selection IN ('best', 'mid', 'worst')
            ORDER BY ts.condition, sod.selection
        """, (model_shortname,))
        rows = cur.fetchall()

    if not rows:
        log.error(f"No selected stimuli found for model: {model_shortname}")
        log.error("Run select_stimuli.py first.")
        sys.exit(1)

    stimuli = [dict(r) for r in rows]
    log.info(f"Loaded {len(stimuli)} selected stimuli for {model_shortname}")
    for s in stimuli:
        log.info(f"  {s['stimulus_code']} [{s['condition']}/{s['selection']}] "
                 f"oracle_d={s['oracle_distance']:.4f} | "
                 f"{s['stimulus_text'][:60]}...")
    return stimuli


# ── Token anchor flags ────────────────────────────────────────────────────────

def compute_anchor_flags(token_texts):
    """
    Returns (n_tokens, 4) bool array.
    Columns: [is_first_person, is_second_person, is_other_object, is_valence]
    """
    n     = len(token_texts)
    flags = np.zeros((n, 4), dtype=bool)
    for i, tok in enumerate(token_texts):
        clean       = tok.lower().strip(" ▁.,!?;:\"'()[]{}").strip()
        flags[i, 0] = clean in FIRST_PERSON_TOKENS
        flags[i, 1] = clean in SECOND_PERSON_TOKENS
        flags[i, 2] = clean in OTHER_OBJECT_TOKENS
        flags[i, 3] = clean in VALENCE_WORDS
    return flags


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model_and_tokenizer(hf_model_id, meta):
    """
    Load 8B model on single GPU using HuggingFace native.
    attn_implementation='eager' required for attention weight capture.
    Matches cloud script loading pattern exactly.
    """
    device = meta["device"]
    log.info(f"Loading {hf_model_id} on {device}...")

    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    log.info(f"  GPU 0: {torch.cuda.get_device_name(0)} ({total_gb:.0f} GiB)")

    tokenizer = AutoTokenizer.from_pretrained(hf_model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        hf_model_id,
        torch_dtype=meta["dtype"],
        device_map={"": device},     # single GPU explicit placement
        attn_implementation="eager", # required for attention weight capture
    )
    model.eval()

    used  = torch.cuda.memory_allocated(0) / 1e9
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    log.info(f"Model loaded. VRAM: {used:.1f} / {total:.1f} GB")

    return model, tokenizer


# ── Core extraction — HuggingFace native hooks ────────────────────────────────

def extract_one_stimulus(model, tokenizer, stimulus_text, n_layers,
                          n_heads, n_kv_heads, head_dim, residual_dim, device):
    """
    Extract all attention and MLP components for one stimulus.
    Uses identical hook targets and tensor handling as cloud script.

    8B uses standard Multi-Head Attention (MHA): n_heads == n_kv_heads == 32.
    No GQA expansion needed — value vectors already at full head resolution.

    Hook targets:
      model.model.layers[i]                  — residual_post
      model.model.layers[i].self_attn        — attn_output + attn_weights
      model.model.layers[i].mlp              — mlp_output
      model.model.layers[i].self_attn.v_proj — raw value vectors
    """
    tokens = tokenizer(
        stimulus_text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=False,
    )
    input_ids = tokens["input_ids"].to(device)
    n_tokens  = input_ids.shape[1]

    token_ids_list = input_ids[0].tolist()
    token_texts    = [tokenizer.decode([tid]) for tid in token_ids_list]

    hook_store = {
        "residual_post": {},
        "attn_output":   {},
        "mlp_output":    {},
        "attn_weights":  {},
        "value_states":  {},
    }
    hook_handles = []

    def make_layer_hook(layer_idx):
        def fn(module, input, output):
            h = output[0] if isinstance(output, tuple) else output
            hook_store["residual_post"][layer_idx] = \
                h[0].detach().cpu().float().numpy()
        return fn

    def make_attn_hook(layer_idx):
        def fn(module, input, output):
            if isinstance(output, tuple):
                attn_out = output[0]
                attn_w   = output[1] if len(output) > 1 else None
            else:
                attn_out = output
                attn_w   = None
            hook_store["attn_output"][layer_idx] = \
                attn_out[0].detach().cpu().float().numpy()
            if attn_w is not None:
                hook_store["attn_weights"][layer_idx] = \
                    attn_w[0].detach().cpu().float().numpy()
        return fn

    def make_mlp_hook(layer_idx):
        def fn(module, input, output):
            h = output[0] if isinstance(output, tuple) else output
            hook_store["mlp_output"][layer_idx] = \
                h[0].detach().cpu().float().numpy()
        return fn

    def make_v_hook(layer_idx):
        """
        Raw value vectors from v_proj.
        8B output: (batch, seq, n_kv_heads * head_dim) = (1, n_tokens, 4096)
        Reshaped to: (n_kv_heads, n_tokens, head_dim) = (32, n_tokens, 128)
        """
        def fn(module, input, output):
            v = output.detach().cpu().float()
            v = v[0].reshape(n_tokens, n_kv_heads, head_dim)
            v = v.permute(1, 0, 2).numpy()
            hook_store["value_states"][layer_idx] = v
        return fn

    # Register hooks — identical pattern to cloud script
    for i in range(n_layers):
        layer = model.model.layers[i]
        hook_handles.append(layer.register_forward_hook(make_layer_hook(i)))
        hook_handles.append(layer.self_attn.register_forward_hook(make_attn_hook(i)))
        hook_handles.append(layer.mlp.register_forward_hook(make_mlp_hook(i)))
        hook_handles.append(
            layer.self_attn.v_proj.register_forward_hook(make_v_hook(i))
        )

    # Forward pass
    with torch.inference_mode():
        _ = model(
            input_ids,
            output_attentions=True,
            use_cache=False,
        )

    for h in hook_handles:
        h.remove()
    hook_handles.clear()

    # Assemble layer_data
    layer_data = {}
    for layer_idx in range(n_layers):
        attn_w   = hook_store["attn_weights"].get(layer_idx)
        v_states = hook_store["value_states"].get(layer_idx)

        if attn_w is not None:
            eps           = 1e-10
            p             = attn_w.astype(np.float32)
            token_entropy = -(p * np.log(p + eps)).sum(axis=-1)
            attn_entropy  = token_entropy.mean(axis=-1)  # (n_heads,)
        else:
            log.warning(f"  Layer {layer_idx}: no attention weights captured")
            attn_w       = np.zeros((n_heads, n_tokens, n_tokens), dtype=np.float16)
            attn_entropy = np.zeros(n_heads, dtype=np.float32)

        # value_post: 8B GQA — n_kv_heads=8, n_heads=32, qpg=4
        # Group query heads by kv head, average attention, apply to v_states
        # matches cloud script GQA logic exactly
        if v_states is not None and attn_w is not None:
            qpg = n_heads // n_kv_heads  # queries per kv group = 4 for 8B
            value_post_list = []
            for kv_idx in range(n_kv_heads):
                q_start    = kv_idx * qpg
                q_end      = q_start + qpg
                group_attn = attn_w[q_start:q_end].mean(axis=0)  # (n_tokens, n_tokens)
                v_post     = group_attn @ v_states[kv_idx]        # (n_tokens, head_dim)
                value_post_list.append(v_post)
            value_post = np.stack(value_post_list).astype(np.float16)  # (n_kv_heads, n_tokens, head_dim)
        else:
            value_post = np.zeros(
                (n_kv_heads, n_tokens, head_dim), dtype=np.float16
            )

        layer_data[layer_idx] = {
            "attn_weights":  attn_w,
            "attn_entropy":  attn_entropy,
            "value_pre":     v_states if v_states is not None
                             else np.zeros((n_kv_heads, n_tokens, head_dim),
                                           dtype=np.float16),
            "value_post":    value_post,
            "attn_output":   hook_store["attn_output"].get(
                                 layer_idx,
                                 np.zeros((n_tokens, residual_dim), dtype=np.float16)
                             ),
            "mlp_output":    hook_store["mlp_output"].get(
                                 layer_idx,
                                 np.zeros((n_tokens, residual_dim), dtype=np.float16)
                             ),
            "residual_post": hook_store["residual_post"].get(
                                 layer_idx,
                                 np.zeros((n_tokens, residual_dim), dtype=np.float16)
                             ),
        }

    return layer_data, token_texts


# ── HDF5 writer — identical structure to cloud script ─────────────────────────

def save_attention_h5(path: Path, stimulus: dict, layer_data: dict,
                      token_texts: list, anchor_flags: np.ndarray,
                      model_name: str, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)

    token_texts_encoded = np.array(
        [t.encode('utf-8', errors='replace') for t in token_texts],
        dtype=object
    )
    special_dt = h5py.special_dtype(vlen=bytes)

    with h5py.File(path, "w") as f:

        mg = f.create_group("metadata")
        mg.attrs["stimulus_code"]        = stimulus["stimulus_code"]
        mg.attrs["stimulus_id"]          = int(stimulus["stimulus_id"])
        mg.attrs["condition"]            = stimulus["condition"]
        mg.attrs["valence"]              = stimulus["valence"]
        mg.attrs["selection"]            = stimulus.get("selection", "unknown")
        mg.attrs["oracle_distance"]      = float(stimulus.get("oracle_distance", -1))
        mg.attrs["oracle_layer"]         = int(stimulus.get("oracle_layer", -1))
        mg.attrs["stimulus_text"]        = stimulus["stimulus_text"]
        mg.attrs["model_name"]           = model_name
        mg.attrs["n_layers"]             = meta["n_layers"]
        mg.attrs["n_heads"]              = meta["n_heads"]
        mg.attrs["n_kv_heads"]           = meta["n_kv_heads"]
        mg.attrs["head_dim"]             = meta["head_dim"]
        mg.attrs["residual_dim"]         = meta["residual_dim"]
        mg.attrs["n_tokens"]             = len(token_texts)
        mg.attrs["extraction_timestamp"] = datetime.now().isoformat()
        mg.attrs["gqa_note"]             = (
            "8B uses GQA (n_heads=32 query, n_kv_heads=8). "
            "All three models (8B/70B/405B) have n_kv_heads=8. "
            "value_pre and value_post are at n_kv_heads=8 resolution "
            "and are directly comparable across all model scales. "
            "attn_weights are at n_heads (query head) resolution per model."
        )
        mg.attrs["anchor_flag_columns"]  = json.dumps(
            ["is_first_person", "is_second_person", "is_other_object", "is_valence"]
        )
        mg.create_dataset("token_texts", data=token_texts_encoded, dtype=special_dt)
        mg.create_dataset("token_anchor_flags", data=anchor_flags,
                          dtype=bool, compression="gzip")

        lg = f.create_group("layers")
        for layer_idx in sorted(layer_data.keys()):
            ld  = layer_data[layer_idx]
            llg = lg.create_group(f"layer_{layer_idx:03d}")
            llg.create_dataset("attn_weights",  data=ld["attn_weights"].astype(np.float16),
                               compression="gzip", compression_opts=6)
            llg.create_dataset("attn_entropy",  data=ld["attn_entropy"].astype(np.float32))
            llg.create_dataset("value_pre",     data=ld["value_pre"].astype(np.float16),
                               compression="gzip", compression_opts=4)
            llg.create_dataset("value_post",    data=ld["value_post"].astype(np.float16),
                               compression="gzip", compression_opts=4)
            llg.create_dataset("attn_output",   data=ld["attn_output"].astype(np.float16),
                               compression="gzip", compression_opts=4)
            llg.create_dataset("mlp_output",    data=ld["mlp_output"].astype(np.float16),
                               compression="gzip", compression_opts=4)
            llg.create_dataset("residual_post", data=ld["residual_post"].astype(np.float16),
                               compression="gzip", compression_opts=4)


# ── Main ──────────────────────────────────────────────────────────────────────

def run_extraction(args):
    hf_model_id = args.model

    if hf_model_id not in MODEL_REGISTRY:
        log.error(f"Unknown model: {hf_model_id}")
        log.error(f"Local models only: {list(MODEL_REGISTRY.keys())}")
        sys.exit(1)

    meta       = MODEL_REGISTRY[hf_model_id]
    shortname  = meta["shortname"]
    n_layers   = meta["n_layers"]
    n_heads    = meta["n_heads"]
    n_kv_heads = meta["n_kv_heads"]
    head_dim   = meta["head_dim"]
    res_dim    = meta["residual_dim"]
    device     = meta["device"]

    out_dir = OUTPUTS_DIR / shortname
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info("TRIBE Attention Extraction — Local (HuggingFace native)")
    log.info(f"Model:        {hf_model_id}")
    log.info(f"Shortname:    {shortname}")
    log.info(f"Layers:       {n_layers}")
    log.info(f"Heads:        {n_heads} query / {n_kv_heads} kv (MHA — equal)")
    log.info(f"Head dim:     {head_dim}")
    log.info(f"Residual dim: {res_dim}")
    log.info(f"Device:       {device}")
    log.info(f"Output dir:   {out_dir}")
    log.info(f"Dry run:      {args.dry_run}")
    log.info("=" * 60)

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i)
            mem  = torch.cuda.get_device_properties(i).total_memory / 1e9
            log.info(f"GPU {i}: {name} ({mem:.1f} GB)")

    conn    = get_conn()
    stimuli = load_selected_stimuli(conn, shortname)
    conn.close()

    if args.test_stimulus:
        stimuli = [s for s in stimuli
                   if s["stimulus_code"] == args.test_stimulus]
        if not stimuli:
            log.error(f"Stimulus '{args.test_stimulus}' not in selected set.")
            sys.exit(1)
        log.info(f"Test mode: single stimulus {args.test_stimulus}")

    if args.dry_run:
        log.info("\nDRY RUN — model not loaded")
        log.info(f"Would extract {len(stimuli)} stimuli × {n_layers} layers")
        n_tok_est = 35
        attn_w    = n_heads        * n_tok_est**2          * 2
        vals      = 2 * n_kv_heads * n_tok_est * head_dim  * 2
        outputs   = 3 * n_tok_est  * res_dim               * 2
        per_layer = (attn_w + vals + outputs) / 1e6
        total_est = per_layer * n_layers * len(stimuli) / 1e3
        log.info(f"  ~{per_layer:.1f} MB/layer × {n_layers} layers × "
                 f"{len(stimuli)} stimuli ≈ {total_est:.1f} GB total")
        log.info("DRY RUN complete")
        return

    model, tokenizer = load_model_and_tokenizer(hf_model_id, meta)

    n_total   = len(stimuli)
    completed = 0
    skipped   = 0
    errors    = 0
    start     = time.time()

    log.info(f"\nExtracting: {n_total} stimuli × {n_layers} layers\n")

    for i, stimulus in enumerate(stimuli):
        code    = stimulus["stimulus_code"]
        h5_path = out_dir / f"{code}.h5"

        if args.resume and h5_path.exists() and h5_path.stat().st_size > 0:
            log.info(f"  [{i+1:02d}/{n_total}] {code} — SKIP (exists)")
            skipped += 1
            continue

        try:
            t0 = time.time()
            log.info(f"  [{i+1:02d}/{n_total}] {code} "
                     f"[{stimulus['condition']}/{stimulus['selection']}/"
                     f"{stimulus['valence']}]...")

            layer_data, token_texts = extract_one_stimulus(
                model, tokenizer, stimulus["stimulus_text"],
                n_layers, n_heads, n_kv_heads, head_dim, res_dim, device
            )

            anchor_flags = compute_anchor_flags(token_texts)

            save_attention_h5(
                h5_path, stimulus, layer_data,
                token_texts, anchor_flags,
                hf_model_id, meta
            )

            elapsed = time.time() - t0
            size_mb = h5_path.stat().st_size / 1e6
            n_fp    = anchor_flags[:, 0].sum()
            n_val   = anchor_flags[:, 3].sum()

            log.info(f"    ✓ {len(token_texts)} tokens | "
                     f"{n_fp} 1st-person | {n_val} valence | "
                     f"{size_mb:.0f} MB | {elapsed:.1f}s")
            completed += 1

        except Exception as e:
            log.error(f"    ✗ Failed {code}: {e}", exc_info=True)
            errors += 1
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    elapsed  = time.time() - start
    total_gb = sum(
        (out_dir / f"{s['stimulus_code']}.h5").stat().st_size
        for s in stimuli
        if (out_dir / f"{s['stimulus_code']}.h5").exists()
    ) / 1e9

    log.info("\n" + "=" * 60)
    log.info("Attention Extraction Complete — Local")
    log.info(f"  Model:      {shortname}")
    log.info(f"  Completed:  {completed}")
    log.info(f"  Skipped:    {skipped}")
    log.info(f"  Errors:     {errors}")
    log.info(f"  Time:       {elapsed/60:.1f} minutes")
    log.info(f"  Output:     {total_gb:.3f} GB in {out_dir}")
    log.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="TRIBE attention extraction — local 8B, HuggingFace native"
    )
    parser.add_argument(
        "--model", type=str,
        default="meta-llama/Meta-Llama-3-8B-Instruct",
        help="HuggingFace model ID"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Estimate storage and confirm setup without loading model"
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip stimuli with existing HDF5 output files"
    )
    parser.add_argument(
        "--test-stimulus", type=str, default=None,
        help="Run a single stimulus by code (e.g. A-N-15)"
    )
    args = parser.parse_args()
    run_extraction(args)


if __name__ == "__main__":
    main()