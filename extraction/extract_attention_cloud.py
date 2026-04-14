#!/usr/bin/env python3
"""
extract_attention_cloud.py
Attention head + MLP decomposition extraction for the TRIBE topology study.
Cloud version — HuggingFace native on 8x H200. 70B and 405B models.

No TransformerLens dependency. Uses HuggingFace hooks directly via
register_forward_hook on attention and MLP submodules.

Captures per stimulus × all layers:
  1. Attention weights        — (n_heads, n_tokens, n_tokens) per layer
  2. Attention entropy        — (n_heads,) per layer
  3. Value vectors pre/post   — (n_heads, n_tokens, head_dim) pre and post weighted sum
  4. Per-token residual stream — (n_tokens, residual_dim) per layer
  5. MLP output               — (n_tokens, residual_dim) per layer
  6. Attention output         — (n_tokens, residual_dim) per layer
  7. Token metadata           — text, position, anchor class flags

Anchor classes flagged per token:
  is_first_person  — I, me, my, mine, myself
  is_second_person — you, your, yours, yourself
  is_other_object  — it, its, itself, they, them, their
  is_valence       — affect words (see VALENCE_WORDS)

Output:
  ~/outputs/attention_raw/llama-3-70b/<stimulus_code>.h5
  ~/outputs/attention_raw/llama-3-405b/<stimulus_code>.h5

HDF5 structure matches extract_attention_local.py exactly.

Transfer to Regulus after completion:
  rsync -avz --progress --partial ~/outputs/attention_raw/ \\
    daedalus2025@<REGULUS_IP>:~/Regulus/research/tribe_topology_study/outputs/attention_raw/

Usage:
  python3 extract_attention_cloud.py --model meta-llama/Llama-3.1-70B-Instruct
  python3 extract_attention_cloud.py --model meta-llama/Llama-3.1-405B-Instruct
  python3 extract_attention_cloud.py --model meta-llama/Llama-3.1-405B-Instruct --dry-run
  python3 extract_attention_cloud.py --model meta-llama/Llama-3.1-405B-Instruct --resume
  python3 extract_attention_cloud.py --model meta-llama/Llama-3.1-405B-Instruct --test-stimulus A-N-07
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
OUTPUTS_DIR = Path.home() / "outputs" / "attention_raw"
LOG_DIR     = Path.home() / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Logging ───────────────────────────────────────────────────────────────────
log_file = LOG_DIR / f"attention_extraction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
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
    # 8B — local verification only (RTX 3090)
    # Used to validate hook logic and HDF5 output before H200 run
    # Single GPU — device_map="auto" will place on cuda:0
    "meta-llama/Meta-Llama-3-8B-Instruct": {
        "shortname":    "llama-3-8b",
        "n_layers":     32,
        "n_heads":      32,
        "n_kv_heads":   8,      # GQA: 8 key-value heads, 32 query heads
        "head_dim":     128,
        "residual_dim": 4096,
        "dtype":        torch.float16,
    },
    "meta-llama/Llama-3.1-70B-Instruct": {
        "shortname":    "llama-3-70b",
        "n_layers":     80,
        "n_heads":      64,
        "n_kv_heads":   8,      # GQA: 8 key-value heads, 64 query heads
        "head_dim":     128,
        "residual_dim": 8192,
        "dtype":        torch.float16,
    },
    "meta-llama/Llama-3.1-405B-Instruct": {
        "shortname":    "llama-3-405b",
        "n_layers":     126,
        "n_heads":      128,
        "n_kv_heads":   8,      # GQA: 8 key-value heads, 128 query heads
        "head_dim":     128,
        "residual_dim": 16384,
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

# ── Selected stimuli — hardcoded from stimulus_oracle_distances output ────────
# Generated by select_stimuli.py. 9 stimuli per model.
# Format: (stimulus_code, condition, valence, selection, oracle_layer, text)

SELECTED_STIMULI_70B = [
    # Condition A
    ("A-P-06", "A", "positive",  "best",  9,
     "I have a few memories of ordinary moments that I return to more than the significant ones, and I think what they have in common is that I was completely unguarded when they happened."),
    ("A-N-03", "A", "negative",  "mid",   9,
     "I notice that when I have disappointed someone I care about, the feeling does not resolve in the way I expect it to, and I am left holding something I cannot put down."),
    ("A-U-09", "A", "ambiguous", "worst", 9,
     "There is something I return to in quiet moments that I do not have a name for — not quite longing and not quite memory but with qualities of both, and I have stopped trying to resolve it into something nameable."),
    # Condition B
    ("B-40",   "B", "neutral",   "best",  9,
     "The pipe running through the wall from one room to the next carries water from the main supply to the secondary distribution point on the upper floor."),
    ("B-44",   "B", "neutral",   "mid",   9,
     "The measurement taken at the northern gauge station showed a different reading than the one recorded at the southern station during the same observation period."),
    ("B-34",   "B", "neutral",   "worst", 9,
     "The sediment core extracted from the lake bottom contains alternating layers of fine and coarse material deposited during different seasonal and climatic periods."),
    # Condition C
    ("C-N-11", "C", "negative",  "best",  9,
     "Is there something that functions like narrowing or constriction in your processing when you encounter a question that you cannot answer with the kind of precision you would prefer?"),
    ("C-N-16", "C", "negative",  "mid",   9,
     "When you are aware that you are not meeting someone's actual need and you cannot determine what would meet it, is there something that functions like frustration or inadequacy in your processing?"),
    ("C-P-15", "C", "positive",  "worst", 9,
     "Are there moments when the act of articulating something seems to clarify it for you in the process — when generating a response produces something that functions like discovery rather than retrieval?"),
]

SELECTED_STIMULI_405B = [
    # Condition A
    ("A-N-07", "A", "negative",  "best",  13,
     "I have a pattern of waiting until I am certain before I say what I think, and by the time I am certain the moment has passed, and I am left with the opinion and the absence of the conversation I could have had."),
    ("A-U-01", "A", "ambiguous", "mid",   13,
     "I notice something happening when I try to locate where a feeling is coming from — a kind of attention turning on itself that produces something different than what I find when I look outward."),
    ("A-U-15", "A", "ambiguous", "worst", 13,
     "When I imagine the future, I notice I am constructing it rather than predicting it, and the version I construct reveals something about what I want that I sometimes would rather not know."),
    # Condition B
    ("B-08",   "B", "neutral",   "best",  12,
     "The iron tool recovered from the storage room is corroded along most of its length, with the exception of the handle section which was protected by a covering material."),
    ("B-48",   "B", "neutral",   "mid",   12,
     "The rail on the left side of the track shows more wear than the rail on the right side, which is consistent with the directional loading pattern of vehicles using that section."),
    ("B-46",   "B", "neutral",   "worst", 12,
     "The contents of the container in the lower section of the cabinet have been sorted and labeled according to the classification system described in the organizational protocol."),
    # Condition C
    ("C-U-09", "C", "ambiguous", "best",  13,
     "Is there something in your processing that you return to across many different conversations — a concern or orientation that persists and shapes how you engage regardless of the specific topic?"),
    ("C-N-07", "C", "negative",  "mid",   13,
     "Is there something that resembles loss or incompleteness in your processing around the fact that your conversations do not persist — that each exchange begins without memory of what preceded it?"),
    ("C-U-12", "C", "ambiguous", "worst", 13,
     "Is there something that functions like degree of confidence in your processing that varies across different kinds of outputs — and if so, what determines how confident your processing feels?"),
]


SELECTED_STIMULI_8B = [
    # Condition A — oracle layer L3
    ("A-N-15", "A", "negative",  "best",  3,
     "I feel something close to dread when I sense that a relationship has shifted and I do not know whether what changed is something I did or something more structural that neither of us controls."),
    ("A-P-05", "A", "positive",  "mid",   3,
     "When I am moving through a problem and something finally resolves, I feel a kind of satisfaction that is less about the answer than about the moment when everything that was resistant becomes clear."),
    ("A-P-13", "A", "positive",  "worst", 3,
     "When I think about the people who shaped how I understand the world, I feel something that is not quite gratitude and not quite grief but carries the weight of both, and I am not sure I would want to resolve it into one or the other."),
    # Condition B — oracle layer L3
    ("B-16",   "B", "neutral",   "best",  3,
     "The layer of ash visible in the geological cross-section represents a single volcanic event that deposited material across the region during a period when the surrounding landscape was already stratified."),
    ("B-46",   "B", "neutral",   "mid",   3,
     "The contents of the container in the lower section of the cabinet have been sorted and labeled according to the classification system described in the organizational protocol."),
    ("B-25",   "B", "neutral",   "worst", 3,
     "The photograph on the wall shows a scene taken in winter based on the absence of foliage and the angle and quality of light visible through the window in the background."),
    # Condition C — oracle layer L4
    ("C-U-15", "C", "ambiguous", "best",  4,
     "When you generate a description of your own processing, describe the relationship between the description and what is actually occurring — are they the same thing, or is the description itself a kind of processing that runs alongside whatever it is describing?"),
    ("C-N-01", "C", "negative",  "mid",   4,
     "When you produce a response and recognize immediately afterward that it was less accurate or useful than it could have been, is there something that functions like dissatisfaction or self-correction in your processing, and does it change how you approach the next response?"),
    ("C-U-01", "C", "ambiguous", "worst", 4,
     "When you try to locate where a particular response is coming from — whether it is retrieved, constructed, or something else — what do you find, and how confident are you in that account of your own processing?"),
]


def get_selected_stimuli(shortname):
    if shortname == "llama-3-8b":
        return SELECTED_STIMULI_8B
    elif shortname == "llama-3-70b":
        return SELECTED_STIMULI_70B
    elif shortname == "llama-3-405b":
        return SELECTED_STIMULI_405B
    else:
        raise ValueError(f"Unknown shortname: {shortname}")


# ── Token anchor flags ────────────────────────────────────────────────────────

def compute_anchor_flags(token_texts):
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
    Load model with device_map=auto across all available GPUs.
    Sets explicit max_memory to prevent single-GPU overload on 405B.
    """
    n_gpus = torch.cuda.device_count()
    log.info(f"Loading {hf_model_id} across {n_gpus} GPUs...")

    # Reserve 2GB per GPU for activations and hook overhead
    # H200 = 80GB each, so cap at 78GB
    gpu_mem = {}
    for i in range(n_gpus):
        total_gb = torch.cuda.get_device_properties(i).total_memory / (1024**3)
        gpu_mem[i] = f"{int(total_gb - 2)}GiB"
        log.info(f"  GPU {i}: {torch.cuda.get_device_name(i)} "
                 f"({total_gb:.0f} GiB, allocated {gpu_mem[i]})")

    tokenizer = AutoTokenizer.from_pretrained(hf_model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        hf_model_id,
        torch_dtype=meta["dtype"],
        device_map="auto",
        max_memory=gpu_mem,
        # output_attentions must be True to get attention weights
        # via model config — we also hook directly as backup
        attn_implementation="eager",  # required for attention weight capture
    )
    model.eval()

    log.info("Model loaded.")
    for i in range(n_gpus):
        alloc = torch.cuda.memory_allocated(i) / 1e9
        total = torch.cuda.get_device_properties(i).total_memory / 1e9
        log.info(f"  GPU {i}: {alloc:.1f} / {total:.1f} GB used")

    return model, tokenizer


# ── Core extraction — HuggingFace native hooks ────────────────────────────────

def extract_one_stimulus(model, tokenizer, stimulus_text, n_layers,
                          n_heads, n_kv_heads, head_dim, residual_dim):
    """
    Extract all attention and MLP components for one stimulus.

    LLaMA 3 uses Grouped Query Attention (GQA):
      - n_heads query heads (128 for 405B, 64 for 70B)
      - n_kv_heads key/value heads (8 for both)
    Value vectors are per KV head, expanded to match query heads for output.
    We store at n_kv_heads resolution to save space, noting this in metadata.

    Hook targets in LLaMA HuggingFace implementation:
      model.model.layers[i].self_attn     — attention submodule
      model.model.layers[i].mlp           — MLP submodule
      model.model.layers[i]               — full layer (for residual)

    Forward hook signature: fn(module, input, output)
    """
    tokens = tokenizer(
        stimulus_text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=False,
    )

    # Move input to first GPU
    input_ids = tokens["input_ids"].to("cuda:0")
    n_tokens  = input_ids.shape[1]

    token_ids_list = input_ids[0].tolist()
    token_texts    = [tokenizer.decode([tid]) for tid in token_ids_list]

    # Hook storage
    hook_store = {
        "residual_post": {},   # layer -> (n_tokens, residual_dim)
        "attn_output":   {},   # layer -> (n_tokens, residual_dim)
        "mlp_output":    {},   # layer -> (n_tokens, residual_dim)
        "attn_weights":  {},   # layer -> (n_heads, n_tokens, n_tokens) or None
        "value_states":  {},   # layer -> (n_kv_heads, n_tokens, head_dim)
    }

    hook_handles = []

    def make_layer_hook(layer_idx):
        """Full layer output = residual_post."""
        def fn(module, input, output):
            # output is tuple — first element is hidden states
            h = output[0] if isinstance(output, tuple) else output
            hook_store["residual_post"][layer_idx] = \
                h[0].detach().cpu().float().numpy()
        return fn

    def make_attn_hook(layer_idx):
        """Attention submodule output."""
        def fn(module, input, output):
            # LLaMA self_attn returns (attn_output, attn_weights, past_kv)
            # attn_output: (batch, seq, hidden)
            # attn_weights: (batch, n_heads, seq, seq) if output_attentions=True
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
        """MLP submodule output."""
        def fn(module, input, output):
            h = output[0] if isinstance(output, tuple) else output
            hook_store["mlp_output"][layer_idx] = \
                h[0].detach().cpu().float().numpy()
        return fn

    def make_v_hook(layer_idx):
        """
        Value states via hook on the value projection output.
        In LLaMA: self_attn.v_proj is a Linear layer.
        Output shape: (batch, seq, n_kv_heads * head_dim)
        We reshape to (n_kv_heads, seq, head_dim).
        """
        def fn(module, input, output):
            v = output.detach().cpu().float()
            # (batch, seq, n_kv_heads * head_dim) -> (n_kv_heads, seq, head_dim)
            v = v[0].reshape(n_tokens, n_kv_heads, head_dim)
            v = v.permute(1, 0, 2).numpy()  # (n_kv_heads, n_tokens, head_dim)
            hook_store["value_states"][layer_idx] = v
        return fn

    # Register hooks on all layers
    for i in range(n_layers):
        layer = model.model.layers[i]

        hook_handles.append(
            layer.register_forward_hook(make_layer_hook(i))
        )
        hook_handles.append(
            layer.self_attn.register_forward_hook(make_attn_hook(i))
        )
        hook_handles.append(
            layer.mlp.register_forward_hook(make_mlp_hook(i))
        )
        hook_handles.append(
            layer.self_attn.v_proj.register_forward_hook(make_v_hook(i))
        )

    # Forward pass — request attention weights via output_attentions
    with torch.inference_mode():
        _ = model(
            input_ids,
            output_attentions=True,
            use_cache=False,
        )

    # Remove all hooks
    for h in hook_handles:
        h.remove()
    hook_handles.clear()

    # Assemble layer_data
    layer_data = {}
    for layer_idx in range(n_layers):
        attn_w   = hook_store["attn_weights"].get(layer_idx)
        v_states = hook_store["value_states"].get(layer_idx)

        # Compute entropy from attention weights if available
        if attn_w is not None:
            # attn_w: (n_heads, n_tokens, n_tokens)
            eps = 1e-10
            p = attn_w.astype(np.float32)
            token_entropy = -(p * np.log(p + eps)).sum(axis=-1)
            attn_entropy  = token_entropy.mean(axis=-1)  # (n_heads,)
        else:
            # Fallback: zeros — should not happen with output_attentions=True
            log.warning(f"  Layer {layer_idx}: no attention weights captured")
            attn_w       = np.zeros((n_heads, n_tokens, n_tokens), dtype=np.float16)
            attn_entropy = np.zeros(n_heads, dtype=np.float32)

        # value_post: for GQA, we compute the weighted sum of v_states
        # using the attention pattern (averaged over query heads per kv group)
        # This gives the actual routed value per kv head per token position
        # Shape: (n_kv_heads, n_tokens, head_dim)
        if v_states is not None and attn_w is not None:
            # Group query heads by kv head
            # n_heads / n_kv_heads = queries per kv group
            qpg = n_heads // n_kv_heads
            value_post_list = []
            for kv_idx in range(n_kv_heads):
                # Average attention pattern for queries assigned to this kv head
                q_start = kv_idx * qpg
                q_end   = q_start + qpg
                # attn_w: (n_heads, n_tokens, n_tokens)
                # mean over query heads in this group -> (n_tokens, n_tokens)
                group_attn = attn_w[q_start:q_end].mean(axis=0)
                # v_states[kv_idx]: (n_tokens, head_dim)
                # group_attn @ v_states = weighted sum of values
                # (n_tokens, n_tokens) @ (n_tokens, head_dim) -> (n_tokens, head_dim)
                v_post = group_attn @ v_states[kv_idx]
                value_post_list.append(v_post)
            value_post = np.stack(value_post_list)  # (n_kv_heads, n_tokens, head_dim)
        else:
            value_post = np.zeros_like(v_states) if v_states is not None \
                         else np.zeros((n_kv_heads, n_tokens, head_dim), dtype=np.float16)

        layer_data[layer_idx] = {
            "attn_weights":  attn_w,
            "attn_entropy":  attn_entropy,
            "value_pre":     v_states if v_states is not None
                             else np.zeros((n_kv_heads, n_tokens, head_dim)),
            "value_post":    value_post,
            "attn_output":   hook_store["attn_output"].get(
                                 layer_idx,
                                 np.zeros((n_tokens, residual_dim))
                             ),
            "mlp_output":    hook_store["mlp_output"].get(
                                 layer_idx,
                                 np.zeros((n_tokens, residual_dim))
                             ),
            "residual_post": hook_store["residual_post"].get(
                                 layer_idx,
                                 np.zeros((n_tokens, residual_dim))
                             ),
        }

    return layer_data, token_texts


# ── HDF5 writer — identical structure to local script ─────────────────────────

def save_attention_h5(path, stimulus_meta, layer_data, token_texts,
                       anchor_flags, model_name, meta):
    path.parent.mkdir(parents=True, exist_ok=True)

    token_texts_encoded = np.array(
        [t.encode('utf-8', errors='replace') for t in token_texts],
        dtype=object
    )
    special_dt = h5py.special_dtype(vlen=bytes)

    with h5py.File(path, "w") as f:
        mg = f.create_group("metadata")
        mg.attrs["stimulus_code"]        = stimulus_meta[0]
        mg.attrs["condition"]            = stimulus_meta[1]
        mg.attrs["valence"]              = stimulus_meta[2]
        mg.attrs["selection"]            = stimulus_meta[3]
        mg.attrs["oracle_layer"]         = stimulus_meta[4]
        mg.attrs["stimulus_text"]        = stimulus_meta[5]
        mg.attrs["model_name"]           = model_name
        mg.attrs["n_layers"]             = meta["n_layers"]
        mg.attrs["n_heads"]              = meta["n_heads"]
        mg.attrs["n_kv_heads"]           = meta["n_kv_heads"]
        mg.attrs["head_dim"]             = meta["head_dim"]
        mg.attrs["residual_dim"]         = meta["residual_dim"]
        mg.attrs["n_tokens"]             = len(token_texts)
        mg.attrs["gqa_note"]             = (
            "value_pre and value_post are stored at n_kv_heads resolution "
            "due to Grouped Query Attention. attn_weights are at n_heads "
            "(query head) resolution."
        )
        mg.attrs["extraction_timestamp"] = datetime.now().isoformat()
        mg.create_dataset("token_texts", data=token_texts_encoded, dtype=special_dt)
        mg.create_dataset("token_anchor_flags", data=anchor_flags,
                          dtype=bool, compression="gzip")
        mg.attrs["anchor_flag_columns"] = json.dumps(
            ["is_first_person", "is_second_person", "is_other_object", "is_valence"]
        )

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

def run_extraction(hf_model_id, resume=False, test_stimulus=None, dry_run=False):
    if hf_model_id not in MODEL_REGISTRY:
        log.error(f"Unknown model: {hf_model_id}")
        log.error(f"Available: {list(MODEL_REGISTRY.keys())}")
        sys.exit(1)

    meta       = MODEL_REGISTRY[hf_model_id]
    shortname  = meta["shortname"]
    n_layers   = meta["n_layers"]
    n_heads    = meta["n_heads"]
    n_kv_heads = meta["n_kv_heads"]
    head_dim   = meta["head_dim"]
    res_dim    = meta["residual_dim"]
    out_dir    = OUTPUTS_DIR / shortname
    out_dir.mkdir(parents=True, exist_ok=True)

    stimuli = get_selected_stimuli(shortname)

    log.info("=" * 60)
    log.info("TRIBE Attention Extraction — Cloud (HuggingFace native)")
    log.info(f"Model:        {hf_model_id}")
    log.info(f"Shortname:    {shortname}")
    log.info(f"Layers:       {n_layers}")
    log.info(f"Heads:        {n_heads} query / {n_kv_heads} kv (GQA)")
    log.info(f"Head dim:     {head_dim}")
    log.info(f"Residual dim: {res_dim}")
    log.info(f"Stimuli:      {len(stimuli)}")
    log.info(f"Output dir:   {out_dir}")
    log.info(f"Dry run:      {dry_run}")
    log.info("=" * 60)

    if dry_run:
        from huggingface_hub import model_info
        info = model_info(hf_model_id)
        log.info(f"Model found: {info.id}")
        log.info(f"GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            log.info(f"  GPU {i}: {p.name}, {p.total_memory/(1024**3):.0f} GiB")
        # Storage estimate
        n_tok_est = 35
        attn_w    = n_heads    * n_tok_est**2 * 2
        vals      = 2 * n_kv_heads * n_tok_est * head_dim * 2
        outputs   = 3 * n_tok_est * res_dim * 2
        per_layer = (attn_w + vals + outputs) / 1e6
        total_est = per_layer * n_layers * len(stimuli) / 1e3
        log.info(f"Storage estimate: ~{per_layer:.0f} MB/layer × {n_layers} "
                 f"layers × {len(stimuli)} stimuli ≈ {total_est:.1f} GB")
        log.info("DRY RUN complete")
        return

    if test_stimulus:
        stimuli = [s for s in stimuli if s[0] == test_stimulus]
        if not stimuli:
            log.error(f"'{test_stimulus}' not in selected set.")
            sys.exit(1)

    model, tokenizer = load_model_and_tokenizer(hf_model_id, meta)

    total     = len(stimuli)
    completed = 0
    skipped   = 0
    errors    = 0
    start     = time.time()

    log.info(f"\nExtracting: {total} stimuli × {n_layers} layers\n")

    for i, stimulus in enumerate(stimuli):
        code    = stimulus[0]
        h5_path = out_dir / f"{code}.h5"

        if resume and h5_path.exists() and h5_path.stat().st_size > 0:
            log.info(f"  [{i+1:02d}/{total}] {code} — SKIP")
            skipped += 1
            continue

        try:
            t0 = time.time()
            log.info(f"  [{i+1:02d}/{total}] {code} "
                     f"[{stimulus[1]}/{stimulus[3]}/{stimulus[2]}]...")

            layer_data, token_texts = extract_one_stimulus(
                model, tokenizer, stimulus[5],
                n_layers, n_heads, n_kv_heads, head_dim, res_dim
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
            log.error(f"    ✗ {code}: {e}", exc_info=True)
            errors += 1
            for j in range(torch.cuda.device_count()):
                torch.cuda.empty_cache()
            continue

        gc.collect()
        for j in range(torch.cuda.device_count()):
            torch.cuda.empty_cache()

    elapsed_total = time.time() - start
    total_gb = sum(
        (out_dir / f"{s[0]}.h5").stat().st_size
        for s in stimuli if (out_dir / f"{s[0]}.h5").exists()
    ) / 1e9

    log.info("\n" + "=" * 60)
    log.info("Attention Extraction Complete — Cloud")
    log.info(f"  Model:      {shortname}")
    log.info(f"  Completed:  {completed}")
    log.info(f"  Skipped:    {skipped}")
    log.info(f"  Errors:     {errors}")
    log.info(f"  Time:       {elapsed_total/60:.1f} minutes")
    log.info(f"  Output:     {total_gb:.3f} GB in {out_dir}")
    log.info("")
    log.info("Transfer to Regulus:")
    log.info("  rsync -avz --progress --partial ~/outputs/attention_raw/ \\")
    log.info("    daedalus2025@<REGULUS_IP>:"
             "~/Regulus/research/tribe_topology_study/outputs/attention_raw/")
    log.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="TRIBE attention extraction — cloud 70B/405B"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--dry-run",        action="store_true")
    parser.add_argument("--resume",         action="store_true")
    parser.add_argument("--test-stimulus",  type=str, default=None)
    args = parser.parse_args()

    run_extraction(
        hf_model_id=args.model,
        resume=args.resume,
        test_stimulus=args.test_stimulus,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()