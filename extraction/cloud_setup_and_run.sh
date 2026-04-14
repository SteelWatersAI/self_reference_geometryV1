#!/bin/bash
# cloud_setup_and_run.sh
# Complete setup and sequential extraction for 70B then 405B
# Run on fresh Vast.ai / RunPod 8x H200 instance
#
# Usage:
#   chmod +x cloud_setup_and_run.sh
#   HF_TOKEN=hf_xxx ./cloud_setup_and_run.sh
#
# Or set token inline:
#   export HF_TOKEN=hf_xxx
#   ./cloud_setup_and_run.sh
#
# To run only specific conditions (e.g. new D-H only):
#   CONDITIONS="D E F G H" HF_TOKEN=hf_xxx ./cloud_setup_and_run.sh

set -e  # exit on error

# ── Config ────────────────────────────────────────────────────────────────────
REGULUS_USER="daedalus2025"
REGULUS_IP="${REGULUS_IP:-}"  # set via env or edit here
WORK_DIR="/workspace"
CONDITIONS="${CONDITIONS:-}"  # empty = all conditions

MODEL_70B="meta-llama/Llama-3.1-70B-Instruct"
MODEL_405B="meta-llama/Llama-3.1-405B-Instruct"

echo "============================================================"
echo "  TRIBE Topology Study — Cloud Setup & Extraction"
echo "  $(date)"
echo "============================================================"
echo ""

# ── HF Token check ────────────────────────────────────────────────────────────
if [ -z "$HF_TOKEN" ]; then
    echo "ERROR: HF_TOKEN not set."
    echo "Usage: HF_TOKEN=hf_xxx ./cloud_setup_and_run.sh"
    exit 1
fi
echo "✓ HF_TOKEN set"

# ── System packages ───────────────────────────────────────────────────────────
echo ""
echo "── Installing system packages ──"
apt-get update -qq
apt-get install -y -qq rsync openssh-client python3-pip python3-venv
echo "✓ System packages"

# ── Python packages ───────────────────────────────────────────────────────────
echo ""
echo "── Installing Python packages ──"
pip install --upgrade pip --quiet

pip install \
    huggingface_hub \
    transformers \
    accelerate \
    torch \
    h5py \
    numpy \
    tqdm \
    --quiet

echo "✓ Python packages installed"

# ── HuggingFace login ─────────────────────────────────────────────────────────
echo ""
echo "── HuggingFace login ──"
python3 - << PYEOF
import subprocess
import sys
result = subprocess.run(
    ["huggingface-cli", "login", "--token", "$HF_TOKEN", "--add-to-git-credential"],
    capture_output=True, text=True
)
if result.returncode != 0:
    # Try alternate method
    from huggingface_hub import login
    login(token="$HF_TOKEN")
print("✓ HuggingFace login successful")
PYEOF

# Also write token to cache directly (belt and suspenders)
python3 -c "
from huggingface_hub import HfFolder
HfFolder.save_token('$HF_TOKEN')
print('✓ Token cached')
"

# ── Check files ───────────────────────────────────────────────────────────────
echo ""
echo "── Checking required files ──"

if [ ! -f "$WORK_DIR/extract_cloud.py" ]; then
    echo "ERROR: extract_cloud.py not found in $WORK_DIR"
    echo "Upload it with: scp extract_cloud.py root@<instance_ip>:$WORK_DIR/"
    exit 1
fi

if [ ! -f "$WORK_DIR/stimuli_all.json" ]; then
    echo "ERROR: stimuli_all.json not found in $WORK_DIR"
    echo "Upload it with: scp stimuli_all.json root@<instance_ip>:$WORK_DIR/"
    exit 1
fi

echo "✓ extract_cloud.py found"
echo "✓ stimuli_all.json found"

# Count stimuli
python3 -c "
import json
with open('$WORK_DIR/stimuli_all.json') as f:
    s = json.load(f)
from collections import Counter
c = Counter(x[1] for x in s)
print(f'✓ {len(s)} stimuli: {dict(sorted(c.items()))}')
"

# ── Create output dirs ────────────────────────────────────────────────────────
mkdir -p ~/outputs/llama_raw/llama-3-70b
mkdir -p ~/outputs/llama_raw/llama-3-405b
mkdir -p ~/logs
echo "✓ Output directories created"

# ── GPU check ─────────────────────────────────────────────────────────────────
echo ""
echo "── GPU check ──"
python3 -c "
import torch
n = torch.cuda.device_count()
print(f'GPUs available: {n}')
for i in range(n):
    p = torch.cuda.get_device_properties(i)
    print(f'  GPU {i}: {p.name} {p.total_memory/(1024**3):.0f} GiB')
"

# ── Dry runs ──────────────────────────────────────────────────────────────────
echo ""
echo "── Dry run checks ──"
cd $WORK_DIR

python3 extract_cloud.py \
    --model $MODEL_70B \
    --dry-run

python3 extract_cloud.py \
    --model $MODEL_405B \
    --dry-run

echo ""
echo "============================================================"
echo "  Setup complete. Starting extraction."
echo "  70B first, then 405B automatically."
echo "  $(date)"
echo "============================================================"
echo ""

# ── Build condition args ──────────────────────────────────────────────────────
if [ -n "$CONDITIONS" ]; then
    COND_ARGS="--conditions $CONDITIONS"
    echo "Running conditions: $CONDITIONS"
else
    COND_ARGS=""
    echo "Running all conditions"
fi

# ── Extract 70B ───────────────────────────────────────────────────────────────
echo ""
echo "════════════════════════════════════════════════════════════"
echo "  EXTRACTING: LLaMA 3.1 70B"
echo "  $(date)"
echo "════════════════════════════════════════════════════════════"

python3 $WORK_DIR/extract_cloud.py \
    --model $MODEL_70B \
    --resume \
    $COND_ARGS

echo ""
echo "✓ 70B extraction complete: $(date)"
echo ""

# ── Verify 70B ────────────────────────────────────────────────────────────────
echo "── 70B file count ──"
ls ~/outputs/llama_raw/llama-3-70b/*.h5 2>/dev/null | wc -l
echo "files in ~/outputs/llama_raw/llama-3-70b/"

# Free GPU memory before loading 405B
python3 -c "
import torch, gc
gc.collect()
for i in range(torch.cuda.device_count()):
    torch.cuda.empty_cache()
    torch.cuda.synchronize(i)
print('GPU memory cleared')
"

# ── Extract 405B ──────────────────────────────────────────────────────────────
echo ""
echo "════════════════════════════════════════════════════════════"
echo "  EXTRACTING: LLaMA 3.1 405B"
echo "  $(date)"
echo "════════════════════════════════════════════════════════════"

python3 $WORK_DIR/extract_cloud.py \
    --model $MODEL_405B \
    --resume \
    $COND_ARGS

echo ""
echo "✓ 405B extraction complete: $(date)"
echo ""

# ── Verify 405B ───────────────────────────────────────────────────────────────
echo "── 405B file count ──"
ls ~/outputs/llama_raw/llama-3-405b/*.h5 2>/dev/null | wc -l
echo "files in ~/outputs/llama_raw/llama-3-405b/"

# ── Final summary ─────────────────────────────────────────────────────────────
echo ""
echo "============================================================"
echo "  ALL EXTRACTION COMPLETE"
echo "  $(date)"
echo "============================================================"
echo ""
echo "Total output sizes:"
du -sh ~/outputs/llama_raw/llama-3-70b/
du -sh ~/outputs/llama_raw/llama-3-405b/
echo ""

# ── rsync to Regulus ──────────────────────────────────────────────────────────
if [ -n "$REGULUS_IP" ]; then
    echo "── Syncing to Regulus ($REGULUS_IP) ──"
    rsync -avz --progress --partial \
        -e "ssh -o StrictHostKeyChecking=no" \
        ~/outputs/llama_raw/ \
        $REGULUS_USER@$REGULUS_IP:~/Regulus/research/tribe_topology_study/outputs/llama_raw/
    echo "✓ Sync complete"
else
    echo "REGULUS_IP not set — manual rsync required:"
    echo ""
    echo "  rsync -avz --progress --partial \\"
    echo "    ~/outputs/llama_raw/ \\"
    echo "    $REGULUS_USER@<REGULUS_IP>:~/Regulus/research/tribe_topology_study/outputs/llama_raw/"
fi

echo ""
echo "Done. You can now shut down the instance."
