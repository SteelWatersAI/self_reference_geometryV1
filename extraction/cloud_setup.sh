#!/bin/bash
# cloud_setup.sh
# Run once on a fresh Vast.ai / RunPod instance before extraction.
# Sets up dependencies, logs into HuggingFace.

set -e

echo "============================================================"
echo "  TRIBE Study — Cloud Instance Setup"
echo "  $(date)"
echo "============================================================"

# Directories
mkdir -p ~/outputs/llama_raw/llama-3-405b
mkdir -p ~/logs

# Python deps
echo ""
echo "[1/3] Installing Python dependencies ..."
pip install -q --upgrade pip
pip install -q transformers accelerate h5py huggingface_hub sentencepiece protobuf

# Verify torch + CUDA
echo ""
echo "[2/3] Verifying PyTorch + CUDA ..."
python3 -c "
import torch
print(f'  PyTorch: {torch.__version__}')
print(f'  CUDA available: {torch.cuda.is_available()}')
n = torch.cuda.device_count()
print(f'  GPUs: {n}')
for i in range(n):
    p = torch.cuda.get_device_properties(i)
    print(f'    GPU {i}: {p.name}  {p.total_memory/(1024**3):.0f} GiB')
"

# HuggingFace login
echo ""
echo "[3/3] HuggingFace login ..."
echo "  Enter your HF token when prompted (needs read access to meta-llama)."
huggingface-cli login

echo ""
echo "============================================================"
echo "  Setup complete."
echo "  Dry run:   python3 extract_cloud.py --model meta-llama/Llama-3.1-405B-Instruct --dry-run"
echo "  Full run:  ./run_extraction.sh"
echo "============================================================"