#!/bin/bash
# run_extraction.sh
# Runs 405B extraction inside tmux so it survives SSH disconnects.
# Usage: ./run_extraction.sh
# To monitor: tmux attach -t tribe

set -e

SESSION="tribe"
LOG=~/logs/run_$(date +%Y%m%d_%H%M%S).log

echo "============================================================"
echo "  TRIBE Study — 405B Extraction"
echo "  $(date)"
echo "  Log: $LOG"
echo "============================================================"

mkdir -p ~/logs

# Kill existing session if present
tmux kill-session -t $SESSION 2>/dev/null || true

# Launch inside tmux
tmux new-session -d -s $SESSION -x 220 -y 50

tmux send-keys -t $SESSION "
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_ENABLE_HF_TRANSFER=1

echo '---- DRY RUN ----' | tee -a $LOG
python3 ~/extract_cloud.py \
    --model meta-llama/Llama-3.1-405B-Instruct \
    --dry-run 2>&1 | tee -a $LOG

echo '' | tee -a $LOG
echo '---- EXTRACTION START: \$(date) ----' | tee -a $LOG

python3 ~/extract_cloud.py \
    --model meta-llama/Llama-3.1-405B-Instruct \
    --resume 2>&1 | tee -a $LOG

echo '' | tee -a $LOG
echo '---- DONE: \$(date) ----' | tee -a $LOG
du -sh ~/outputs/llama_raw/llama-3-405b/ 2>&1 | tee -a $LOG
" Enter

echo ""
echo "Extraction launched in tmux session '$SESSION'."
echo ""
echo "Commands:"
echo "  Monitor:    tmux attach -t $SESSION"
echo "  Detach:     Ctrl+B then D"
echo "  GPU watch:  watch -n5 nvidia-smi"
echo "  Log tail:   tail -f $LOG"
echo ""
echo "Transfer to Regulus when done:"
echo "  rsync -avz --partial --progress ~/outputs/ \\"
echo "    daedalus2025@<REGULUS_IP>:~/Regulus/research/tribe_topology_study/outputs/"