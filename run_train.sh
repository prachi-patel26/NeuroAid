#!/bin/bash
# NeuroAid Training Runner
# Auto-discovers data paths and runs the full training pipeline
# Usage: bash run_train.sh [options]

set -e

echo "============================================================"
echo "NeuroAid Training Pipeline"
echo "============================================================"
echo ""

# Auto-discover data root
echo "[1/4] Auto-discovering data location..."

DATA_ROOT=""
CONFIG_FILE="data_paths.json"

# Check for existing config
if [ -f "$CONFIG_FILE" ]; then
    DATA_ROOT=$(python3 -c "import json; print(json.load(open('$CONFIG_FILE')).get('data_root', ''))" 2>/dev/null)
    if [ -n "$DATA_ROOT" ]; then
        echo "  Using cached data root: $DATA_ROOT"
    fi
fi

# If no config, auto-discover
if [ -z "$DATA_ROOT" ]; then
    echo "  Scanning server locations..."
    for loc in "/data" "/datasets" "/home/data" "/mnt/data" "/mnt/datasets" "/shared/data" "/scratch" "/workspace/data"; do
        if [ -d "$loc" ]; then
            # Check for dataset patterns
            if ls "$loc"/*italian* "$loc"/*figshare* "$loc"/*depvid* "$loc"/*ppmi* "$loc"/*behavioral* 2>/dev/null | head -1 > /dev/null; then
                DATA_ROOT="$loc"
                break
            fi
        fi
    done
fi

# If still not found, try current directory
if [ -z "$DATA_ROOT" ]; then
    if [ -d "./data" ]; then
        DATA_ROOT="./data"
    elif [ -d "./datasets" ]; then
        DATA_ROOT="./datasets"
    else
        echo "  ERROR: Could not find data location."
        echo "  Please run: python auto_discover_data.py"
        exit 1
    fi
fi

echo "  Data root: $DATA_ROOT"

# Save config for future runs
python3 -c "import json; json.dump({'data_root': '$DATA_ROOT', 'auto_discovered': True}, open('$CONFIG_FILE', 'w'), indent=2)"

# Verify datasets
echo ""
echo "[2/4] Checking available datasets..."
python3 -c "
import json
from pathlib import Path
cfg = json.load(open('$CONFIG_FILE'))
root = Path(cfg['data_root'])
patterns = {'italian_pd_voice': 'italian', 'figshare_pd_voice': 'figshare', 'depvidmood': 'depvid', 'ppmi': 'ppmi', 'behavioral': 'behavioral'}
found = []
for name, pat in patterns.items():
    for child in root.iterdir():
        if child.is_dir() and pat.lower() in child.name.lower():
            found.append(f'    ✓ {name}: {child}')
            break
if found:
    print('  Found:')
    for f in found: print(f)
else:
    print('  WARNING: No datasets found!')
"

# Environment check
echo ""
echo "[3/4] Environment check..."
python3 -c "import torch; print(f'  PyTorch: {torch.__version__}')"
python3 -c "import transformers; print(f'  Transformers: {transformers.__version__}')"
if command -v nvidia-smi &> /dev/null; then
    GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
    VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -1)
    echo "  GPU: $GPU ($VRAM MB)"
fi

# Run training
echo ""
echo "[4/4] Starting training pipeline..."
echo "  Command: python -m src.training.train_all $@"
echo ""
echo "============================================================"
echo "Starting training..."
echo "============================================================"

exec python -m src.training.train_all "$@"
