#!/bin/bash
# NeuroAid Server Setup Script
# Run this ONCE on your server to configure data paths and verify installation

set -e

echo "============================================================"
echo "NeuroAid Server Setup"
echo "============================================================"

# 1. Auto-detect data location
echo ""
echo "[1/5] Searching for datasets..."

DATA_ROOT=""

# Search common locations
for loc in "/data" "/datasets" "/home/data" "/mnt/data" "/mnt/datasets" "/shared/data" "/scratch" "/workspace/data" "./data" "./datasets"; do
    if [ -d "$loc" ]; then
        # Check if this location has any of our expected datasets
        if ls "$loc"/*italian* "$loc"/*figshare* "$loc"/*depvid* "$loc"/*behavioral* "$loc"/*ppmi* "$loc"/*daic* 2>/dev/null | head -1 > /dev/null; then
            DATA_ROOT="$loc"
            echo "  Found data at: $DATA_ROOT"
            break
        fi
    fi
done

# If auto-detect failed, prompt user
if [ -z "$DATA_ROOT" ]; then
    echo ""
    echo "  Could not auto-detect data location."
    echo "  Please enter the path to your datasets directory:"
    read -p "  Data path: " DATA_ROOT
fi

# Verify data root exists
if [ ! -d "$DATA_ROOT" ]; then
    echo "  ERROR: $DATA_ROOT does not exist!"
    exit 1
fi

echo "  Using DATA_ROOT: $DATA_ROOT"

# 2. List available datasets
echo ""
echo "[2/5] Available datasets in $DATA_ROOT:"
ls -1 "$DATA_ROOT" 2>/dev/null | head -20 || echo "  (empty or inaccessible)"

# 3. Create config file
echo ""
echo "[3/5] Creating data_paths.json..."

cat > data_paths.json << EOF
{
    "data_root": "$DATA_ROOT",
    "configured_at": "$(date -Iseconds)",
    "datasets": {
        "italian_pd_voice": "$(ls -d "$DATA_ROOT"/*italian* "$DATA_ROOT"/*Italian* 2>/dev/null | head -1 || echo "")",
        "figshare_pd_voice": "$(ls -d "$DATA_ROOT"/*figshare* "$DATA_ROOT"/*Figshare* 2>/dev/null | head -1 || echo "")",
        "depvidmood": "$(ls -d "$DATA_ROOT"/*depvid* "$DATA_ROOT"/*DepVid*" 2>/dev/null | head -1 || echo "")",
        "behavioral_collected": "$(ls -d "$DATA_ROOT"/*behavioral* "$DATA_ROOT"/*Behavioral* 2>/dev/null | head -1 || echo "")",
        "ppmi": "$(ls -d "$DATA_ROOT"/*ppmi* "$DATA_ROOT"/*PPMI* 2>/dev/null | head -1 || echo "")",
        "daic_woz": "$(ls -d "$DATA_ROOT"/*daic* "$DATA_ROOT"/*DAIC* 2>/dev/null | head -1 || echo "")",
        "affectnet": "$(ls -d "$DATA_ROOT"/*affect* "$DATA_ROOT"/*Affect* 2>/dev/null | head -1 || echo "")",
        "raf_db": "$(ls -d "$DATA_ROOT"/*raf* "$DATA_ROOT"/*RAF* 2>/dev/null | head -1 || echo "")"
    }
}
EOF

echo "  Saved to: $(pwd)/data_paths.json"

# 4. Verify Python environment
echo ""
echo "[4/5] Verifying Python environment..."

python3 -c "import torch; print(f'  PyTorch: {torch.__version__}')" 2>/dev/null || echo "  WARNING: PyTorch not found"
python3 -c "import pandas; print(f'  Pandas: {pandas.__version__}')" 2>/dev/null || echo "  WARNING: Pandas not found"
python3 -c "import transformers; print(f'  Transformers: {transformers.__version__}')" 2>/dev/null || echo "  WARNING: Transformers not found"

# Check GPU
if command -v nvidia-smi &> /dev/null; then
    echo "  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
    nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -1 | xargs -I {} echo "  VRAM: {} MB"
fi

# 5. Run quick validation
echo ""
echo "[5/5] Running dataset validation..."

python3 configure_data_paths.py "$DATA_ROOT" 2>&1 | tail -20

echo ""
echo "============================================================"
echo "Setup Complete!"
echo "============================================================"
echo ""
echo "To train, use:"
echo "  # Fusion training with real data"
echo "  python -m src.training.train_fusion --phase frozen --data-root $DATA_ROOT"
echo ""
echo "  # Audio training (Italian PD)"
echo "  python -m src.training.train_audio --stage italian_pd --data-root $DATA_ROOT"
echo ""
echo "  # Vision training (DepVidMood)"
echo "  python -m src.training.train_vision --stage depvidmood --data-root $DATA_ROOT"
echo ""
echo "Or set environment variable for all scripts:"
echo "  export NEUROAID_DATA_ROOT=$DATA_ROOT"
echo ""
echo "Config file: $(pwd)/data_paths.json"
echo "============================================================"
