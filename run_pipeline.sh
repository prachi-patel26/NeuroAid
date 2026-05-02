#!/bin/bash
# ==============================================================
# NeuroAid — Full Training Pipeline Runner
# ==============================================================
# Downloads/verifies datasets, then trains all stages sequentially.
#
# Usage:
#   chmod +x run_pipeline.sh
#   ./run_pipeline.sh                          # Run everything
#   ./run_pipeline.sh --branch audio           # Only audio stages
#   ./run_pipeline.sh --skip-download          # Skip download step
#   ./run_pipeline.sh --wandb-key YOUR_KEY     # Pass W&B API key
#   ./run_pipeline.sh --dry-run                # Show stages, don't run
# ==============================================================

set -e  # Exit on error

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}"
echo "╔══════════════════════════════════════════════════════════╗"
echo "║           NeuroAid Training Pipeline v2.0               ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo -e "${NC}"

# --- Parse arguments ---
BRANCH="all"
SKIP_DOWNLOAD=false
DRY_RUN=false
WANDB_KEY=""
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --branch)
            BRANCH="$2"
            shift 2
            ;;
        --skip-download)
            SKIP_DOWNLOAD=true
            shift
            ;;
        --dry-run)
            DRY_RUN=true
            EXTRA_ARGS="$EXTRA_ARGS --dry-run"
            shift
            ;;
        --wandb-key)
            WANDB_KEY="$2"
            shift 2
            ;;
        *)
            echo -e "${RED}Unknown argument: $1${NC}"
            exit 1
            ;;
    esac
done

# --- Find project root (where this script lives) ---
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo -e "${BLUE}📁 Project root: $SCRIPT_DIR${NC}"

# --- Check Python ---
if command -v python3 &> /dev/null; then
    PYTHON=python3
elif command -v python &> /dev/null; then
    PYTHON=python
else
    echo -e "${RED}❌ Python not found. Please install Python 3.8+.${NC}"
    exit 1
fi

echo -e "${GREEN}🐍 Python: $($PYTHON --version)${NC}"

# --- Activate venv if exists ---
if [ -d "venv" ]; then
    echo -e "${BLUE}🔧 Activating venv...${NC}"
    source venv/bin/activate
elif [ -d ".venv" ]; then
    echo -e "${BLUE}🔧 Activating .venv...${NC}"
    source .venv/bin/activate
fi

# --- Check CUDA ---
$PYTHON -c "import torch; print(f'🔥 CUDA: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU\"}')" 2>/dev/null || true

# --- Set W&B key ---
if [ -n "$WANDB_KEY" ]; then
    export WANDB_API_KEY="$WANDB_KEY"
    echo -e "${GREEN}🔑 W&B API key set${NC}"
fi

# ==============================================================
# STEP 1: Download & Verify Datasets
# ==============================================================
if [ "$SKIP_DOWNLOAD" = false ]; then
    echo ""
    echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${YELLOW}  STEP 1: Dataset Download & Verification${NC}"
    echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"

    echo -e "${BLUE}📋 Current dataset status:${NC}"
    $PYTHON -m src.data.download --list

    echo ""
    echo -e "${BLUE}📥 Downloading open-access datasets...${NC}"
    $PYTHON -m src.data.download --open-only

    echo ""
    echo -e "${GREEN}✅ Dataset verification complete.${NC}"
else
    echo -e "${YELLOW}⏭️  Skipping download (--skip-download)${NC}"
fi

# ==============================================================
# STEP 1.5: Extract PPMI Dataset
# ==============================================================
echo ""
echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${YELLOW}  STEP 1.5: PPMI Dataset Extraction${NC}"
echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"

PPMI_RAW_DIR="$SCRIPT_DIR/data/raw/ppmi"
if [ ! -d "$PPMI_RAW_DIR" ] || [ -z "$(ls -A "$PPMI_RAW_DIR" 2>/dev/null)" ]; then
    echo -e "${BLUE}📦 PPMI data not found in data/raw/ppmi. Checking PPMI_ZIP/...${NC}"
    if ls "$SCRIPT_DIR/PPMI_ZIP/"*.zip 1> /dev/null 2>&1; then
        echo -e "${BLUE}🔧 Unzipping PPMI files from PPMI_ZIP/ to data/raw/ppmi/...${NC}"
        mkdir -p "$PPMI_RAW_DIR"
        unzip -q -o "$SCRIPT_DIR/PPMI_ZIP/*.zip" -d "$PPMI_RAW_DIR"
        echo -e "${GREEN}✅ PPMI data extracted successfully.${NC}"
    else
        echo -e "${YELLOW}⚠️  No zip files found in PPMI_ZIP/. Fusion training may fail if PPMI data is missing.${NC}"
    fi
else
    echo -e "${GREEN}✅ PPMI data already extracted in data/raw/ppmi.${NC}"
fi

# ==============================================================
# STEP 2: Verify Required Datasets
# ==============================================================
echo ""
echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${YELLOW}  STEP 2: Checking Required Datasets${NC}"
echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"

DATA_DIR="$SCRIPT_DIR/data/raw"
MISSING=0

check_dataset() {
    local name=$1
    local path="$DATA_DIR/$name/.download_complete"
    if [ -f "$path" ]; then
        echo -e "  ${GREEN}✅ $name${NC}"
    else
        echo -e "  ${RED}❌ $name — not downloaded${NC}"
        MISSING=$((MISSING + 1))
    fi
}

# Check datasets used in training stages
if [ "$BRANCH" = "all" ] || [ "$BRANCH" = "audio" ]; then
    check_dataset "uci_parkinsons"
    check_dataset "italian_pd_voice"
    check_dataset "figshare_pd_voice"
fi
if [ "$BRANCH" = "all" ] || [ "$BRANCH" = "vision" ]; then
    check_dataset "depvidmood"
fi

# Behavioral uses synthetic data, no download needed
if [ "$BRANCH" = "all" ] || [ "$BRANCH" = "behavioral" ]; then
    echo -e "  ${GREEN}✅ behavioral_collected (synthetic — no download needed)${NC}"
fi

if [ $MISSING -gt 0 ]; then
    echo ""
    echo -e "${RED}⚠️  $MISSING dataset(s) missing. Training may skip those stages.${NC}"
    echo -e "${YELLOW}   Run: $PYTHON -m src.data.download --all${NC}"
fi

# ==============================================================
# STEP 3: Run Training
# ==============================================================
echo ""
echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${YELLOW}  STEP 3: Training Pipeline (branch: $BRANCH)${NC}"
echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"

TRAIN_CMD="$PYTHON -m src.training.train_all --branch $BRANCH"

if [ -n "$WANDB_KEY" ]; then
    TRAIN_CMD="$TRAIN_CMD --wandb-key $WANDB_KEY"
fi

if [ "$DRY_RUN" = true ]; then
    TRAIN_CMD="$TRAIN_CMD --dry-run"
fi

echo -e "${BLUE}🚀 Running: $TRAIN_CMD${NC}"
echo ""

$TRAIN_CMD

# ==============================================================
# DONE
# ==============================================================
echo ""
echo -e "${GREEN}╔══════════════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║           ✅ Pipeline Complete                          ║${NC}"
echo -e "${GREEN}╚══════════════════════════════════════════════════════════╝${NC}"
echo ""
echo -e "${BLUE}📊 Check results: https://wandb.ai${NC}"
echo -e "${BLUE}📁 Model checkpoints: $SCRIPT_DIR/models/${NC}"
