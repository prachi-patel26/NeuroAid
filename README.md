# NeuroAid

NeuroAid is a research-stage multimodal clinical AI project for screening:
- Parkinson's disease
- Depression

Mild cognitive impairment remains in the broader architecture vision, but the current v1 repository and paper storyline are focused on Parkinson's + Depression.

The system combines facial video, voice audio, and behavioral digital biomarkers into a shared risk model.

## Current Repository Scope

This repository currently contains:
- PyTorch model implementations for vision, audio, behavioral, and fusion branches
- Dataset loaders, download utilities, and participant-level split tooling
- Training scripts for modality-specific and fusion stages
- Inference pipelines for local experimentation
- A Streamlit demo app in `app.py`
- Architecture, research, and implementation-planning documents

Current default foundation backbones in `params.yaml`:
- Audio: `microsoft/wavlm-large`
- Frame-level vision: `facebook/dinov2-large`
- Video-level vision: `MCG-NJU/videomae-base-short`

This repository does **not** currently contain a production FastAPI backend or a separate frontend application, even though those are discussed in the architecture documents as planned deployment targets.

## Repository Structure

```text
NeuroAid/
├── app.py                     # Streamlit demo UI
├── src/
│   ├── data/                  # Datasets, downloads, splits, leakage checks
│   ├── inference/             # Modality pipelines + inference coordinator
│   ├── models/                # Vision, audio, behavioral, fusion models
│   ├── preprocessing/         # Audio/video/AU preprocessing
│   ├── training/              # Branch training + orchestration
│   └── utils/                 # Metrics, calibration, OOD, explanations
├── data/                      # Local raw / processed dataset storage
├── models/                    # Saved checkpoints
├── research/                  # Research synthesis documents
├── progress/                  # Architecture reviews and plans
├── params.yaml                # Central hyperparameters
└── requirements.txt           # Python dependencies
```

## Tech Stack

- Python
- PyTorch, torchvision, torchaudio
- Hugging Face Transformers
- OpenCV, MediaPipe, py-feat
- pandas, NumPy, scikit-learn
- Streamlit
- Weights & Biases, MLflow

## Getting Started

### Prerequisites

- Python 3.10+
- Git

### Install

```bash
pip install -r requirements.txt
```

For the training server, a lighter install is available:

```bash
pip install -r requirements-server.txt
```

### Run the Demo

```bash
streamlit run app.py
```

For a quick review/demo workflow, see:

- `DEPLOY_REVIEW_DEMO.md`

### Run With Docker

```bash
docker build -t neuroaid-demo .
docker run --rm -p 8501:8501 neuroaid-demo
```

### Run Training

```bash
python -m src.training.train_all --dry-run
python -m src.training.train_all --branch audio
python -m src.training.train_all --branch fusion
```

### Dataset Utilities

```bash
python -m src.data.download --list
python -m src.data.download --open-only
python -m src.data.download --list --condition parkinsons --recommended
python -m src.data.download --open-only --modality behavioral --recommended
```

## Project Status

NeuroAid is still under active development. The architecture and research direction are ahead of the current production readiness of the codebase.

Current strongest branch:
- Parkinson's audio on Figshare PD Voice using frozen WavLM embeddings plus grouped classifier selection

Current honest hard-case branch:
- Depression vision on DepVidMood, now evaluated with threshold-aware balanced accuracy rather than raw accuracy alone

For the full architecture, Hugging Face setup, and startup flow, see:
- `SYSTEM_SETUP_AND_STARTUP_GUIDE.md`

## CI/CD

The repository now includes GitHub Actions workflows for:

- **CI**: dependency install, Python compile checks, lightweight smoke imports, and demo container build validation
- **CD**: demo container publishing to GitHub Container Registry and upload of a review-demo bundle artifact

Workflow files:

- `.github/workflows/ci.yml`
- `.github/workflows/cd.yml`

## Paper Asset Workflow

The repository now includes an automated paper-pack generator that turns the current artifacts into:

- benchmark tables
- SVG figures
- a manuscript starter
- a figure manifest

Run:

```bash
python generate_paper_assets.py
```

Outputs appear in:

```text
reports/paper/
```

For the full workflow, see:

- `PAPER_ASSET_WORKFLOW.md`

## Maintainer

Project Maintainer: Jayesh (Aspect022)

*NeuroAid - Advancing neurological care through AI innovation*
