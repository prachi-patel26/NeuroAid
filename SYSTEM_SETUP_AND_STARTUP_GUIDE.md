# NeuroAid System, Setup, and Startup Guide

This is the main onboarding document for how NeuroAid works today, how the Hugging Face models fit into it, what you need to set up on the training server, and which scripts are responsible for startup.

## 1. System Overview

NeuroAid is a research-stage multimodal screening system with three main branches:

- Audio branch
- Vision branch
- Behavioral branch

Those branches feed a fusion model that predicts:

- Parkinson's risk
- Depression risk
- Cognitive impairment risk

The repo is not a single production service yet. It is a research/training codebase with:

- dataset download and discovery tools
- modality-specific training scripts
- a fusion training script
- inference pipelines
- a local Streamlit demo

## 2. Model Stack

### Audio

Current default audio stack:

- Foundation speech encoder: `microsoft/wavlm-large`
- Spectral branch: CNN over mel spectrograms
- Fusion inside audio encoder: gated fusion of speech + spectral features

File: [audio_encoder.py](D:/Projects/AI-Projects/NeuroAid/src/models/audio_encoder.py)

How it works:

1. Raw waveform goes into the Hugging Face speech backbone.
2. The same waveform is converted to a mel spectrogram.
3. The mel spectrogram goes through a CNN branch.
4. Both representations are fused with a learned gate.
5. The output becomes the audio embedding for standalone classifiers or multimodal fusion.

### Vision

Current default vision stack:

- Frame-level foundation encoder: `facebook/dinov2-large`
- Video-level encoder support: `MCG-NJU/videomae-base-short`
- Compatibility backbones still supported: `resnet50`, `r2plus1d_18`

File: [vision_encoder.py](D:/Projects/AI-Projects/NeuroAid/src/models/vision_encoder.py)

How it works:

1. Frame-level tasks can use DINOv2 embeddings from still images.
2. Video-level tasks can use VideoMAE clip features.
3. AU features can still be concatenated and modeled temporally through the BiLSTM path in the full `VisionEncoder`.

### Behavioral

Current behavioral stack:

- Main production-safe branch: MLP-based `BehavioralEncoder`
- Advanced optional branch: `EnrichedBehavioralEncoder`
- Research baseline candidate: TabPFN is recommended conceptually, but is not yet integrated as a production dependency

File: [behavioral_encoder.py](D:/Projects/AI-Projects/NeuroAid/src/models/behavioral_encoder.py)

How it works:

1. Handcrafted digital biomarker features are normalized outside or before training.
2. The MLP encoder maps them into a fixed-size embedding.
3. That embedding can be used alone or inside fusion.

## 3. Hugging Face Models vs Classical Models

### Hugging Face / foundation models

Used because they transfer better when clinical data is limited.

- `microsoft/wavlm-large`
  - used as the primary speech backbone
- `facebook/dinov2-large`
  - used as the primary frame-level image backbone
- `MCG-NJU/videomae-base-short`
  - supported as the video backbone

Why they help:

- better pretrained representations
- less dependence on large task-specific datasets
- better starting point for fine-tuning on small clinical datasets

### Classical / repo-native models

Still used because they are clinically useful and easier to interpret or control.

- CNN mel-spectrogram branch in audio
- AU + BiLSTM temporal modeling in vision
- MLP behavioral encoder
- Fusion transformer

Why they still matter:

- they preserve the original research design
- they are lighter and easier to debug
- they give structure around the foundation encoders rather than replacing the entire system with one giant black box

## 4. Where Everything Runs

This repo has multiple execution entry points.

### Dataset management

File: [download.py](D:/Projects/AI-Projects/NeuroAid/src/data/download.py)

Examples:

```bash
python -m src.data.download --list
python -m src.data.download --open-only --recommended
python -m src.data.download --list --condition parkinsons --recommended
```

### Data path discovery

File: [configure_data_paths.py](D:/Projects/AI-Projects/NeuroAid/configure_data_paths.py)

Example:

```bash
python configure_data_paths.py /path/to/datasets
```

### Modality training

Files:

- [train_audio.py](D:/Projects/AI-Projects/NeuroAid/src/training/train_audio.py)
- [train_vision.py](D:/Projects/AI-Projects/NeuroAid/src/training/train_vision.py)

### Orchestrated multi-stage training

File: [train_all.py](D:/Projects/AI-Projects/NeuroAid/src/training/train_all.py)

This is the closest thing to a training pipeline runner.

### Fusion training

File: [train_fusion.py](D:/Projects/AI-Projects/NeuroAid/src/training/train_fusion.py)

### Inference

Files:

- [audio_pipeline.py](D:/Projects/AI-Projects/NeuroAid/src/inference/audio_pipeline.py)
- [vision_pipeline.py](D:/Projects/AI-Projects/NeuroAid/src/inference/vision_pipeline.py)
- [behavioral_pipeline.py](D:/Projects/AI-Projects/NeuroAid/src/inference/behavioral_pipeline.py)
- [inference.py](D:/Projects/AI-Projects/NeuroAid/src/inference/inference.py)

### Local UI

File: [app.py](D:/Projects/AI-Projects/NeuroAid/app.py)

This is the local demo, not the full production deployment layer.

## 5. What You Need to Set Up for Hugging Face Models

For public Hugging Face models like WavLM, DINOv2, and VideoMAE, you usually do not need authentication.

You do need:

- internet access on the training server the first time models are downloaded
- enough disk space for the HF cache
- compatible CUDA/PyTorch versions

### Python dependencies

Install the repo requirements first:

```bash
pip install -r requirements.txt
```

For the training server, prefer the lighter install first:

```bash
pip install -r requirements-server.txt
```

Use the full dependency set only when you need all MLOps and test tooling:

```bash
pip install -r requirements-full.txt
```

Recommended extras for the training server:

```bash
pip install huggingface_hub sentencepiece
```

### Recommended environment variables

Set these on the training server:

```bash
set HF_HOME=/path/to/hf_cache
set TRANSFORMERS_CACHE=/path/to/hf_cache/transformers
set HUGGINGFACE_HUB_CACHE=/path/to/hf_cache/hub
set TORCH_HOME=/path/to/torch_cache
```

On Linux:

```bash
export HF_HOME=/path/to/hf_cache
export TRANSFORMERS_CACHE=/path/to/hf_cache/transformers
export HUGGINGFACE_HUB_CACHE=/path/to/hf_cache/hub
export TORCH_HOME=/path/to/torch_cache
```

Why:

- avoids filling the home partition
- makes repeated experiments much faster
- makes model downloads more predictable

### Optional Hugging Face login

Only needed if:

- you use gated/private models
- you hit rate limits

Example:

```bash
huggingface-cli login
```

For the current default public models, this is optional.

### GPU notes

For the current defaults on an A100:

- WavLM Large is reasonable
- DINOv2 Large is reasonable
- VideoMAE can be memory-heavy depending on clip length and batch size

Recommended first smoke test:

```bash
python smoke_test_foundation_models.py
```

File: [smoke_test_foundation_models.py](D:/Projects/AI-Projects/NeuroAid/smoke_test_foundation_models.py)

## 6. Datasets Now Wired into the Codebase

Current open-dataset wiring:

- `ItalianPDVoiceDataset`
- `FigsharePDVoiceDataset`
- `DepVidMoodDataset`
- `TappyDataset`
- `NeuroQWERTYDataset`
- `LMVDDataset`

File: [datasets.py](D:/Projects/AI-Projects/NeuroAid/src/data/datasets.py)

Important note:

- `TappyDataset` and `NeuroQWERTYDataset` are wired into behavioral training as open-data options.
- `LMVDDataset` is wired as a processed-feature multimodal research loader, because the public LMVD release may not include raw media in the same form as a normal video/audio dataset.

## 7. Checkpoints and Versioning

Checkpoint helper:

File: [checkpoints.py](D:/Projects/AI-Projects/NeuroAid/src/utils/checkpoints.py)

What it does:

- creates stable checkpoint names
- stores backbone metadata
- makes HF runs traceable

Examples of new-style names:

- `audio_encoder_daic__microsoft_wavlm-large__v1.pt`
- `vision_affectnet__facebook_dinov2-large__v1.pt`
- `fusion_model__multimodal_transformer__v1.pt`

Legacy checkpoint names are still kept for compatibility.

## 8. Startup Guide

This project is not driven by one single script only.

Use the following sequence.

### A. Prepare environment

```bash
pip install -r requirements.txt
python -m src.data.download --list
```

### B. Download or place datasets

Examples:

```bash
python -m src.data.download --open-only --condition parkinsons --recommended
python -m src.data.download --open-only --modality behavioral --recommended
```

Then discover paths:

```bash
python configure_data_paths.py /path/to/datasets
```

### C. Run backbone smoke test on the server

```bash
python smoke_test_foundation_models.py
```

### D. Train modality branches

Examples:

```bash
python -m src.training.train_audio --stage uci_parkinsons
python -m src.training.train_audio --stage daic_woz
python -m src.training.train_vision --stage pretrain
python -m src.training.train_vision --stage finetune_rafdb
```

### E. Run the orchestrated pipeline

If you want the repo’s built-in staged runner:

```bash
python -m src.training.train_all --dry-run
python -m src.training.train_all
```

This is the main pipeline-style script, but it does not replace every specialized script.

If old progress is polluting the run:

```bash
python -m src.training.train_all --reset-progress --dry-run
python -m src.training.train_all --reset-progress
```

### F. Train fusion

```bash
python -m src.training.train_fusion --phase frozen
```

### G. Run inference / demo

Inference:

```bash
python -m src.inference.inference --test
```

Local demo:

```bash
streamlit run app.py
```

## 9. Direct Answer: Is Everything Linked to the Pipeline Script Only?

No.

`train_all.py` is the main orchestration entry point, but the repo still has several specialized scripts:

- dataset download / discovery
- modality-specific training
- fusion training
- inference
- Streamlit demo

So the system is multi-entrypoint, not a single binary pipeline.

## 10. Recommended First Server Bring-Up

If I were setting up the A100 server from scratch, I would do this:

1. Install Python dependencies.
2. Set HF cache environment variables.
3. Download the recommended Parkinson's open datasets.
4. Run `python smoke_test_foundation_models.py`.
5. Reset stale training progress if this machine has older runs.
6. Train audio first.
7. Train behavioral on `tappy` / `nqmitcsxpd`.
8. Train vision if the dataset is ready.
9. Run fusion training after modality checkpoints exist.

That is the safest path to getting a reproducible first end-to-end run.
