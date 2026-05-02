# NeuroAid Dataset Catalog

This repo now treats dataset choice as part of the architecture, not just a download script.

## Quick Start

```bash
# List the current catalog
python -m src.data.download --list

# Show only the recommended Parkinson's datasets
python -m src.data.download --list --condition parkinsons --recommended

# Download only the recommended open behavioral datasets
python -m src.data.download --open-only --modality behavioral --recommended

# Download one dataset directly
python -m src.data.download --dataset tappy
```

## Recommended Open Datasets

### Parkinson's

| Key | Modality | Access | Why it matters |
|---|---|---|---|
| `italian_pd_voice` | Audio | Open | Best current open raw speech dataset already aligned with the repo's audio branch |
| `figshare_pd_voice` | Audio | Open | Useful supervised PD-vs-control audio set |
| `tappy` | Behavioral | Open | Naturalistic keystroke biomarker dataset from PhysioNet |
| `nqmitcsxpd` | Behavioral | Open | Smaller but clinically cleaner keystroke dataset from PhysioNet |

### Depression

| Key | Modality | Access | Why it matters |
|---|---|---|---|
| `lmvd` | Audio + Vision | Open | Better public multimodal depression candidate than the earlier video-only placeholder choices |
| `depvidmood` | Vision | Open | Useful for quick prototyping, but weaker than LMVD for long-term direction |

### Foundation / Pretraining

| Key | Modality | Access | Why it matters |
|---|---|---|---|
| `common_voice` | Audio | Registration/manual | Strong open speech pretraining corpus |
| `fer2013` | Vision | Open | Lightweight facial-expression pretraining and smoke-test dataset |

## Gated But Strategically Important

| Key | Access | Why it still matters |
|---|---|---|
| `daic_woz` | Agreement | Still one of the most important depression benchmarks |
| `ppmi` | Agreement | Strong later-stage validation dataset for Parkinson's |
| `mpower` | Registration | Very valuable production-oriented Parkinson's mobile biomarker dataset |

## CLI Filters

The downloader now supports:

- `--modality audio|vision|behavioral|audio_features|eeg|multimodal|text`
- `--condition parkinsons|depression|cognitive|foundation`
- `--recommended`

Examples:

```bash
python -m src.data.download --list --modality audio
python -m src.data.download --open-only --condition depression
python -m src.data.download --all --condition parkinsons --recommended
```

## Notes

- `LMVD` is a strong public depression candidate, but the public release contains processed features rather than raw videos.
- `Common Voice` should be treated as representation pretraining data, not disease-labeled supervision.
- The EEG datasets remain in the catalog for research, but EEG is not part of the current core product modality plan.
