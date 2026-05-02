# NeuroAid Open Dataset Strategy

## Goal

Prioritize datasets that are:
- Open or easy to access
- Large enough to support a research-grade pipeline
- Useful for a path toward production deployment

This document separates:
- **Task datasets**: directly useful for PD / depression / cognitive screening
- **Pretraining datasets**: useful for strong encoders before clinical fine-tuning

## Recommended Dataset Stack

### 1. Audio

#### Parkinson's / neurological voice

- **Italian Parkinson's Voice and Speech**
  - Current best open disease-specific raw audio source already in the repo
  - Useful for PD classification and speech biomarker modeling
  - Keep as a core fine-tuning dataset

- **UCI Parkinson's**
  - Small but easy baseline for tabular acoustic features
  - Good for smoke tests and classical benchmark baselines

- **Parkinson's telemonitoring**
  - Larger than UCI and useful for regression-style severity work
  - Good candidate for extending the audio branch beyond binary screening

#### Depression / mood voice

- **DEPAC**
  - Open paper-backed speech corpus with multiple tasks
  - Strong practical candidate for open depression-audio training
  - Better open-access fit than DAIC-WOZ for broad experimentation

- **PDCH**
  - Smaller than ideal, but clinician-grounded and higher quality
  - Strong evaluation / fine-tuning set for consultation-style depression modeling

#### Large-scale pretraining

- **MLCommons Unsupervised People's Speech**
  - Best open large-scale SSL pretraining option
  - Use for generic speech representation robustness

- **Mozilla Common Voice**
  - Good supplementary open speech source
  - Best used for robustness, accents, and device diversity rather than disease labels

### 2. Vision / video

#### Depression / affect / face video

- **LMVD**
  - Best currently identified open large-scale audiovisual depression dataset
  - Strong candidate to add to the repo roadmap
  - Especially valuable because it brings both audio and visual depression cues

- **DepVidMood**
  - Keep as an existing open depression-video source
  - Good starter set for the visual branch

#### Open facial-expression pretraining

- **FERV39k**
  - Large open video FER dataset
  - Strong candidate for video expression pretraining before clinical fine-tuning

- **FER+**
  - Easy open image-level facial expression baseline
  - Better fully open fallback than RAF-DB / AffectNet when access friction matters

### 3. Behavioral / digital biomarkers

#### Parkinson's typing / motor digital biomarkers

- **Tappy Keystroke Data**
  - Best currently identified open behavioral PD dataset
  - Larger and more deployment-relevant than small controlled lab alternatives

- **neuroQWERTY MIT-CSXPD**
  - Smaller than Tappy, but clinically relevant and open
  - Useful as a cleaner benchmark set

#### Cognitive impairment behavioral data

- **Clock-drawing related open datasets**
  - Useful for adding a cognitive behavioral branch with stronger public support
  - Public clock-drawing resources are easier to find than large open typing-plus-MCI datasets

## Practical Recommendation

### Phase 1: Strengthen research pipeline fast

- Audio PD: Italian PD Voice + UCI + Figshare
- Audio depression: DEPAC
- Vision depression: DepVidMood + LMVD
- Behavioral PD: Tappy + neuroQWERTY

### Phase 2: Better encoder pretraining

- Audio pretraining: People's Speech + Common Voice
- Vision pretraining: FER+ + FERV39k

### Phase 3: Production-oriented evaluation

- Reserve higher-quality clinical datasets for final evaluation and calibration
- Keep open datasets for model development, but validate on more clinically grounded sets before deployment

## Key Takeaway

If NeuroAid is meant to become deployable, the biggest open-data win is:

1. Add **DEPAC** for open depression speech
2. Add **LMVD** for larger open audiovisual depression coverage
3. Add **Tappy** and **neuroQWERTY** for the behavioral branch
4. Use **People's Speech / Common Voice** only for representation pretraining, not disease labels
