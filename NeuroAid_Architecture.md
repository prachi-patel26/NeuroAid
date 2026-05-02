# NeuroAid — Multimodal Neurological Health Monitoring System
### Complete Architecture, Model Design & Production Implementation Plan

> **Document scope:** This is the full technical blueprint for NeuroAid — a system that detects early neurological disorder indicators (Parkinson's disease, depression, mild cognitive impairment) from webcam video, microphone audio, and interactive behavioral tests. MLOps infrastructure is included as a production-grade support layer that keeps the system reliable, reproducible, and self-maintaining over time.

---

## Table of Contents

1. [Project Vision & Clinical Grounding](#1-project-vision--clinical-grounding)
2. [System Architecture Overview](#2-system-architecture-overview)
3. [Modality Branch 1 — Vision (Facial Behavior Analysis)](#3-modality-branch-1--vision-facial-behavior-analysis)
4. [Modality Branch 2 — Audio (Acoustic Transformer Pipeline)](#4-modality-branch-2--audio-acoustic-transformer-pipeline)
5. [Modality Branch 3 — Behavioral Digital Biomarkers](#5-modality-branch-3--behavioral-digital-biomarkers)
6. [Fusion Architecture — Cross-Modal Attention Transformer](#6-fusion-architecture--cross-modal-attention-transformer)
7. [Output Layer — Multi-Label Risk Classifier](#7-output-layer--multi-label-risk-classifier)
8. [Datasets — What to Use and Where to Get It](#8-datasets--what-to-use-and-where-to-get-it)
9. [Training Strategy & Reproducibility](#9-training-strategy--reproducibility)
10. [Production Infrastructure — MLOps Layer](#10-production-infrastructure--mlops-layer)
11. [API & Deployment Architecture](#11-api--deployment-architecture)
12. [Project Folder Structure](#12-project-folder-structure)
13. [Phased Build Plan (to April 29)](#13-phased-build-plan-to-april-29)
14. [Key Papers & References](#14-key-papers--references)

---

## 1. Project Vision & Clinical Grounding

NeuroAid is built on a straightforward clinical observation: neurological disorders like Parkinson's disease and major depression leave measurable traces in three places that are accessible without any special hardware — **the face, the voice, and the way a person interacts with a screen**. These are not new clinical insights. What is new is that AI can now quantify them at a precision and consistency that no human clinician can match during a 15-minute appointment.

### What the system detects and why those signals work

**Parkinson's Disease — Hypomimia and Dysarthria**

Parkinson's degrades the dopaminergic motor pathways, which causes two of its most detectable early signatures. The first is *hypomimia* — a progressive reduction in facial expressiveness, commonly called "masked facies." Clinically, this is scored on the MDS-UPDRS Part III Item 19 (0 = normal expressiveness, 4 = completely expressionless with lips parted at rest). The second is *dysarthria* — impaired control of the speech musculature leading to monotone, slurred, or shaky speech, with measurable changes in pitch variation, harmonic-to-noise ratio, and formant transitions.

Both signals are detectable before a patient or their family notices subjective symptoms, which is exactly what makes them useful as a screening tool.

**Depression — Flat Affect and Prosodic Flattening**

Major Depressive Disorder manifests in measurable audio-visual ways: reduced facial movement variability, longer speech pauses, lower pitch range, and psychomotor slowing. The DAIC-WOZ and E-DAIC datasets — the standard benchmarks for automated depression detection — use PHQ-8 scores as ground truth, making this disorder the most well-resourced target for training from a data standpoint.

**Mild Cognitive Impairment / Alzheimer's — Behavioral Slowing**

MCI is detectable through what researchers call *passive digital biomarkers* — subtle timing changes in everyday interactions. Flight time (the gap between releasing one key and pressing the next) and hold time (how long a finger stays on a key) are significantly correlated with MoCA scores (r = −0.468 for hold time). These behavioral markers are unique to NeuroAid's design and are not present in most published systems.

### Why multimodal matters

Every published single-modality model has a ceiling. The face tells you about motor expressiveness. The voice tells you about respiratory and articulatory control. Behavior tells you about working memory and executive function. No single signal is diagnostic on its own. The research is unambiguous: multimodal fusion consistently outperforms any unimodal approach. The integration of lip movement with speech cues under synchronous fusion strategies improves classification performance because modalities carry complementary, not redundant, information. NeuroAid's core architectural bet is that a properly designed fusion layer can discover and exploit exactly these complementarities.

---

## 2. System Architecture Overview

The following diagram represents the complete ML pipeline from raw input to output risk scores. This is the heart of the system — everything else (API, UI, MLOps) exists to serve this pipeline.

```
┌─────────────────────────────────────────────────────────────────────┐
│                          RAW INPUTS                                 │
│   Webcam video (5–10s)    Mic audio (30s)    Behavioral task        │
└────────────┬───────────────────┬──────────────────┬────────────────┘
             │                   │                  │
             ▼                   ▼                  ▼
┌────────────────┐  ┌────────────────┐  ┌────────────────────────┐
│ VISION ENCODER │  │ AUDIO ENCODER  │  │  BEHAVIORAL ENCODER    │
│                │  │                │  │                        │
│ ResNet50       │  │ Wav2Vec 2.0    │  │  Statistical feature   │
│ (AffectNet     │  │ (fine-tuned on │  │  extractor MLP         │
│  pretrained)   │  │  SAP-1005 +    │  │  (flight time, hold    │
│ + OpenFace 2.0 │  │  DAIC-WOZ)     │  │   time, IKD, RT)       │
│ Action Units   │  │ + CNN spectral │  │                        │
└───────┬────────┘  └───────┬────────┘  └──────────┬─────────────┘
        │                   │                      │
        ▼                   ▼                      ▼
┌────────────────┐  ┌────────────────┐  ┌────────────────────────┐
│  TEMPORAL      │  │  TRANSFORMER   │  │  FEATURE               │
│  MODELING      │  │  ENCODER       │  │  STATISTICS            │
│                │  │                │  │                        │
│ 3D-CNN +       │  │ Prosody +      │  │  Mean, variance,       │
│ BiLSTM across  │  │ timing         │  │  95th-percentile       │
│ frame sequence │  │ sequence       │  │  per metric            │
└───────┬────────┘  └───────┬────────┘  └──────────┬─────────────┘
        │                   │                      │
        └───────────────────┼──────────────────────┘
                            ▼
             ┌──────────────────────────────┐
             │  CROSS-MODAL ATTENTION       │
             │  TRANSFORMER  (FUSION)       │
             │                              │
             │  Inter-modal attention:      │
             │    each modality attends     │
             │    to all others             │
             │  Intra-modal attention:      │
             │    within-modality temporal  │
             │  Shared state matrices (B)   │
             │    per DepMamba design       │
             └──────────────┬───────────────┘
                            ▼
             ┌──────────────────────────────┐
             │  MULTI-LABEL CLASSIFIER      │
             │  Dense → Softmax per output  │
             └──────┬────────┬──────┬───────┘
                    ▼        ▼      ▼
             Parkinson's  Depression  Cognitive
              Risk Score  Risk Score   Score
              (0.0–1.0)   (0.0–1.0)  (0.0–1.0)
```

Each of the three branches operates independently during training and can be fine-tuned or replaced without affecting the others. The fusion transformer is trained on top of frozen (or partially frozen) encoders.

---

## 3. Modality Branch 1 — Vision (Facial Behavior Analysis)

### Why not just use FER2013

FER2013 is a 48×48 grayscale dataset from 2013. It was never designed for clinical use. Cross-database validation shows that a model trained on AffectNet and tested on RAF-DB achieves 77.37% accuracy, while a model trained on RAF-DB and tested on AffectNet achieves only 42.6%. The lesson is clear: scale and diversity during training determine how well a model generalizes, and FER2013 has neither at a clinical level. The optimal transfer learning strategy for NeuroAid is **pre-train on AffectNet, fine-tune on RAF-DB**, which achieves 83.37% accuracy on held-out data.

For Parkinson's hypomimia detection specifically, the dataset must shift entirely away from emotion classification datasets and toward clinically labeled facial videos.

### The vision pipeline in detail

**Step 1 — Frame extraction and face detection**

Extract frames at 15 fps from the webcam recording. For each frame, run OpenFace 2.0's CNN-based face detector, which handles non-frontal poses and partial occlusion robustly. OpenFace 2.0 outputs:
- 68 facial landmarks (2D and 3D)
- 17 Action Unit (AU) intensities (0.0–5.0 scale)
- 17 AU presence labels (binary)
- Head pose (pitch, roll, yaw)
- Eye gaze direction vectors

**Step 2 — Action Unit sequence construction**

The most discriminant AUs for neurological analysis, as identified by current research:

| Action Unit | Muscle Group | Relevance |
|---|---|---|
| AU4 | Brow lowerer | Depression, emotional flattening |
| AU6 | Cheek raiser | Parkinson's (reduced spontaneous smiling) |
| AU9 | Nose wrinkler | Correlated with neck rigidity (r = −0.36) |
| AU12 | Lip corner puller | Reduced variance in PD hypomimia |
| AU17 | Chin raiser | Correlated with upper limb rigidity (r = −0.4) |
| AU45 | Blink | Reduced blink rate in Parkinson's |

From a 10-second recording at 15fps, this produces a sequence of 150 frames × 17 AU intensities. The **variance of AU derivatives** — how rapidly and fluidly the AUs change over time — is the primary predictive feature for hypomimia. A healthy face has high, natural variance. A PD-affected face shows restricted, low-variance AU dynamics.

**Step 3 — Spatiotemporal feature extraction**

The AU time series alone captures the temporal pattern. The raw frame pixels capture spatial texture. Both are needed.

```
Frame sequence (T=150, H=224, W=224, C=3)
        ↓
    3D-CNN (ResNet-style with (2+1)D convolutions)
        → Spatial features per frame: 2048-dim
        ↓
    OpenFace AU sequence (T=150, 17 AUs)
        → Concatenated with spatial features: 2065-dim per timestep
        ↓
    BiLSTM (256 hidden units × 2 directions = 512-dim output)
        → Global average pooling over T
        ↓
    Vision feature vector: 512-dim
```

The (2+1)D convolution factorizes the 3D convolution into a 2D spatial convolution followed by a 1D temporal convolution. This reduces parameters by approximately 45% while preserving spatiotemporal modeling capability.

**Step 4 — Domain adaptation with triplet loss**

Standard cross-entropy loss treats all misclassifications equally. For this application, the embedding space needs to cluster PD samples together and push them away from healthy controls. This is achieved with triplet-loss metric learning:

```
L_triplet = max(0, d(anchor, positive) − d(anchor, negative) + margin)
```

Where:
- `anchor` = a video sample from a PD patient
- `positive` = another PD patient sample
- `negative` = a healthy control sample
- `margin` = 0.3 (tuned via validation)

This approach gives a +3.6% improvement over models trained without metric learning and is especially important when the training set is small, as it is for PD-specific datasets.

**Key accuracy benchmarks for vision branch:**
- Single-frame CNN baseline: 72.9%
- Spatiotemporal sequence modeling: 78.4% (+5.5%)
- AU domain adaptation with transfer learning: 87.3% (+14.4% cumulative)
- With triplet-loss refinement: ~83–87% (task-dependent)

### Pretrained model choices

| Component | Pretrained Model | Source |
|---|---|---|
| Face backbone | ResNet50 on AffectNet | HuggingFace / PyTorch Hub |
| AU extractor | OpenFace 2.0 | GitHub (TadasBaltrusaitis) |
| Temporal modeling | BiLSTM (trained from scratch) | PyTorch |
| Domain adapter | Triplet loss fine-tuning | Custom training loop |

---

## 4. Modality Branch 2 — Audio (Acoustic Transformer Pipeline)

### Why Wav2Vec 2.0

The key failure of traditional audio feature engineering (MFCCs, pitch, jitter, shimmer) is that it requires hand-designed feature selection. Wav2Vec 2.0 learns representations directly from raw waveforms in a self-supervised manner. Pre-trained on 960 hours of clean LibriSpeech speech, it builds a deep contextual understanding of speech at the phoneme, word, and prosodic levels. For pathological speech, these representations transfer dramatically better than engineered features.

The practical benchmark: fine-tuning Wav2Vec 2.0 on dysarthric speech (SAP-1005 corpus, 253 PD patients) yields a 37.62% Word Error Rate improvement over models trained on healthy speech only. For severity classification on the UA-Speech dataset (4 severity levels), the best current approach — Speaker-Agnostic Latent Regularisation (SALR) — achieves 70.48% accuracy, exceeding prior AI benchmarks by 16.58%.

### The audio pipeline in detail

**Step 1 — Audio preprocessing**

```
Raw mic input (WAV, 16kHz, 30 seconds)
    ↓
    Noise reduction (spectral subtraction)
    Voice activity detection (VAD) — extract speech segments only
    Silence padding to fixed length (30s = 480,000 samples at 16kHz)
    ↓
    Two parallel paths:
```

**Step 2a — Wav2Vec 2.0 path (contextual temporal features)**

```
Raw waveform → Wav2Vec 2.0 feature encoder (7-layer CNN)
    → Quantized latent representations
    → Transformer encoder (12 layers, 768-dim)
    → Contextualized speech embeddings: (T=937, 768) for 30s audio
    → Mean pooling over T → 768-dim global audio representation
```

The transformer layers are partially frozen during fine-tuning. The last 4 transformer layers and the task head are fine-tuned; the lower layers (which encode acoustic structure) remain frozen. This prevents catastrophic forgetting and is especially important with small datasets like UCI Parkinson's (195 samples).

**Step 2b — CNN spectral path (acoustic feature map)**

```
Raw waveform → Mel spectrogram (n_mels=128, hop_length=512)
    → CNN (3 conv layers, 2D)
    → Flattened spectral features: 256-dim
```

The CNN spectral path captures pitch contours, harmonic structure, and energy envelope — the classic acoustic biomarkers for Parkinson's (MDVP features: jitter %, shimmer %, HNR, DFA, RPDE, PPE).

**Step 3 — Dynamic gating fusion of both paths**

Rather than concatenating the two audio representations, a **dynamic gating mechanism** learns adaptive importance weights:

```
z_w2v = Wav2Vec 2.0 representation (768-dim)
z_cnn = CNN spectral representation (256-dim)

gate = sigmoid(W_gate · [z_w2v; z_cnn] + b_gate)   # learned scalar per dim
z_audio = gate * z_w2v + (1 − gate) * z_cnn        # weighted combination
z_audio_final = LayerNorm(z_audio)                  # 768-dim
```

This is the same gating design validated in the 2024 dual-path Parkinson's approach and ensures that in contexts where one representation is more informative (e.g., a noisy recording where spectral features degrade), the gate automatically up-weights the more reliable path.

**Step 4 — Speaker-Agnostic Latent Regularisation (SALR)**

The biggest danger in training on pathological speech is *speaker identity leakage* — the model learns to recognize individual voices rather than disease markers. SALR addresses this with a contrastive regularization term:

```
L_total = ε · L_reg + γ · L_CE

L_reg  = Triplet Margin Loss (same-severity, different-speaker pairs closer;
          same-speaker, different-severity pairs further)
L_CE   = Standard cross-entropy classification loss

ε = 0.01 (low weight to prevent regularization from dominating)
γ = 1.0
```

Training uses **leave-one-speaker-out cross-validation** to ensure generalization to speakers the model has never heard.

**Audio features extracted for behavioral analysis (alongside deep embeddings):**

| Feature | Clinical Meaning |
|---|---|
| Mean pitch (F0) | Lower and flatter in depression |
| Pitch standard deviation | Monotonicity indicator — key PD marker |
| Speech rate (syllables/sec) | Slowed in PD, psychomotor retardation in MDD |
| Pause rate and duration | Extended pauses correlate with Aβ pathology |
| Jitter (%) | Cycle-to-cycle F0 variation — PD vocal tremor |
| Shimmer (%) | Amplitude perturbation — PD vocal tremor |
| Harmonic-to-noise ratio | Vocal quality degradation in PD |
| Percentage silence duration (PSD) | Predictor of amyloid-beta status (AUC = 0.845) |

---

## 5. Modality Branch 3 — Behavioral Digital Biomarkers

This branch is NeuroAid's most distinctive contribution. No existing publicly deployed screening tool captures behavioral timing dynamics from interactive tasks at this level of granularity. The research basis is strong: keystroke timing features can detect MCI with **97.9% sensitivity and 96.9% specificity** for flight time alone.

### The behavioral task suite

NeuroAid presents the user with a 3–5 minute structured test sequence. Each task generates a time-series of interaction events that are logged at millisecond precision.

**Task 1 — Free typing (90 seconds)**

The user types a prompted paragraph. Every keydown and keyup event is captured. Features extracted:

```
Hold Time (HT):         keyup_time − keydown_time (per key)
Flight Time (FT):       keydown_time[n+1] − keyup_time[n] (between keys)
Inter-Key Delay (IKD):  keydown_time[n+1] − keydown_time[n] (press-to-press)
Bigram-specific IKD:    IKD computed for common letter pairs (e.g., "th", "he", "in")
IKD 95th percentile:    Captures cognitive pausing behavior, not just motor speed
IKD deviation:          Speed variability across the session
```

The longer HT and FT in MCI patients are attributed to **working memory deficits** rather than motor dysfunction — this is supported by the correlation with the Corsi block-tapping test and the lack of correlation with the grooved pegboard test (which measures pure hand dexterity).

**Task 2 — Reaction time (20 trials)**

Colored circles appear at random positions with a random delay (1.5–4s). The user taps as quickly as possible. Features:

```
Mean RT:          Average across 20 trials
RT variance:      Consistency of response — high variance is a cognitive marker
False start rate: Anticipatory taps before stimulus appearance
RT trend:         Linear slope across trials — fatigue or learning effects
```

**Task 3 — DCTclock (digital clock drawing test)**

The user draws a clock face showing a specific time (e.g., "ten past eleven") using a touch or mouse. The system captures:

```
Pre-planning pause time:   Latency before first pen-down event
Think time (inter-stroke): Pauses between strokes during drawing
Stroke velocity:           Drawing speed
Spatial accuracy:          Number placement, hand length ratio
Total task time
```

Performance on the DCTclock is significantly associated with amyloid-beta (Aβ) and tau pathology as measured by PET neuroimaging, making it the single most clinically validated behavioral test in this suite.

**Task 4 — Digit span (memory probe)**

A sequence of digits is shown briefly (3–9 digits, adaptive difficulty). The user types them back in order. Features:

```
Maximum span achieved
Error pattern (omissions vs. substitutions)
Response latency per digit
Performance under dual-task conditions (typing + listening)
```

### Behavioral feature vector construction

All behavioral tasks produce event logs. The feature extraction module computes per-task statistics and assembles a fixed-length feature vector:

```python
behavioral_features = {
    # Keystroke features
    "ht_mean":       np.mean(hold_times),
    "ht_std":        np.std(hold_times),
    "ft_mean":       np.mean(flight_times),
    "ft_std":        np.std(flight_times),
    "ft_p95":        np.percentile(flight_times, 95),
    "ikd_deviation": coefficient_of_variation(ikd_values),
    
    # Reaction time features
    "rt_mean":       np.mean(reaction_times),
    "rt_std":        np.std(reaction_times),
    "rt_trend":      linear_slope(reaction_times),
    "false_starts":  count(anticipatory_taps),
    
    # Clock test features
    "preplan_time":  first_stroke_latency,
    "think_time":    mean(inter_stroke_pauses),
    "spatial_score": clock_accuracy_metric(),
    
    # Memory features
    "digit_span":    max_correct_span,
    "latency_mean":  mean(recall_latencies),
}
```

This produces a ~20-dimensional feature vector that is normalized (z-score, fit on training data) and passed through a 3-layer MLP encoder to produce a 128-dim behavioral embedding.

---

## 6. Fusion Architecture — Cross-Modal Attention Transformer

This is where NeuroAid becomes more than the sum of its parts. The fusion layer is not a simple concatenation. It is a **cross-modal attention transformer** that explicitly models the relationships between what the face is doing, what the voice is doing, and how the person is behaving — at the same time.

### Why cross-modal attention

Consider what happens in depression: the face shows flat affect, the voice is monotone, and typing is slow. These three signals are not independent — they are correlated expressions of the same underlying state. A model that can learn *"when the face shows flat affect AND the voice is monotone, the depression confidence should be much higher than either alone would suggest"* is doing something fundamentally different from a model that concatenates features and hopes a linear layer figures out the interaction.

Cross-modal attention lets each modality's features query the other modalities' features to discover exactly these interactions.

### Architecture design (based on DepMamba, ICASSP 2025)

The DepMamba paper introduces two key innovations that NeuroAid adopts:
1. **Hierarchical contextual modeling**: CNNs for local features + SSM/transformer blocks for global dependencies
2. **Progressive multimodal fusion**: A Multimodal Alignment Module (MAM) that maps all modalities to a consistent spatiotemporal resolution before fusion

The **parameter-sharing strategy** in DepMamba is particularly important: the state transition matrices (B) are shared across the audio and visual Mamba blocks. This forces the audio and visual streams to learn a common distribution — they become interoperable, not just concatenated.

```
Input feature vectors (after encoders):
    z_vision:      (512-dim)   from 3D-CNN + BiLSTM
    z_audio:       (768-dim)   from Wav2Vec 2.0 gated path
    z_behavioral:  (128-dim)   from MLP encoder

Step 1 — Project all modalities to common dimension D=256:
    h_v = Linear(512 → 256)(z_vision)       + PositionalEncoding
    h_a = Linear(768 → 256)(z_audio)        + PositionalEncoding
    h_b = Linear(128 → 256)(z_behavioral)   + PositionalEncoding

Step 2 — Intra-modal self-attention (each modality attends to itself):
    h_v' = TransformerEncoder(h_v, heads=4)
    h_a' = TransformerEncoder(h_a, heads=4)
    h_b' = TransformerEncoder(h_b, heads=4)

Step 3 — Inter-modal cross-attention (each modality attends to others):
    h_v→a = CrossAttention(query=h_v', key=h_a', value=h_a')
    h_a→v = CrossAttention(query=h_a', key=h_v', value=h_v')
    h_v→b = CrossAttention(query=h_v', key=h_b', value=h_b')
    ... (all 6 pairwise cross-attention paths)

Step 4 — Tri-modal fusion:
    h_fused = LayerNorm(Concat([h_v→a, h_a→v, h_v→b,
                                h_a→b, h_b→v, h_b→a]))
    h_fused = FeedForward(h_fused, dim=512)

Step 5 — Global representation:
    z_global = MeanPool(h_fused)   →   512-dim global embedding
```

DepMamba achieves **75.0% precision and 82.9% recall** on the D-Vlog and E-DAIC datasets using this architecture, which is the current state-of-the-art for multimodal depression detection.

### Loss function during fusion training

The fusion transformer is trained end-to-end with a multi-task loss:

```
L_total = λ_pd  · BCE(ŷ_pd,  y_pd)
        + λ_dep · BCE(ŷ_dep, y_dep)
        + λ_mci · BCE(ŷ_mci, y_mci)
        + λ_reg · L_triplet(z_global)
        + λ_cal · L_calibration

λ_pd = λ_dep = λ_mci = 1.0
λ_reg = 0.1
λ_cal = 0.05    (calibration loss to ensure probabilities are meaningful)
```

Calibration loss is included because NeuroAid outputs risk *probabilities*, and in any clinical context, a model that outputs 0.8 must actually be correct ~80% of the time. Uncalibrated models are dangerous for risk communication. The calibration loss penalizes Expected Calibration Error (ECE).

---

## 7. Output Layer — Multi-Label Risk Classifier

```
z_global (512-dim)
    → Dense(512 → 256) + ReLU + Dropout(0.3)
    → Dense(256 → 128) + ReLU + Dropout(0.2)
    → Three separate heads (one per disorder):
        → Dense(128 → 1) + Sigmoid → Parkinson's risk score (0.0–1.0)
        → Dense(128 → 1) + Sigmoid → Depression risk score  (0.0–1.0)
        → Dense(128 → 1) + Sigmoid → Cognitive impairment   (0.0–1.0)
```

The output is **not a diagnosis**. It is a risk score that flags the need for professional evaluation. The system includes explicit uncertainty quantification using Monte Carlo Dropout — running inference 20× with dropout active and reporting mean ± std for each score. A high uncertainty (std > 0.15) triggers a "low confidence — please retake assessment" message.

### Risk score thresholds (informed by clinical literature)

| Score Range | Output Label | Recommended Action |
|---|---|---|
| 0.0 – 0.35 | Low risk | No action needed |
| 0.35 – 0.60 | Moderate risk | Suggest repeat in 3 months |
| 0.60 – 0.80 | Elevated risk | Strongly recommend GP consultation |
| 0.80 – 1.00 | High risk | Recommend urgent neurological referral |

---

## 8. Datasets — What to Use and Where to Get It

### Primary training datasets

| Dataset | Disorder | Modality | Size | Access |
|---|---|---|---|---|
| UCI Parkinson's | Parkinson's | Audio (MDVP features) | 195 samples, 31 subjects | Open — Kaggle |
| SAP-1005 (Speech Accessibility Project) | Parkinson's | Audio (raw speech) | 253 PD subjects | Open — SAP website |
| PD-FEV | Parkinson's | Video (facial expression) | Controlled lab videos | Request — IEEE DataPort |
| PPMI | Parkinson's | Multi (clinical + video) | 400+ subjects | Free registration — ppmi-info.org |
| DAIC-WOZ | Depression | Audio + Video | 189 sessions | Free data agreement — USC |
| E-DAIC | Depression | Audio + Video | 275 sessions | Free data agreement — USC |
| D-Vlog | Depression | Video (YouTube vlogs) | 961 vlogs | Open |
| AffectNet | Emotion/Face | Images | 450,000 annotated | Free registration |
| RAF-DB | Emotion/Face | Images | 30,000 images | Free registration |
| UA-Speech | Dysarthria | Audio | 15 speakers, 4 severity levels | Free — UIUC |

### The subject leakage warning

Research published in 2025 identifies **subject leakage** as the most common catastrophic methodological flaw in multimodal depression detection papers. Subject leakage occurs when data from the same participant appears in both the training and validation sets. Without strict disjoint participant splits, models appear to perform dramatically better than they actually do — some published models perform worse than a mean predictor when leakage is properly controlled. 

**NeuroAid must implement strict participant-level splits across all datasets.** The split is by participant ID, not by sample. If participant 007 has 5 video clips, all 5 go to the same fold — either all train or all validation, never both.

### Data versioning with DVC

```bash
# Initialize DVC in your repo
dvc init

# Track each dataset
dvc add data/raw/uci_parkinsons/
dvc add data/raw/daic_woz/
dvc add data/raw/affectnet_sample/

# Push to remote (S3, GDrive, etc.)
dvc remote add -d myremote gdrive://YOUR_FOLDER_ID
dvc push
```

Every dataset version gets a `.dvc` pointer file that is committed to Git. Any team member runs `dvc pull` to get the exact data version used for any experiment.

---

## 9. Training Strategy & Reproducibility

### Stage 1 — Train modality encoders independently

Each branch is trained on its own task before fusion. This prevents the fusion layer from over-relying on the strongest modality and ignoring the weaker ones.

```
Vision encoder:
    Task: Facial expression classification (AffectNet 8-class)
    Then fine-tune: PD vs HC binary classification on PD-FEV
    Optimizer: AdamW, lr=1e-4, weight_decay=0.01
    Scheduler: CosineAnnealingLR (T_max=50 epochs)
    Batch size: 32
    Augmentation: Random crop, horizontal flip, color jitter, random erasing

Audio encoder:
    Task: Fine-tune Wav2Vec 2.0 on SAP-1005 (WER minimization)
    Then: PD severity classification (4-class) on UA-Speech
    Then: Depression detection (binary) on DAIC-WOZ
    Optimizer: AdamW, lr=5e-5 (lower — large pretrained model)
    Freeze: Bottom 8 transformer layers
    Fine-tune: Top 4 layers + task head

Behavioral encoder:
    Task: MCI vs HC binary classification on keystroke features
    MLP: [20 → 64 → 128] with BatchNorm and Dropout(0.3)
    Optimizer: Adam, lr=1e-3
```

### Stage 2 — Train fusion transformer

Freeze all encoder weights. Train only the fusion transformer and classification heads.

```
Fusion training:
    Optimizer: AdamW, lr=3e-4
    Batch size: 16 (multimodal batches are memory-heavy)
    Epochs: 30
    Gradient clipping: max_norm=1.0
    Mixed precision: torch.cuda.amp (FP16)
```

### Stage 3 — End-to-end fine-tuning (optional, GPU required)

Unfreeze encoders with a very low learning rate (1e-5) and fine-tune the entire system jointly. This stage is optional for the April 29 deadline — stages 1 and 2 are sufficient for a strong result.

### Experiment tracking with MLflow

Every training run is automatically logged:

```python
import mlflow

mlflow.set_experiment("neuroaid_vision_branch")

with mlflow.start_run(run_name="resnet50_affectnet_triplet_v3"):
    # Log hyperparameters
    mlflow.log_params({
        "backbone": "resnet50",
        "pretrain_dataset": "affectnet",
        "lr": 1e-4,
        "triplet_margin": 0.3,
        "batch_size": 32,
        "epochs": 50,
    })
    
    # Training loop...
    for epoch in range(epochs):
        train_loss, val_auc = train_epoch(model, ...)
        
        mlflow.log_metrics({
            "train_loss": train_loss,
            "val_auc": val_auc,
            "val_f1": val_f1,
        }, step=epoch)
    
    # Log model artifact
    mlflow.pytorch.log_model(
        model,
        artifact_path="vision_encoder",
        registered_model_name="neuroaid-vision-encoder",
        signature=mlflow.models.infer_signature(sample_input, sample_output),
    )
```

**Model registry aliases:**
- `@champion` — the model currently in production
- `@challenger` — a newly trained model being evaluated
- `@baseline` — the original v1 model used for comparison

Promoting a challenger to champion requires: (a) AUC improvement ≥ 0.02, (b) calibration ECE < 0.05, (c) no regression on any disorder subgroup.

---

## 10. Production Infrastructure — MLOps Layer

The MLOps layer is not a separate project — it is what keeps NeuroAid working correctly after the first deployment. Without it, a deployed medical AI model silently degrades as the population using it shifts, the recording hardware varies, and edge cases accumulate.

### The core problem: drift

A model trained today on a specific dataset will perform worse in 6 months without any code changes. This happens for two reasons:

**Data drift (covariate shift):** The statistical distribution of inputs changes. Example: the training data was collected with a specific microphone type, but production users have different devices. The acoustic characteristics shift, and the Wav2Vec 2.0 features drift.

**Concept drift:** The relationship between inputs and outputs changes. Example: a new flu season causes vocal changes in the general population that mimic some depression speech markers. False positive rates spike.

### Drift detection with Evidently AI

```python
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, ModelPerformancePreset

# Daily drift report
report = Report(metrics=[
    DataDriftPreset(
        drift_share=0.3,     # Alarm if >30% of features drift
        stattest="wasserstein",
        stattest_threshold=0.1   # Wasserstein distance threshold
    ),
])

report.run(
    reference_data=reference_df,    # Training data distribution
    current_data=production_df,     # Last 7 days of production data
)

# Population Stability Index check
# PSI > 0.25 → significant distribution shift → trigger retraining
```

For the audio branch, track these features in production:
- Mean pitch distribution (F0)
- Speech rate distribution
- Silence ratio per session
- Wav2Vec 2.0 embedding cosine similarity (batch mean vs. training batch mean)

For the vision branch:
- AU6, AU12, AU17 intensity distributions
- Mean landmark confidence score from OpenFace
- Frame-level image brightness and blur (device quality proxy)

**Alert thresholds:**

| Metric | Warning | Critical | Action |
|---|---|---|---|
| Wasserstein distance | > 0.05 | > 0.10 | Inspect + investigate |
| PSI | > 0.10 | > 0.25 | Trigger retraining pipeline |
| Model AUC on labeled subset | < 0.80 | < 0.72 | Rollback to @baseline |
| Prediction confidence mean | < 0.60 | < 0.50 | Increase uncertainty threshold |
| Calibration ECE | > 0.08 | > 0.15 | Recalibrate or retrain |

Since ground truth labels (actual clinical diagnoses) are rarely available in real-time production, NeuroAid uses **confidence-based performance estimation** (as implemented in NannyML): when the model's average confidence on production data drops significantly below training confidence, this predicts accuracy degradation *before* labels arrive — typically 2–4 weeks in advance.

### Automated retraining pipeline (CI/CT)

```
Evidently AI detects drift → PSI > 0.25
        ↓
    GitHub Actions workflow triggered:
        dvc pull (latest data)
        New data appended to training set (data versioned in DVC)
        mlflow run train_pipeline.py
        Automated evaluation: AUC, F1, ECE on held-out set
        If performance > @champion: register as @challenger
        ↓
    Human-in-the-loop gate (Slack alert):
        "New challenger model registered. AUC: 0.87 (+0.03).
         Approve promotion to @champion? [Yes / No]"
        ↓
    If approved:
        mlflow.client.set_registered_model_alias(
            "neuroaid-fusion", "champion", version=new_version
        )
        Docker image rebuilt and pushed to registry
        Kubernetes rolling update (zero-downtime)
```

The human-in-the-loop gate is **non-negotiable for medical AI**. Fully automated promotion without human review is not appropriate in a clinical screening context.

### Monitoring with Prometheus + Grafana

**Prometheus scrapes these metrics from the FastAPI application:**

```python
from prometheus_client import Counter, Histogram, Gauge

# Request metrics
inference_requests_total = Counter(
    "neuroaid_inference_requests_total",
    "Total inference requests",
    ["disorder", "risk_level"]
)

inference_duration_seconds = Histogram(
    "neuroaid_inference_duration_seconds",
    "Inference latency distribution",
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
)

# Model health metrics
model_confidence_gauge = Gauge(
    "neuroaid_model_confidence_mean",
    "Rolling mean prediction confidence",
    ["modality"]
)

drift_score_gauge = Gauge(
    "neuroaid_drift_score",
    "Current PSI drift score per feature",
    ["feature_name"]
)
```

**Grafana dashboards to build:**
- Request volume per disorder (hourly, daily)
- Inference latency p50/p95/p99
- Model confidence distribution (rolling 24h)
- Feature drift scores (heatmap per feature)
- Retraining trigger history

---

## 11. API & Deployment Architecture

### FastAPI endpoints

```python
# POST /analyze — main inference endpoint
# Accepts multipart form: video file + audio file + behavioral_json

@app.post("/analyze")
async def analyze(
    video: UploadFile = File(...),    # WebM/MP4, max 50MB
    audio: UploadFile = File(...),    # WAV/OGG, max 10MB  
    behavioral: str = Form(...),      # JSON string of behavioral_features
):
    # 1. Preprocess each modality
    # 2. Run through respective encoders
    # 3. Fuse and classify
    # 4. Return risk scores + uncertainty + explanation
    return {
        "parkinsons_risk":  0.23,
        "depression_risk":  0.61,
        "cognitive_score":  0.18,
        "uncertainty":      {"parkinsons": 0.04, "depression": 0.11, "cognitive": 0.06},
        "confidence":       "high",
        "dominant_signals": ["flat_prosody", "reduced_au12_variance"],
        "inference_time_ms": 847,
    }

# GET /health — liveness + readiness probe
# GET /metrics — Prometheus metrics endpoint
# POST /feedback — clinician label submission for retraining
```

### Docker setup

```dockerfile
FROM python:3.11-slim

# System deps for OpenFace and audio processing
RUN apt-get update && apt-get install -y \
    libopencv-dev libboost-all-dev ffmpeg libsndfile1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download model weights at build time (not runtime)
COPY scripts/download_models.py .
RUN python download_models.py

COPY . .

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
```

### Kubernetes deployment (optional, extra marks)

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: neuroaid-api
spec:
  replicas: 2
  selector:
    matchLabels:
      app: neuroaid-api
  template:
    spec:
      containers:
      - name: neuroaid-api
        image: neuroaid/api:latest
        resources:
          requests:
            memory: "4Gi"
            cpu: "2"
          limits:
            memory: "8Gi"
            cpu: "4"
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
        env:
        - name: MLFLOW_TRACKING_URI
          valueFrom:
            secretKeyRef:
              name: neuroaid-secrets
              key: mlflow-uri
```

---

## 12. Project Folder Structure

```
neuroaid/
│
├── data/
│   ├── raw/
│   │   ├── uci_parkinsons/           # UCI dataset (open)
│   │   ├── daic_woz/                 # DAIC-WOZ (gated access)
│   │   ├── affectnet_sample/         # AffectNet subset
│   │   └── behavioral_collected/     # Self-collected behavioral data
│   ├── processed/
│   │   ├── audio_features/           # Wav2Vec 2.0 embeddings (cached)
│   │   ├── vision_features/          # OpenFace AU sequences (cached)
│   │   └── behavioral_features/      # Normalized feature vectors
│   └── *.dvc                         # DVC pointer files (committed to Git)
│
├── models/
│   ├── vision_encoder/
│   │   ├── resnet50_affectnet.pt
│   │   └── bilstm_temporal.pt
│   ├── audio_encoder/
│   │   └── wav2vec2_finetuned/       # HuggingFace format
│   ├── behavioral_encoder/
│   │   └── mlp_behavioral.pt
│   └── fusion/
│       └── cross_modal_transformer.pt
│
├── backend/
│   ├── main.py                       # FastAPI application
│   ├── inference/
│   │   ├── vision_pipeline.py
│   │   ├── audio_pipeline.py
│   │   ├── behavioral_pipeline.py
│   │   └── fusion_pipeline.py
│   ├── preprocessing/
│   │   ├── video_preprocess.py       # Frame extraction, OpenFace
│   │   ├── audio_preprocess.py       # VAD, resampling
│   │   └── behavioral_features.py    # Keystroke feature extraction
│   └── monitoring/
│       ├── drift_detector.py         # Evidently AI integration
│       └── metrics_exporter.py       # Prometheus metrics
│
├── training/
│   ├── train_vision.py
│   ├── train_audio.py
│   ├── train_behavioral.py
│   ├── train_fusion.py
│   └── evaluate.py
│
├── mlops/
│   ├── dvc.yaml                      # DVC pipeline definition
│   ├── params.yaml                   # All hyperparameters (single source of truth)
│   ├── mlflow_registry.py            # Model promotion logic
│   ├── drift_monitor.py              # Scheduled drift detection
│   └── retrain_trigger.py            # Automated retraining orchestration
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_vision_training.ipynb
│   ├── 03_audio_training.ipynb
│   ├── 04_fusion_training.ipynb
│   └── 05_evaluation_report.ipynb
│
├── tests/
│   ├── unit/
│   │   ├── test_preprocessing.py
│   │   └── test_feature_extraction.py
│   └── integration/
│       └── test_inference_pipeline.py
│
├── .github/
│   └── workflows/
│       ├── ci.yml                    # Lint + test on every PR
│       ├── cd.yml                    # Build + push Docker on merge to main
│       └── ct.yml                    # Continuous training on drift trigger
│
├── docker-compose.yml                # Local dev: API + MLflow + Prometheus + Grafana
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## 13. Phased Build Plan (to April 29)

### Phase 1 — Data & baseline models (Weeks 1–2)

- [ ] Get data access: UCI Parkinson's (immediate), AffectNet/RAF-DB (free registration), DAIC-WOZ (1–2 week turnaround for data agreement)
- [ ] Set up DVC with a Google Drive remote
- [ ] Set up MLflow tracking server (local Docker or Dagshub free tier)
- [ ] Train vision encoder: ResNet50 fine-tuned on AffectNet → RAF-DB
- [ ] Train audio encoder baseline: Wav2Vec 2.0 fine-tuned on UCI Parkinson's
- [ ] Build the behavioral task web interface (HTML/JS, millisecond-precision event logging)
- [ ] Establish evaluation protocol (participant-level splits, strict no-leakage)

### Phase 2 — Full modality branches + fusion (Weeks 3–4)

- [ ] Add OpenFace AU extraction to vision pipeline
- [ ] Implement SALR for audio encoder (triplet loss + leave-one-speaker-out CV)
- [ ] Collect ~50 behavioral samples from team + friends (labelled "healthy control")
- [ ] Implement cross-modal attention transformer fusion layer
- [ ] First end-to-end training run
- [ ] Log all experiments in MLflow; register best model

### Phase 3 — Production pipeline + MLOps (Weeks 5–6)

- [ ] Build FastAPI inference server
- [ ] Dockerize everything
- [ ] Set up Evidently AI drift monitoring with reference dataset from training data
- [ ] Set up Prometheus + Grafana (use the official Docker images)
- [ ] Set up GitHub Actions: CI (tests on PR), CD (Docker build on merge), CT (drift-triggered retraining)
- [ ] Test the full automated retraining loop with an artificially induced drift scenario

### Phase 4 — Demo preparation (Week 7 — final week)

- [ ] Record a demo video showing end-to-end inference
- [ ] Prepare the Grafana dashboard for live display
- [ ] Demonstrate the drift trigger: corrupt a batch of production data → watch Evidently alert → watch CT pipeline fire → watch new model registered in MLflow
- [ ] Write README with setup instructions

---

## 14. Key Papers & References

| Paper | Relevance |
|---|---|
| **DepMamba** (ICASSP 2025) | State-of-the-art multimodal depression detection; progressive fusion architecture |
| **OpenFace 2.0** (Baltrusaitis et al.) | AU extraction toolkit for hypomimia detection |
| **Wav2Vec 2.0** (Baevski et al., 2020) | Self-supervised audio representation; fine-tuned for dysarthria |
| **SALR** (2024) | Speaker-agnostic latent regularisation for dysarthric speech classification |
| **DAIC-WOZ subject leakage analysis** (2025) | Critical methodology warning for multimodal depression models |
| **AffectNet vs RAF-DB benchmarks** (2024) | Cross-domain facial expression generalization |
| **Keystroke dynamics MCI detection** (2024–25) | Flight time 97.9% sensitivity / 96.9% specificity |
| **DCTclock and amyloid-beta** (2024) | Digital clock drawing test + PET biomarker correlation |
| **Evidently AI drift detection** (2024) | Wasserstein distance + PSI thresholds for medical AI |
| **MLflow model registry best practices** (2024) | Mutable aliases, calibration, lineage tracking |

---

> **Disclaimer:** NeuroAid is a research and screening tool. It does not provide medical diagnoses. All risk scores must be interpreted by qualified clinicians. The system is designed to flag patterns that warrant professional investigation — not to replace neurological assessment.

---

*Document version: 1.0 | Last updated: March 2026*
*Architecture based on: DepMamba (ICASSP 2025), OpenFace 2.0, Wav2Vec 2.0, SALR, DAIC-WOZ/E-DAIC benchmarks*
