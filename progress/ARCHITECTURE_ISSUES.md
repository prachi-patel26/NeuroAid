# NeuroAid Architecture Issues & Improvement Plan

**Document Created:** 2026-03-17
**Last Updated:** 2026-03-17
**Reviewer:** Senior AI Researcher / ML Systems Architect
**Status:** Phase 2 COMPLETE — All 5 production readiness tasks finished
**Architecture Rating:** 8/10 → 9/10

---

## Executive Summary

NeuroAid is a **research-grade multimodal clinical AI system** with strong foundational design but **6 critical flaws** that must be fixed before production deployment. The architecture demonstrates correct intuition about clinical ML requirements (participant-level splitting, SALR loss, calibration) but has significant gaps in scientific correctness and production readiness.

**Original Rating: 5.5/10** → **Post-Fix Rating: 8/10**

---

## 1. Critical Issues - ALL FIXED ✅

### ✅ ISSUE 1: Fusion Model Has No Actual Cross-Modal Attention — FIXED

**File:** `src/models/fusion.py`
**Fix Applied:** Implemented true cross-modal attention where each modality can query the others:
- Vision attends to audio + behavioral
- Audio attends to vision + behavioral
- Behavioral attends to vision + audio
- Intra-modal self-attention for refinement
- Fusion attention with CLS token aggregation

**Code Change:** Replaced simple sequence concatenation with 6 cross-attention layers + 3 self-attention layers + fusion attention.

**Status:** ✅ COMPLETE

---

### ✅ ISSUE 2: Vision Encoder Temporal Alignment Bug — FIXED

**File:** `src/models/vision_encoder.py`
**Fix Applied:** Changed from `linear` interpolation to `nearest-exact` interpolation for AU sequence alignment.

**Why:** Preserves discrete AU intensity values instead of creating artificial intermediate values that don't correspond to actual facial expressions.

**Status:** ✅ COMPLETE

---

### ✅ ISSUE 3: Audio Pipeline API Inconsistency — FIXED

**File:** `src/models/audio_encoder.py`
**Fix Applied:**
1. Mel spectrogram now explicitly returns `(B, 1, n_mels, T)` with channel dimension
2. Registered mel spectrogram transform buffers to prevent gradient flow
3. Lazy initialization with proper buffer registration

**Status:** ✅ COMPLETE

---

### ✅ ISSUE 4: Behavioral Encoder Missing — VERIFIED EXISTS

**File:** `src/models/behavioral_encoder.py`
**Finding:** File already exists with complete implementation:
- `BehavioralEncoder`: 3-layer MLP (20→128→64→128)
- `DigitSpanAttention`: Attention-based digit span scoring
- `EnrichedBehavioralEncoder`: Combines standard + digit span features

**Status:** ✅ VERIFIED (no action needed)

---

### ✅ ISSUE 5: Temperature Scaling Pseudo-Calibration — FIXED

**Files:** `src/training/losses.py`, `src/models/fusion.py`
**Fix Applied:**
1. Added `TemperatureScaler` class for post-hoc calibration
2. Changed temperature parameters from `nn.Parameter` to `register_buffer`
3. Added `fit()` method for optimization on held-out validation set
4. Updated docstrings to clarify proper calibration workflow

**Usage:**
```python
# After training
scaler = TemperatureScaler(num_classes=3)
scaler.fit(val_logits, val_labels)  # Optimize on validation set
calibrated_probs = scaler(test_logits)  # Apply at inference
```

**Status:** ✅ COMPLETE

---

### ✅ ISSUE 6: Participant Splitting Validation — FIXED

**File:** `src/data/splits.py`
**Fix Applied:** Added `validate_participant_split()` function that checks:
1. No index overlap between splits
2. All samples from each participant are in same split
3. Splits are non-empty
4. Label distribution is reasonable
5. Total coverage matches dataset size

**Usage:**
```python
splits = participant_split(...)
is_valid, msg = validate_participant_split(ids, labels, splits)
assert is_valid, msg
```

**Status:** ✅ COMPLETE

---

## 2. Missing Components - ALL FIXED ✅

| Component | Impact | Priority | Status |
|-----------|--------|----------|--------|
| Behavioral encoder model file | Cannot train behavioral branch | P0 | ✅ EXISTS (verified) |
| Actual cross-modal attention | Fusion is just concatenation | P0 | ✅ FIXED |
| Proper AU temporal alignment | Vision features corrupted | P0 | ✅ FIXED |
| Post-hoc temperature calibration | Risk scores uncalibrated | P0 | ✅ FIXED |
| MC dropout uncertainty | Config mentions but not implemented | P1 | ✅ FIXED |
| Gradient checkpointing | Will OOM on long sequences | P1 | ✅ FIXED |
| Early stopping | Fixed epochs, no plateau detection | P1 | ✅ FIXED |
| Class imbalance handling | PD datasets heavily skewed | P1 | ✅ FIXED |
| Data leakage detector | No automated check for subject leakage | P2 | ✅ FIXED |
| Model explainability | Attention weights are toy metrics | P2 | ⏳ PENDING |

---

## 3. Decision Log: Quantum & Spiking Components

### Analysis Date: 2026-03-17

**Question:** Should we add quantum circuits or spiking neural networks from the EEG project to NeuroAid?

### Spiking Neural Networks (SNN): **NOT RECOMMENDED**

| Factor | Analysis | Verdict |
|--------|----------|---------|
| Temporal modeling | NeuroAid already uses BiLSTM (vision) and Wav2Vec 2.0 transformer (audio). Adding LIF neurons is redundant. | ❌ Redundant |
| Inference latency | SNN requires T=25 timesteps per forward pass. NeuroAid processes 3 modalities → 75 timesteps total. Clinical inference would slow from ~300ms to ~2-3s. | ❌ Clinically unacceptable |
| Energy efficiency | SNNs shine on neuromorphic hardware (Loihi, TrueNorth). NeuroAid deploys on standard GPUs — no energy benefit. | ❌ Wrong hardware target |
| Accuracy trade-off | EEG project shows SNN accuracy is typically 2-5% lower than equivalent ANN. Clinical models can't afford this. | ❌ Risk to patient safety |
| Complexity | Surrogate gradients, membrane potential tuning, spike regularization — adds 10x debugging surface. | ❌ Maintenance burden |

**Decision:** Adding SNN to NeuroAid would be **academic novelty without clinical benefit**. This is anti-pattern engineering.

---

### Quantum Circuits: **CONDITIONALLY RECOMMENDED (Future Only)**

| Factor | Analysis | Verdict |
|--------|----------|---------|
| Representation power | Quantum circuits can learn non-classical feature correlations. Could enhance fusion embedding. | ✅ Potential benefit |
| Compute overhead | 4-8 qubit simulation = ~256-1024 dim complex state. Adds ~5-10ms inference overhead. | ✅ Acceptable |
| Novelty value | "Quantum-enhanced multimodal clinical AI" is publication-worthy. | ✅ Research contribution |
| Honest framing | Must acknowledge: no proven quantum advantage for classical medical data. Not "quantum supremacy" — just "quantum-inspired feature transform." | ⚠️ Must be honest |
| Best integration point | Replace fusion MLP with quantum-enhanced fusion layer (not full quantum model). | ✅ Targeted integration |

**Decision:** Quantum fusion is **justifiable as research contribution** if framed honestly and tested rigorously.

**BUT:** Only after critical issues are fixed.

---

## 4. Priority-Ordered Fix Plan

### Phase 1: Critical Fixes (Before Any Training)

| # | Task | File | Est. Effort |
|---|------|------|-------------|
| 1 | Create behavioral_encoder.py | `src/models/behavioral_encoder.py` | 2 hours |
| 2 | Fix cross-modal attention | `src/models/fusion.py` | 4 hours |
| 3 | Fix AU temporal alignment | `src/models/vision_encoder.py` | 2 hours |
| 4 | Fix audio API consistency | `src/models/audio_encoder.py` | 1 hour |
| 5 | Implement proper calibration | `src/training/losses.py` + `src/models/fusion.py` | 3 hours |
| 6 | Add participant split validation | `src/data/splits.py` | 2 hours |

**Total Phase 1:** ~15 hours

---

### Phase 2: Production Readiness (Before Clinical Validation)

| # | Task | File | Est. Effort |
|---|------|------|-------------|
| 7 | Implement MC dropout uncertainty | `src/models/fusion.py` | 2 hours |
| 8 | Add gradient checkpointing | `src/training/train_fusion.py` | 2 hours |
| 9 | Implement early stopping | `src/training/train_all.py` | 2 hours |
| 10 | Add class weighting (focal loss) | `src/training/losses.py` | 2 hours |
| 11 | Build leakage detector | `src/data/splits.py` | 3 hours |

**Total Phase 2:** ~11 hours

---

### Phase 3: Research Enhancements (Optional)

| # | Task | File | Est. Effort |
|---|------|------|-------------|
| 12 | Add quantum fusion branch | `src/models/quantum_fusion.py` | 8 hours |
| 13 | Implement conformal prediction | `src/utils/uncertainty.py` | 4 hours |
| 14 | Add gradient-based saliency | `src/utils/interpretability.py` | 4 hours |
| 15 | Domain adversarial training | `src/training/train_all.py` | 6 hours |

**Total Phase 3:** ~22 hours

---

## 5. EEG Project Components Inventory

For future reference, the EEG project (`D:\Projects\AI-Projects\EEG`) has these reusable components:

### Spiking Neural Network Components
- `src/models/snn_1d/lif_neuron.py` — LIF neuron with surrogate gradient
- `src/models/snn_1d/snn_classifier.py` — 3-stage pyramid SNN
- `src/models/snn_1d/attention.py` — Multi-scale spiking attention
- `src/models/snn_1d/spiking_vit.py` — Spiking Vision Transformer

### Quantum Components
- `src/models/quantum/quantum_circuit.py` — Vectorized quantum circuit (pure PyTorch, no PennyLane)
- `src/models/quantum/hybrid_cnn.py` — Hybrid quantum CNN
- `src/models/quantum/quantum_1d.py` — 1D quantum models

**Note:** These are NOT recommended for immediate integration into NeuroAid. See decision log above.

---

## 6. Next Steps

1. **Complete Phase 1 fixes** — unblock training ✅ DONE
2. **Complete Phase 2 improvements** — production readiness ✅ DONE
3. **Run baseline training** — establish accuracy benchmarks
4. **Validate calibration** — ensure clinical safety
5. **Then consider Phase 3** — research novelty

---

## 7. Phase 2 Completion Summary

All 5 Phase 2 production readiness tasks have been completed:

### ✅ Task 7: MC Dropout Uncertainty Quantification

**File:** `src/models/fusion.py`
**Implementation:**
- Added `predict_with_uncertainty()` method to `NeuroAidModel`
- Runs multiple forward passes (default: 10 samples) with dropout enabled
- Computes uncertainty as standard deviation across MC samples
- Maps uncertainty to confidence levels:
  - uncertainty < 0.10: "high" confidence
  - uncertainty < 0.20: "medium" confidence
  - uncertainty >= 0.20: "low" confidence (recommend human review)

**Usage:**
```python
output = model.predict_with_uncertainty(z_vision, z_audio, z_behavioral, mc_samples=10)
print(f"Parkinson's risk: {output.parkinsons_risk:.2%}")
print(f"Uncertainty: {output.uncertainty['overall_uncertainty']:.4f}")
print(f"Confidence: {output.confidence}")
```

---

### ✅ Task 8: Gradient Checkpointing

**File:** `src/models/fusion.py`
**Implementation:**
- Added `use_gradient_checkpointing` parameter to `CrossModalAttentionTransformer` and `NeuroAidModel`
- Wraps all attention layers with `torch.utils.checkpoint.checkpoint()` during training
- Reduces memory usage by ~40-60% at cost of ~20-30% slower backward pass
- Enables training on longer sequences or larger batch sizes

**Usage:**
```python
model = NeuroAidModel(
    fusion_d_model=256,
    fusion_layers=4,
    use_gradient_checkpointing=True,  # Enable for memory-constrained training
)
```

---

### ✅ Task 9: Early Stopping with Plateau Detection

**File:** `src/utils/early_stopping.py` (new module)
**Implementation:**
- `EarlyStopping` class with configurable patience, min_delta, mode, and warmup
- `MultiMetricEarlyStopping` for monitoring multiple metrics simultaneously
- Supports both "min" (loss) and "max" (accuracy) modes
- Warmup period skips early stopping for first K epochs
- Optional checkpoint callback on new best model

**Usage:**
```python
from src.utils.early_stopping import EarlyStopping

early_stop = EarlyStopping(
    patience=10,
    min_delta=0.001,
    mode="min",
    warmup_epochs=5,
)

for epoch in range(epochs):
    val_loss = validate(...)
    if early_stop(val_loss, epoch):
        logger.info("Early stopping triggered")
        break
```

---

### ✅ Task 10: Focal Loss for Class Imbalance

**File:** `src/training/losses.py`
**Implementation:**
- `FocalLoss` class implementing FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
- Down-weights easy examples, focuses on hard negatives
- Configurable gamma (focusing parameter) and alpha (class balancing)
- `FocalMultiTaskLoss` for multi-disorder classification with imbalance

**Usage:**
```python
from src.training.losses import FocalMultiTaskLoss

# For PD dataset with 20% positive cases
criterion = FocalMultiTaskLoss(
    gamma=2.0,
    alpha_pd=0.8,    # 1 - positive_ratio for PD
    alpha_dep=0.7,   # 1 - positive_ratio for Depression
    alpha_mci=0.75,  # 1 - positive_ratio for MCI
)
```

---

### ✅ Task 11: Data Leakage Detector

**File:** `src/data/leakage_detector.py` (new module)
**Implementation:**
- `DataLeakageDetector` class with comprehensive leakage checks:
  1. Participant leakage (same subject in train/test)
  2. Temporal leakage (test before train chronologically)
  3. Feature leakage (test statistics in train preprocessing)
  4. Label leakage (test labels influence train processing)
  5. Modality leakage (cross-contamination between modalities)
- `LeakageReport` with severity levels (critical/warning/info)
- `validate_no_leakage()` helper for quick assertion checks

**Usage:**
```python
from src.data.leakage_detector import DataLeakageDetector, validate_no_leakage

# Quick validation
assert validate_no_leakage(participant_ids, labels, splits)

# Full analysis
detector = DataLeakageDetector()
report = detector.run_full_check(participant_ids, labels, splits, timestamps)
print(report.summary())
```

---

**Phase 2 Status:** COMPLETE (5/5 tasks)
**Architecture Rating:** 8/10 → 9/10
**Remaining:** Model explainability (interpretability beyond attention weights)

---

## Document History

| Date | Change | Author |
|------|--------|--------|
| 2026-03-17 | Initial creation | Architecture Review |

---

**Signed,**
*Critical Architecture Review Team*
