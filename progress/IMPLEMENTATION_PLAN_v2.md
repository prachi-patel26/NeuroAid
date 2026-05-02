# NeuroAid v2 — Improved Implementation Plan

**Created:** 2026-03-18
**Based on:** Full codebase analysis + 3 research reports + Architecture review
**Status:** PROPOSED — Awaiting Review

---

## Executive Summary

NeuroAid is a multimodal clinical AI system for screening Parkinson's Disease, Depression, and Mild Cognitive Impairment (MCI) from **facial video, voice audio, and behavioral digital biomarkers**. The system currently has a solid foundation (Phase 1 & 2 fixes complete, architecture rating 9/10) but requires significant improvements informed by three detailed research reports to become production-viable.

This plan synthesizes findings from all three research documents and the existing `ARCHITECTURE_ISSUES.md` into an actionable roadmap organized into **5 phases**.

---

## Current State Assessment

### ✅ What's Working
- Cross-modal attention transformer (CMAT) with true cross-attention ← Fixed
- Vision encoder (R2Plus1D-18 + BiLSTM) with correct AU temporal alignment
- Audio encoder (Wav2Vec 2.0 + CNN spectral + dynamic gating)
- Behavioral encoder (MLP + digit span attention)
- Post-hoc temperature scaling for calibration
- MC dropout uncertainty quantification
- Participant-level splitting with leakage detection
- Focal loss for class imbalance
- Early stopping with plateau detection
- Gradient checkpointing for memory efficiency
- Sequential multi-dataset training orchestrator (`train_all.py`)
- 10 open-access datasets registered in `DATASETS.md`

### ❌ Critical Issues Found During Analysis

| # | Issue | Severity | Location |
|---|-------|----------|----------|
| 1 | **Bug in `predict_with_uncertainty()`**: `idx` used before defined (L692 vs L700) | 🔴 Runtime crash | `src/models/fusion.py` |
| 2 | **Oversized embeddings** for a 3-class problem with small datasets (V=512, A=768, F=256) | 🟡 Overfitting risk | `params.yaml`, all encoders |
| 3 | **CMAT is 4 layers** — research says 2 layers with d_model=128 sufficient for 3 tokens | 🟡 Wasted FLOPs | `params.yaml`, `fusion.py` |
| 4 | **No conformal prediction** — MC dropout has no formal coverage guarantees | 🟡 Clinical trust | Not implemented |
| 5 | **No masked modality training** — current dropout (p=0.15) is per-sample, not per-modality at training level | 🟡 Missing modality robustness | `fusion.py` |
| 6 | **No domain adversarial training** — language/device shifts are the dominant deployment gap | 🟡 Generalization | Not implemented |
| 7 | **Behavioral MLP bottleneck** — architecture is `20→128→64→128` (unnecessary expand-contract-expand) | 🟢 Suboptimal | `behavioral_encoder.py` |
| 8 | **No concept bottleneck layer** — model interpretability is limited to attention weights | 🟡 Clinical trust | Not implemented |
| 9 | **No Mahalanobis OOD detection** — no way to flag out-of-distribution inputs | 🟡 Safety | Not implemented |
| 10 | **TemperatureScaler.fit() uses `@torch.no_grad()` but calls `loss.backward()`** — conflicting decorators | 🔴 Silent failure | `src/training/losses.py` L464 |

---

## Phase 1: Bug Fixes & Quick Wins (Est. ~4 hours)

> **Goal:** Fix runtime bugs and low-hanging fruit from research recommendations.

### 1.1 Fix `predict_with_uncertainty()` variable ordering bug
**File:** `src/models/fusion.py`

Line 692 uses `idx` which is only defined at line 700. Reorder to define `B` and `idx` before use.

```diff
-        overall_uncertainty_val = overall_uncertainty[idx].item() if B > 0 else 0.0
-        confidence_level = get_confidence_level(overall_uncertainty_val)
-
-        # Reset to eval mode
-        self.eval()
-
-        # Build output (batch size 1 case - take first element)
-        B = 1 if z_vision is not None else (1 if z_audio is not None else (1 if z_behavioral is not None else 0))
-        idx = 0 if B > 0 else 0
+        # Reset to eval mode
+        self.eval()
+
+        # Build output (batch size 1 case - take first element)
+        B = 1 if z_vision is not None else (1 if z_audio is not None else (1 if z_behavioral is not None else 0))
+        idx = 0 if B > 0 else 0
+
+        overall_uncertainty_val = overall_uncertainty[idx].item() if B > 0 else 0.0
+        confidence_level = get_confidence_level(overall_uncertainty_val)
```

### 1.2 Fix `TemperatureScaler.fit()` decorator conflict
**File:** `src/training/losses.py`

The `@torch.no_grad()` decorator on `fit()` prevents `loss.backward()` from computing gradients. Remove decorator and use context manager only where needed.

```diff
-    @torch.no_grad()
     def fit(self, logits, targets, lr=0.01, epochs=100):
```

### 1.3 Simplify Behavioral MLP — remove unnecessary bottleneck
**File:** `src/models/behavioral_encoder.py`

Research Report (1) recommends: *"The behavioral MLP (20→128→64→128) has an unnecessary bottleneck — a simpler 20→64→128 or even a linear projection to 64 dimensions will suffice."*

Change from `20→128→64→128` to `20→64→128`:
```diff
-            nn.Linear(input_dim, hidden_dim),        # 20 → 128
-            nn.BatchNorm1d(hidden_dim),
+            nn.Linear(input_dim, hidden_dim // 2),   # 20 → 64
+            nn.BatchNorm1d(hidden_dim // 2),
             ...
-            nn.Linear(hidden_dim, hidden_dim // 2),   # 128 → 64
-            nn.BatchNorm1d(hidden_dim // 2),
+            nn.Linear(hidden_dim // 2, output_dim),   # 64 → 128
+            nn.LayerNorm(output_dim),
```

### 1.4 Reduce CMAT to 2 layers, d_model=128
**File:** `params.yaml`

Research Report (1): *"Reduce CMAT to 2 layers with d_model=128. The gain from dropping from 4→2 layers is large (~50% FLOPs in fusion) with minimal accuracy loss on a 3-token sequence."*

```diff
 fusion:
-  d_model: 256
-  n_heads: 4
-  n_layers: 4
-  feedforward_dim: 512
+  d_model: 128
+  n_heads: 4
+  n_layers: 2
+  feedforward_dim: 256
```

> **Impact:** ~50% reduction in fusion FLOPs, ~2× faster fusion inference.

---

## Phase 2: Uncertainty & Clinical Safety (Est. ~8 hours)

> **Goal:** Replace heuristic MC Dropout with formal conformal prediction guarantees. Add OOD detection.

### 2.1 Add Inductive Conformal Prediction (ICP) layer
**New File:** `src/utils/conformal.py`

Research Report (1): *"Replace MC Dropout with Conformal Prediction (CP) — formal finite-sample guarantee, near-zero overhead."*

Implementation:
- `InductiveConformalPredictor` class
- Uses held-out calibration set (~20% of participants) to compute nonconformity scores
- At inference: outputs risk score + conformal prediction set + "defer to clinician" flag
- Library dependency: `mapie` or custom implementation using `torch`

Output changes:
```python
{
    "parkinsons_risk": 0.72,
    "parkinsons_conformal_set": ["PD", "Healthy"],  # Can't exclude PD at 90%
    "parkinsons_coverage": 0.90,
    "should_defer": False,  # True if prediction set > 1 at 90%
}
```

### 2.2 Add Mahalanobis-distance OOD detector
**New File:** `src/utils/ood_detector.py`

Research Report (1): *"Fit a multivariate Gaussian per class on the training set, flag samples where the Mahalanobis distance exceeds the 99th percentile."*

- Fits on fusion embeddings (128-dim after Phase 1 resize)
- Near-zero inference cost (one matrix multiply)
- Flags samples as `in_distribution` / `ood_warning` / `ood_critical`

### 2.3 Keep Temperature Scaling (complement, not replace)
Keep existing `TemperatureScaler` for point estimate calibration. Use it as the base, then wrap with conformal prediction for coverage guarantees.

**Practical pipeline:**
```
Raw logits → Temperature Scaling → Calibrated probs → Conformal Prediction → Final output
```

---

## Phase 3: Robustness & Generalization (Est. ~12 hours)

> **Goal:** Handle missing modalities systematically, add domain adversarial training.

### 3.1 Masked Multimodal Training (MMT)
**File:** `src/models/fusion.py` — modify `modality_dropout()`

Research Report (1): *"Masked Multimodal Training (MMT) — randomly zero entire modality embeddings with probabilities matching deployment: p(audio_missing)=0.1, p(vision_missing)=0.2, p(both_missing)=0.05."*

Current implementation already drops modalities, but with uniform probability. Change to:
- **Realistic deployment probabilities** (vision most likely to be missing)
- **Train unimodal fallback heads** in parallel with fusion head
- **Inference blending**: `final_score = α * fusion_score + (1-α) * best_unimodal_score`

New components:
```python
# In NeuroAidModel
self.unimodal_head_vision = OutputClassifier(input_dim=d_model)    # vision-only path
self.unimodal_head_audio = OutputClassifier(input_dim=d_model)     # audio-only path
self.unimodal_head_behavioral = OutputClassifier(input_dim=d_model) # behavioral-only path
```

### 3.2 Domain Adversarial Training (Gradient Reversal)
**New File:** `src/training/domain_adversarial.py`

Research Report (2): *"Domain adversarial training (gradient reversal layer on demographic features) has shown 5–8% AUC improvement on generalization."*

- Gradient reversal layer on audio encoder
- Adversarial head tries to predict recording device / language
- Feature encoder learns to produce device-invariant embeddings
- Configurable reversal weight λ (start small, anneal up)

### 3.3 Modality-specific fallback scores
**File:** `src/models/fusion.py`

Add graceful degradation:
```python
def forward_with_fallback(self, z_v=None, z_a=None, z_b=None):
    available = [z_v is not None, z_a is not None, z_b is not None]

    if all(available):
        return self.forward(z_v, z_a, z_b)  # Full fusion
    elif sum(available) >= 2:
        return self.forward(z_v, z_a, z_b)  # Partial fusion (zeros for missing)
    else:
        # Single modality: use unimodal head
        if z_v is not None: return self.unimodal_head_vision(self.projector.vision_proj(z_v))
        if z_a is not None: return self.unimodal_head_audio(self.projector.audio_proj(z_a))
        if z_b is not None: return self.unimodal_head_behavioral(self.projector.behavioral_proj(z_b))
```

---

## Phase 4: Interpretability & Clinical Trust (Est. ~10 hours)

> **Goal:** Add concept bottleneck layer and clinician-facing explanation generation.

### 4.1 Concept Bottleneck Layer
**New File:** `src/models/concept_bottleneck.py`

Research Report (1): *"Concept-level explanations have the highest clinical value. Add a Concept Bottleneck layer after each encoder — adds ~5% parameters."*

Concept layers:
- **Vision concepts:** masked_facies_score, brow_lowerer_intensity, cheek_raiser_variance, lip_corner_variance, blink_rate
- **Audio concepts:** prosody_flatness, speech_rate, pause_rate, jitter_score, voice_quality
- **Behavioral concepts:** reaction_slowness, typing_irregularity, memory_span_reduction

Each encoder → Concept predictor (Linear → Sigmoid) → Named concept scores → Fusion

**Clinical benefit:** Explanations like *"High PD risk: detected low facial expressiveness (AU12 variance < 0.3), monotone speech (F0 std < 15 Hz), and extended pauses (> 450ms)"*

### 4.2 Template-based Clinical Summaries
**New File:** `src/utils/explanations.py`

Research Report (1): *"No LLM needed; rule-based from top SHAP features."*

```python
def generate_explanation(output: NeuroAidOutput) -> str:
    """Generate clinician-readable explanation from concept scores."""
    # Template: "High {disorder} risk ({score:.0%}): detected {concept_1}, {concept_2}, and {concept_3}."
```

### 4.3 SHAP/Integrated Gradients for Behavioral Features
**New File:** `src/utils/interpretability.py`

- Captum-based Integrated Gradients on behavioral features
- Per-feature attribution: "digit span score contributed 0.34 to MCI prediction"
- Compatible with dashboard display

---

## Phase 5: Compression & Edge Deployment (Est. ~15 hours)

> **Goal:** Reduce model to <50MB, <500ms latency for edge deployment.

### 5.1 Knowledge Distillation Pipeline
Research Report (1): *"Knowledge distillation (256→128-dim fusion) — ~4× size reduction, <3% AUC drop"*

- Train full model (teacher) first
- Distill to student with `d_model=128`, reduced encoder dimensions
- Use KL-divergence on soft targets + hard labels

### 5.2 INT8 Post-Training Quantization
Research Report (2): *"INT8 quantization typically causes negligible accuracy loss. Expect <1% AUC drop."*

- ONNX export → TensorRT optimization
- Target hardware: Jetson Nano, clinical tablets
- Expected savings: ~4× size reduction, 2-3× latency improvement

### 5.3 Encoder Replacement Options (Future)

| Current | Replacement | Savings | Priority |
|---------|-------------|---------|----------|
| Wav2Vec 2.0 Base (95MB) | Distil-Whisper-small (~25MB) | ~70MB, 2× faster | P1 |
| R2Plus1D-18 (33M params) | VideoMAE-tiny (10M) or EfficientNet-B0+GRU (5M) | 3-6× | P2 |
| Full feature MLP | Linear projection to 64-dim | Marginal | P3 |

---

## Embedding Dimension Optimization

Based on Research Report (1): *"Vision=512, Audio=768, Fusion=256 is oversized for a 3-class multilabel problem with small clinical datasets."*

### Proposed New Dimensions

| Modality | Current | Proposed | Rationale |
|----------|---------|----------|-----------|
| Vision output | 512 | 256 | Halve — still expressive for AU dynamics |
| Audio output | 768 | 384 | Halve — Wav2Vec hidden size is overkill |
| Behavioral output | 128 | 64 | Simplify — 20 input features don't need 128-dim |
| Fusion d_model | 256 | 128 | Research: 2 layers @ 128 sufficient |
| Classifier hidden | [256, 128] | [128, 64] | Scale down proportionally |

> **When to apply:** After establishing Phase 1 baseline. Ablate one dimension at a time, validate AUC doesn't drop >5%.

---

## Priority-Ranked Action Plan

| Priority | Phase | Action | Impact | Effort |
|----------|-------|--------|--------|--------|
| 🔴 P0 | 1 | Fix `predict_with_uncertainty()` crash | Runtime correctness | 15 min |
| 🔴 P0 | 1 | Fix `TemperatureScaler.fit()` decorator | Calibration works | 15 min |
| 🔴 P1 | 1 | Reduce CMAT to 2 layers, d_model=128 | ~50% fusion FLOPs | 30 min |
| 🔴 P1 | 1 | Simplify behavioral MLP | Reduce overfitting | 30 min |
| 🔴 P1 | 2 | Add Conformal Prediction layer | Formal coverage guarantees | 4 hrs |
| 🟡 P2 | 2 | Add Mahalanobis OOD detector | Safety at near-zero cost | 2 hrs |
| 🟡 P2 | 3 | Implement masked modality training | <10% degradation with missing modality | 4 hrs |
| 🟡 P2 | 3 | Add unimodal fallback heads | Graceful degradation | 3 hrs |
| 🟡 P2 | 3 | Domain adversarial training | 5-8% AUC generalization improvement | 4 hrs |
| 🟡 P2 | 4 | Concept Bottleneck layer | Clinician-legible explanations | 6 hrs |
| 🟢 P3 | 4 | Template-based clinical summaries | Dashboard-ready explanations | 2 hrs |
| 🟢 P3 | 4 | SHAP/IG for behavioral features | Feature attribution | 2 hrs |
| 🟢 P3 | 5 | Embedding dimension reduction | ~2× model size reduction | 3 hrs |
| 🟢 P3 | 5 | INT8 quantization | ~4× size, 2× latency | 3 hrs |
| 🟢 P3 | 5 | Knowledge distillation pipeline | Final compression | 6 hrs |

---

## Verification Plan

### Automated Tests

1. **Phase 1 Bug Fixes:**
   ```bash
   python -c "
   import torch
   from src.models.fusion import NeuroAidModel
   model = NeuroAidModel(fusion_d_model=128, fusion_layers=2)
   out = model.predict_with_uncertainty(torch.randn(1, 512), torch.randn(1, 768), torch.randn(1, 128))
   print(f'PD: {out.parkinsons_risk:.4f}, Uncertainty: {out.uncertainty}')
   print('✅ predict_with_uncertainty works')
   "
   ```

2. **Phase 1 TemperatureScaler Fix:**
   ```bash
   python -c "
   import torch
   from src.training.losses import TemperatureScaler
   scaler = TemperatureScaler(num_classes=3)
   logits = torch.randn(50, 3)
   targets = torch.randint(0, 2, (50, 3)).float()
   ece = scaler.fit(logits, targets)
   print(f'ECE after fit: {ece:.4f}')
   print(f'Temperatures: {scaler.temperature.data}')
   print('✅ TemperatureScaler.fit() works with gradients')
   "
   ```

3. **Fusion dimension change:**
   ```bash
   python -c "
   import torch
   from src.models.fusion import NeuroAidModel
   model = NeuroAidModel(fusion_d_model=128, fusion_layers=2)
   preds = model(torch.randn(4, 512), torch.randn(4, 768), torch.randn(4, 128))
   print(f'Fusion embedding shape: {preds[\"fusion_embedding\"].shape}')
   assert preds['fusion_embedding'].shape == (4, 128), 'Wrong embedding dim!'
   print('✅ Reduced fusion model works')
   "
   ```

### Manual Verification
- **Run `train_all.py --dry-run`** to confirm no import/config errors after dimension changes
- **Run behavioral training on synthetic data** to confirm simplified MLP trains correctly
- **User: Verify the research synthesis** matches your understanding from the 3 reports

---

## Data Flow After All Phases

```
┌─────────────────────────────────────────────────────────────────┐
│                        RAW INPUTS                               │
│  Webcam video (5-10s)    Mic audio (30s)    Behavioral task     │
└────────┬─────────────────────┬────────────────────┬─────────────┘
         │                     │                    │
         ▼                     ▼                    ▼
┌────────────────┐  ┌─────────────────┐  ┌───────────────────────┐
│ VISION ENCODER │  │ AUDIO ENCODER   │  │ BEHAVIORAL ENCODER    │
│ R2Plus1D + AU  │  │ Wav2Vec + CNN   │  │ Simplified MLP        │
│ → 256-dim      │  │ → 384-dim       │  │ → 64-dim              │
└───────┬────────┘  └────────┬────────┘  └──────────┬────────────┘
        │                    │                       │
        ▼                    ▼                       ▼
┌────────────────────────────────────────────────────────────────┐
│               CONCEPT BOTTLENECK LAYER (Phase 4)               │
│  Vision → [masked_facies, brow_lower, cheek_raise, ...]       │
│  Audio  → [prosody_flat, speech_rate, pause_rate, ...]        │
│  Behavioral → [react_slow, type_irregular, memory_span, ...]  │
└───────────────────────────┬────────────────────────────────────┘
                            │
                            ▼
┌──────────────────────────────────────────┐
│   CROSS-MODAL ATTENTION TRANSFORMER     │
│   (2 layers, d_model=128, 4 heads)      │
│   + Masked Modality Training            │
│   + Unimodal Fallback Heads             │
└──────────────────┬───────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────┐
│          MULTI-LABEL CLASSIFIER          │
│   PD risk | Depression risk | MCI risk   │
└──────────────────┬───────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────┐
│          POST-HOC CALIBRATION            │
│  Temperature Scaling → Calibrated probs  │
│  Conformal Prediction → Coverage sets    │
│  Mahalanobis OOD → In/Out distribution   │
└──────────────────┬───────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────┐
│           CLINICAL OUTPUT                │
│  Risk scores + Confidence bands          │
│  Concept explanations (template-based)   │
│  Conformal sets (differential diagnosis) │
│  OOD flag (defer to clinician)           │
└──────────────────────────────────────────┘
```

---

## Key Insights from Research Synthesis

### Research Report 1 (Foundational)
- Edge deployment requires aggressive compression (target: <50MB, <500ms)
- VideoMAE and MobileNetV3 are viable lighter alternatives to R2Plus1D
- Ternary quantization (2-bit) is cutting edge but needs custom CUDA kernels
- Conformal prediction provides formal guarantees that MC Dropout cannot

### Research Report 2 (Actionable Recommendations)
- **#1 Priority:** Replace Wav2Vec 2.0 with Distil-Whisper-small (−70MB, 2× faster)
- **#1 Priority:** Add Inductive Conformal Prediction (formal coverage guarantees)
- **#1 Priority:** Implement full masked modality training
- Linear attention won't help (only 3 tokens — sequence length isn't the bottleneck)
- FiLM-style gating could replace cross-attention at lower cost

### Research Report 3 (Comprehensive)
- Knowledge distillation + pruning + INT8 quantization is the standard pipeline
- INT8 quantization: <0.1% accuracy degradation achieved (Jetfire)
- Deep Ensembles are gold standard for uncertainty but 5× cost
- Mixed low-rank + quantization compressed ViTs 8× with similar accuracy
- VATT-style unified backbone: test AFTER missing-modality handling is solved

### Cross-Report Consensus
1. **Conformal Prediction > MC Dropout** — all three reports agree
2. **Embedding reduction is safe** — halving dims expected to preserve most performance
3. **Edge-cloud hybrid** — feature extraction on edge, monitoring in cloud
4. **Concept explanations > attention weights** — clinicians need named clinical markers
5. **Missing modality robustness is non-negotiable** — expect <10% AUC drop target

---

## Risk Assessment

| Risk | Mitigation |
|------|------------|
| Dimension reduction hurts AUC | Ablate one at a time, keep >85% AUC threshold |
| Conformal prediction sets too large | Tune coverage level (90% → 85%), improve base model |
| Concept bottleneck reduces accuracy | Joint training (end-to-end), not sequential |
| INT8 quantization clips rare features | Use mixed precision (8-bit weights, 16-bit biases) |
| Domain adversarial destabilizes training | Start with low λ_adv (0.01), anneal up slowly |

---

## Files to Create / Modify

### New Files
| File | Purpose |
|------|---------|
| `src/utils/conformal.py` | Inductive Conformal Prediction |
| `src/utils/ood_detector.py` | Mahalanobis-distance OOD detection |
| `src/models/concept_bottleneck.py` | Concept Bottleneck Layer |
| `src/utils/explanations.py` | Template-based clinical summaries |
| `src/utils/interpretability.py` | SHAP/IG attribution |
| `src/training/domain_adversarial.py` | Gradient reversal layer |

### Modified Files
| File | Changes |
|------|---------|
| `src/models/fusion.py` | Fix `predict_with_uncertainty()` bug, add unimodal heads, update modality dropout |
| `src/models/behavioral_encoder.py` | Simplify MLP architecture |
| `src/training/losses.py` | Fix `TemperatureScaler.fit()` decorator |
| `params.yaml` | Reduce fusion d_model=128, n_layers=2 |

---

## Timeline Estimate

| Phase | Duration | Prerequisite | Milestone |
|-------|----------|-------------|-----------|
| Phase 1: Bug Fixes | ~4 hours | None | Clean baseline, no crashes |
| Phase 2: Uncertainty | ~8 hours | Phase 1 | Formal coverage guarantees |
| Phase 3: Robustness | ~12 hours | Phase 1 | <10% AUC drop with missing modality |
| Phase 4: Interpretability | ~10 hours | Phase 1, 2 | Concept-level clinical explanations |
| Phase 5: Compression | ~15 hours | Phase 1-3 trained | <50MB model, <500ms inference |

**Total estimated effort: ~49 hours**

---

*Document version: 2.0 | Based on: 3 Research Reports + Full Codebase Analysis + ARCHITECTURE_ISSUES.md*
