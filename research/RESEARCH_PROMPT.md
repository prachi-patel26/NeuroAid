# Research Prompt: Lightweight Multimodal Clinical AI for Parkinson's & Depression Detection

---

## Context & Background

I am building **NeuroAid** — a multimodal clinical AI system for detecting:
1. **Parkinson's Disease (PD)** from speech, facial expressions, and cognitive markers
2. **Depression** from prosody, facial affect, and behavioral indicators
3. **Mild Cognitive Impairment (MCI)** from speech patterns, facial micro-expressions, and cognitive test performance

### Current Architecture

**Three modality encoders:**
- **Vision:** R2Plus1D-18 CNN + BiLSTM for temporal Action Unit (AU) sequences → 512-dim embedding
- **Audio:** Wav2Vec 2.0 (facebook/wav2vec2-base, 768-dim) + CNN spectral path (mel spectrograms) → 768-dim embedding
- **Behavioral:** 3-layer MLP (20→128→64→128) for cognitive test scores, digit span, reaction time → 128-dim embedding

**Fusion mechanism:**
- Cross-Modal Attention Transformer (CMAT): 4-layer transformer, d_model=256, 4 heads
- True cross-modal attention (vision↔audio, vision↔behavioral, audio↔behavioral)
- CLS token aggregation → 256-dim fusion embedding
- Modality dropout (p=0.15) during training for robustness

**Output head:**
- 3 independent sigmoid heads (multi-label, NOT mutually exclusive)
- Parkinson's risk, Depression risk, Cognitive impairment risk
- Temperature scaling for calibration (post-hoc on validation set)
- MC dropout for uncertainty quantification (10 samples, confidence levels)

**Training strategy:**
- Multi-task loss: BCE per disorder + triplet loss + calibration loss
- Focal loss option for class imbalance (gamma=2.0, alpha=1-positive_ratio)
- Participant-level splitting (no subject leakage)
- Gradient checkpointing for memory efficiency

**Production features:**
- Early stopping with plateau detection
- Data leakage detector (participant, temporal, feature, label, modality leakage)
- Uncertainty quantification → confidence levels (high/medium/low)

---

## Problem Statement

The current architecture is **research-grade but not production-optimized**. I need to make it:

1. **Lightweight** — deployable on edge devices (Jetson Nano, mobile GPUs, clinical tablets)
2. **Low-latency** — inference <500ms for real-time clinical screening
3. **Accurate** — maintain AUC ≥0.85 for all three disorders
4. **Calibrated** — ECE <0.05 for clinical risk communication
5. **Interpretable** — clinicians need to understand WHY a prediction was made
6. **Robust** — handle missing modalities gracefully (e.g., audio-only if camera fails)

---

## Research Questions

### 1. Model Compression & Efficiency

**Q1:** What compression techniques are most effective for multimodal clinical transformers?
- Knowledge distillation: Teacher (current 256-dim fusion) → Student (64-dim or 128-dim)?
- Pruning: Structured vs unstructured? Which layers are safe to prune?
- Quantization: INT8 quantization — what accuracy drop to expect?
- Low-rank adaptation (LoRA): Can we reduce fusion parameters by 10x?

**Q2:** Can we replace the fusion transformer with a more efficient mechanism?
- Linear attention (Performer, Linear Transformer) — same accuracy, O(n) complexity?
- Gating-only fusion (no attention) — is cross-modal attention overkill?
- Mixture of Experts (MoE) — sparse routing, only activate relevant experts per sample?

**Q3:** What is the optimal embedding dimension per modality?
- Current: Vision=512, Audio=768, Behavioral=128, Fusion=256
- Can we reduce to Vision=256, Audio=512, Fusion=128 without accuracy loss?
- What is the Pareto frontier of accuracy vs. model size?

---

### 2. Architecture Alternatives

**Q4:** Should we use a unified backbone instead of three separate encoders?
- Single AudioVison Transformer (AV-HuBERT style) for vision+audio?
- Benefits: Shared weights, better cross-modal grounding, smaller footprint
- Trade-offs: Loss of modality-specific specialization, harder to handle missing modalities

**Q5:** Are there more efficient encoders than our current choices?
- Vision: MobileNetV3 instead of R2Plus1D-18? VideoMAE tiny instead of CNN+BiLSTM?
- Audio: Wav2Vec 2.0 tiny / Distil-Wav2Vec instead of base? Whisper tiny?
- Behavioral: Is 3-layer MLP overkill? Can we use 2-layer or linear projection?

**Q6:** Should we consider task-specific heads vs. shared fusion?
- Current: Shared fusion → 3 independent heads
- Alternative: Modality-specific heads (vision→PD, audio→Depression, behavioral→MCI)?
- Hybrid: Early fusion for shared features, late fusion for task-specific?

---

### 3. Uncertainty & Calibration

**Q7:** Is MC dropout the right uncertainty method for clinical deployment?
- Alternatives: Deep Ensembles, SWA-Gaussian, Laplace approximation, conformal prediction
- Trade-offs: MC dropout (10x inference), Ensembles (10x params), Laplace (post-hoc, cheap)
- Which method gives best calibration (ECE) + uncertainty reliability (AUROC of uncertainty)?

**Q8:** How do we handle uncertainty communication to clinicians?
- Confidence intervals? Risk bands (low/medium/high)?
- When should the model defer to human review (uncertainty > threshold)?
- What uncertainty threshold is clinically safe (0.15? 0.20? 0.25?)?

**Q9:** Can we improve calibration without post-hoc temperature scaling?
- Calibration-aware training (explicit ECE loss during training)?
- Label smoothing, focal calibration, confidence regularization?
- Is temperature scaling sufficient or do we need deeper calibration?

---

### 4. Interpretability & Explainability

**Q10:** What explainability methods are clinically actionable?
- Attention weights (current) — are they trustworthy or just noise?
- Gradient-based saliency (Grad-CAM, Integrated Gradients) — which input features drove the prediction?
- Concept-based explanations (TCAV, Concept Bottleneck Models) — "model detected 0.3 intensity AU12 + 0.5 pitch variance"?
- Counterfactual explanations — "if speech pause duration was 200ms shorter, risk would drop from 0.75 to 0.45"?

**Q11:** How do we present explanations to clinicians?
- Heatmaps on face (which AUs fired)?
- Spectrogram highlights (which acoustic features)?
- Natural language summaries ("detected reduced facial expressiveness + monotone prosody")?
- What format fits clinical workflow (EHR integration, PDF report, dashboard)?

---

### 5. Domain Adaptation & Generalization

**Q12:** How do we handle domain shift across datasets?
- PD datasets: different recording devices, languages, demographics
- Depression datasets: different cultural expression norms, interview protocols
- Techniques: Domain adversarial training, CORAL, MCD, test-time adaptation?

**Q13:** Can we handle missing modalities at inference without retraining?
- Current: Modality dropout helps, but what if 2 modalities missing?
- Techniques: Modality-agnostic fusion, universal embeddings, cross-modal translation?
- Should we train modality-specific fallback models (audio-only, vision-only)?

**Q14:** How do we detect out-of-distribution (OOD) samples?
- Mahalanobis distance in embedding space?
- Energy-based OOD detection?
- When should the model say "I cannot assess this patient"?

---

### 6. Deployment & MLOps

**Q15:** What is the optimal deployment architecture?
- Edge-only (all inference on device)?
- Edge-cloud hybrid (feature extraction on edge, fusion in cloud)?
- Cloud-only (streaming audio/video to server)?
- Trade-offs: Latency, privacy, bandwidth, cost

**Q16:** How do we monitor model drift in production?
- Performance degradation over time?
- Population shift (new demographics, languages)?
- Sensor drift (new camera/mic hardware)?
- What metrics trigger retraining?

**Q17:** What is the regulatory pathway (FDA, CE marking)?
- Class II medical device?
- Required validation: multi-site trials, prospective studies?
- Documentation: model cards, datasheets for datasets, audit trails?

---

## Evaluation Criteria

For any proposed improvement/alternative, evaluate:

| Criterion | Target | Measurement |
|-----------|--------|-------------|
| **Accuracy** | AUC ≥0.85 all disorders | Test set AUC, sensitivity, specificity |
| **Calibration** | ECE <0.05 | Expected Calibration Error on validation |
| **Latency** | <500ms per sample | End-to-end inference time (preprocessing + model + postprocessing) |
| **Memory** | <500MB GPU RAM | Peak memory during inference |
| **Model Size** | <50MB on disk | Total parameters + optimizer state |
| **Uncertainty** | AUROC(uncertainty) ≥0.75 | Correlation between uncertainty and error |
| **Explainability** | Clinician trust score >4/5 | User study with clinicians |
| **Robustness** | <10% accuracy drop with 1 missing modality | Degradation test |

---

## Deliverables Expected

1. **Architecture recommendations** — specific model changes with empirical justification
2. **Compression strategy** — which technique(s) to apply, expected accuracy/size trade-offs
3. **Uncertainty method** — best calibration+uncertainty combo for clinical safety
4. **Explainability approach** — clinically actionable explanation format
5. **Deployment blueprint** — edge vs cloud, latency budgets, monitoring strategy
6. **Risk analysis** — what can go wrong, mitigation strategies

---

## Constraints & Non-Negotiables

1. **Clinical safety first** — no accuracy degradation >5% for efficiency gains
2. **Participant-level splitting** — no subject leakage in any evaluation
3. **Multi-label output** — comorbidities are common, cannot use softmax
4. **Modality flexibility** — must handle 1, 2, or 3 modalities at inference
5. **Calibration mandatory** — uncalibrated risk scores are clinically dangerous
6. **Interpretability required** — black-box models will not be trusted by clinicians

---

## Additional Context

**Datasets being considered:**
- Parkinson's: PC-GiT, mPower, Oxford Parkinson's Disease Detection Dataset
- Depression: AVEC (Audio/Visual Emotion Challenge), DAIC-WOZ, EATD
- MCI: DementiaBank Pitt, ADReSS, ADReSSo

**Current model size:** ~150MB (Wav2Vec 2.0: 95MB, R2Plus1D: 30MB, fusion+classifier: 25MB)

**Current inference time:** ~300ms on RTX 3080, ~800ms on Jetson Nano

**Target deployment:** Clinical tablets (Surface Pro), edge devices (Jetson), mobile (iOS/Android)

---

## Instructions for Gemini Research

1. **Search recent literature** (2023-2026) on efficient multimodal clinical AI
2. **Find empirical comparisons** of compression techniques for transformers
3. **Identify best practices** for uncertainty/calibration in medical ML
4. **Locate clinical AI deployment case studies** — what worked, what failed
5. **Benchmark alternative architectures** — report accuracy/size/latency trade-offs
6. **Prioritize actionable findings** — specific, implementable recommendations
7. **Flag regulatory considerations** — FDA/CE requirements for this use case
8. **Surface open-source implementations** — repos, libraries, code to reference

**Output format:** Structured findings with citations, empirical numbers, code links, and clear recommendations ranked by impact/effort.

---

**End of Research Prompt**
