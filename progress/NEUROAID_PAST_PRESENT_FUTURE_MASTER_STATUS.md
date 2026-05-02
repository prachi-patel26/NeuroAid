# NeuroAid: Past, Present, and Future

**Created:** 2026-03-27  
**Status:** Active master reference  
**Purpose:** Single source of truth for what NeuroAid was, what it is now, what has been fixed, what remains weak, and what the project will become next.

---

## 1. Executive Summary

NeuroAid is a **research-stage multimodal AI screening platform** for neurological and mental-health related risk estimation from accessible, non-invasive signals.

Its current v1 scope is:

1. **Parkinson's disease**
2. **Depression**

Its deferred future-work scope is:

1. **Mild cognitive impairment (MCI)** / cognitive decline

The project combines:

- **audio**
- **vision**
- **behavioral / clinical digital biomarkers**
- **multimodal fusion**

The goal is not just to build a model, but to build a full system that can support:

- research experiments
- benchmark reporting
- an MLOps story
- a review-ready demo
- eventual deployment
- future publication

---

## 2. Project Vision

NeuroAid is intended to become:

> An open-data multimodal AI screening platform that estimates condition-specific risk from accessible real-world signals and presents uncertainty-aware results in a safe, interpretable, demoable workflow.

This means the project sits at the intersection of:

- **multimodal machine learning**
- **clinical AI / screening**
- **open-data benchmarking**
- **MLOps and reproducibility**
- **product prototyping**

Important positioning:

- NeuroAid is **not** a diagnosis tool.
- NeuroAid is a **screening / risk estimation system**.
- NeuroAid is a **research prototype with deployment scaffolding**, not a hospital-ready system.

---

## 3. Original Scope vs Current Scope

### Original ambition

The broader ambition included:

- Parkinson's disease
- Depression
- MCI / cognitive impairment

This was scientifically exciting, but too broad for the current data quality, compute budget, and review timeline.

### Current v1 scope decision

The project was intentionally narrowed to:

- **Parkinson's**
- **Depression**

### Why this scope was chosen

- Parkinson's has the strongest currently usable open-data path through **audio** and **behavioral** signals.
- Depression provides the strongest **multimodal demo/product story** through **vision** and potentially audio.
- MCI remains valuable but is currently weaker in terms of open, aligned, reliable data and product readiness.

### Current scope policy

- Parkinson's and Depression are **active v1 tracks**
- MCI is **future work**
- Some code, UI labels, and architecture references may still mention MCI because it remains part of the long-term research direction

---

## 4. Core Architecture

NeuroAid is organized as a modular multimodal system:

```text
Raw data
  -> dataset loaders
  -> participant-safe splitting
  -> modality-specific training
  -> checkpoint saving
  -> modality inference pipelines
  -> multimodal fusion
  -> app / reporting / deployment layer
```

### Main modality branches

#### Audio branch

Used primarily for Parkinson's, and potentially later for depression speech.

Current important components:

- foundation speech model path
- spectral / CNN path
- tabular acoustic path
- small-data classifier path for Figshare PD

#### Vision branch

Used primarily for depression-related facial or video signals.

Current important components:

- frame-level vision encoder
- vision transfer from FER-2013
- DepVidMood training path

#### Behavioral branch

Used mainly for Parkinson's-supporting digital biomarkers and clinical/tabular signals.

Current important components:

- MLP behavioral encoder
- Tappy / neuroQWERTY-style signals
- PPMI clinical branch

#### Fusion branch

Consumes modality embeddings and produces combined risk estimates.

Current important note:

- **frozen fusion** is the implemented working phase
- **end-to-end fusion** and **calibration** remain scaffolded, not completed

---

## 5. Data Philosophy

One of the most important design principles in NeuroAid is:

### Participant-safe splitting

The project avoids naive train/test leakage by preferring participant-level splitting where possible.

This matters because clinical and behavioral ML often looks artificially strong when the same person leaks into both train and test splits.

### Current data stance

The project strongly prefers:

- open datasets
- reproducible splits
- explicit skip/fail behavior instead of silent misuse

This led to several important fixes, especially around mislabeled or unlabeled datasets.

---

## 6. Major Historical Problems We Identified

Over the course of debugging and stabilization, several important problems were discovered.

### 6.1 Italian PD Voice labeling was invalid

The Hugging Face parquet export for `italian_pd_voice` only exposed:

- audio bytes
- hashed path-like values

It did **not** expose recoverable PD/control labels.

#### Consequence

The old pipeline could silently treat this as a valid supervised stage and produce misleadingly perfect or meaningless results.

#### Fix

- `ItalianPDVoiceDataset` now explicitly raises an unlabeled-dataset error
- the orchestrator now **skips** this stage intentionally

This was a major scientific correctness fix.

---

### 6.2 Figshare Parkinson audio was stuck at chance

The original end-to-end approach on the small Figshare PD dataset repeatedly hovered around:

- ~`0.50` validation/test performance

#### Root cause

The dataset is too small and unstable for naive full end-to-end fine-tuning of a large speech model.

#### Fix

A new **small-data protocol** was implemented:

- frozen speech embeddings
- participant-safe grouped evaluation
- lightweight classifier selection

Candidate models:

- logistic regression + PCA
- SVM RBF + PCA
- random forest + PCA

#### Result

The best selected model became:

- `svm_rbf_pca`

And performance improved to approximately:

- **CV balanced accuracy:** `0.7857 +/- 0.0734`
- **test balanced accuracy:** `0.75`

This is one of the strongest concrete research improvements made so far.

---

### 6.3 The old Figshare gain initially did not reach inference

Even after training improved, that improvement lived only inside a saved artifact and not in actual demo inference.

#### Fix

The saved classifier artifact was integrated into the audio inference pipeline.

Now:

- Parkinson audio inference can use the saved classifier artifact
- audio-only inference can produce a real Parkinson risk score
- the trained classifier type and benchmark metadata are exposed in inference output

This converted a training gain into a real product/demo gain.

---

### 6.4 Audio inference initially failed because of NaNs

During inference, some extracted embeddings contained NaNs.

This broke:

- PCA
- SVM
- classifier prediction

#### Fix

NaN-safe sanitization was added:

- during training embedding extraction
- during inference embedding generation

Result:

- Parkinson audio inference now runs end-to-end on real WAV files

---

### 6.5 Behavioral inference checkpoint dimensions were mismatched

The behavioral inference path originally assumed old feature dimensions.

That caused checkpoint-loading failures such as:

- feature dimension mismatch
- incorrect input assumptions

#### Fix

Behavioral inference now:

- infers dimensions from the saved checkpoint
- reconstructs the behavioral model correctly
- handles modern checkpoint shapes safely

---

### 6.6 Fusion training had multiple structural failures

The fusion branch originally suffered from several issues:

- misleading “completed” statuses during failures
- checkpoint dimension mismatches
- W&B subprocess logging crashes
- scaffold phases looking more complete than they really were

#### Fixes made

- frozen fusion now loads behavioral checkpoint dimensions more safely
- W&B-related subprocess crashes were removed
- failures are now surfaced honestly
- `fusion_e2e` and `fusion_calibrate` are intentionally skipped as scaffolds

Current truth:

- **frozen fusion works**
- **e2e/calibration are not yet implemented**

---

### 6.7 DepVidMood initially looked stronger than it really was

The depression vision path initially showed high raw accuracy but poor balanced behavior.

Later reporting made this visible:

- balanced accuracy around chance
- extremely weak minority-class performance
- F1 near zero

#### Important lesson

Raw accuracy alone is misleading on imbalanced clinical-style data.

#### Fixes made

- richer depression metrics reporting
- artifact saving for depression benchmark results
- dashboard warnings in the app
- confusion matrix surfacing
- class-weighted loss
- balanced-accuracy-aware checkpoint selection

#### Current truth

The depression vision branch is:

- integrated
- benchmarked
- honestly reported

But it is **not yet scientifically strong enough** to be claimed as a reliable depression model.

---

## 7. What Has Been Built So Far

This section summarizes the current delivered state of the project.

### 7.1 Training orchestration

The repository now has a working branch-wise orchestrator for:

- audio
- vision
- behavioral
- fusion

Capabilities include:

- branch filtering
- progress tracking
- skip/fail handling
- checkpoint chaining
- report writing

### 7.2 Reporting artifacts

The training system now saves machine-readable and human-readable outputs such as:

- latest run JSON
- latest run Markdown
- modality-specific metrics JSON

This is important for:

- review demos
- research writeups
- future experiment tracking
- MLOps workflows

### 7.3 Streamlit demo application

The app currently supports:

- risk-style interface
- Parkinson audio inference
- manual acoustic feature input
- clinical/behavioral score-based screening demo
- fusion demo area
- training dashboard
- downloadable latest-run reports
- benchmark visibility
- review snapshot cards
- one-click bundled Parkinson demo sample

### 7.4 Deployment scaffolding

The repo now includes:

- Dockerfile
- Streamlit config
- review demo deployment guide
- launch scripts

### 7.5 CI/CD

The repo now includes real GitHub Actions workflows:

#### CI

- dependency install
- compile checks
- smoke imports
- demo container build validation

#### CD

- demo container build and publish flow
- review-demo bundle artifact creation

This is a strong MLOps milestone for the review.

---

## 8. Current Results Snapshot

### Strongest current branch

#### Parkinson audio

This is currently the strongest and most demo-ready branch.

Representative current state:

- Figshare PD benchmark improved to around `0.75` balanced accuracy on held-out testing
- trained classifier integrated into inference
- real audio-only scoring works

### Stable supporting branch

#### Behavioral / PPMI

The behavioral/clinical branch is operational and stable, though its scientific interpretation depends on the exact task framing.

### Operational but scientifically weak branch

#### Depression vision

The vision branch for depression is integrated, benchmarked, and visible in the app, but remains weak in terms of class-balanced discrimination.

### Working but not fully mature

#### Fusion

Frozen fusion runs and completes, but:

- the scientific meaning of its current top-line result should be interpreted cautiously
- e2e and calibration are not yet complete

---

## 9. Current Strengths

NeuroAid is already strong in several ways.

### Engineering strengths

- multimodal modular architecture
- explicit branch separation
- saved artifacts
- inference pipelines
- review-ready app
- CI/CD workflows
- deployment scaffolding

### Research strengths

- open-data focus
- participant-safe split awareness
- strong Parkinson audio recovery
- honest reporting of weak branches
- plausible paper angle around multimodal screening + open data + missing modalities

### Product strengths

- live interface exists
- review/demo flow is now cleaner
- bundled sample behavior reduces live-demo friction

---

## 10. Current Weaknesses

This section is critical for honest self-understanding.

### 10.1 Depression model quality

The depression vision branch still has a major weakness:

- high nominal accuracy
- weak class-balanced performance
- weak F1

This is currently the main scientific gap in the depression track.

### 10.2 Fusion scientific maturity

Fusion runs, but:

- frozen fusion is the only real phase
- e2e and calibration are incomplete
- evaluation needs to be made more publication-grade

### 10.3 Deployment maturity

The app is good for review/demo, but the final production-ready deployment shape is not complete.

### 10.4 Documentation consistency

Some older docs and labels still mention:

- MCI as if it were fully active
- older architecture assumptions
- outdated training statuses

This is manageable, but should continue to be cleaned over time.

---

## 11. Review-Ready State

For the upcoming review, the project should be presented as:

> A review-ready multimodal screening research system with a working demo, real artifact reporting, and implemented CI/CD scaffolding.

### What is good to demo

1. Dashboard tab
2. Latest run downloads
3. Parkinson audio benchmark
4. Depression benchmark with explicit warning
5. Parkinson audio inference using bundled sample
6. CI/CD workflows in the repo

### What is good to say

- “The strongest branch currently is Parkinson's audio.”
- “Depression is integrated and benchmarked, but still scientifically weaker.”
- “We chose honesty over inflated claims.”
- “We implemented the system, reporting, and deployment foundation in parallel with the science.”

### What not to claim

- clinical diagnosis
- hospital readiness
- final depression performance
- completed end-to-end fusion science

---

## 12. Present Execution Mode

Right now the project has intentionally shifted from:

- endless long training iterations

toward:

- review readiness
- demo polish
- artifact clarity
- CI/CD
- local usability

This is the correct choice given the deadline and the current marginal return on additional long training runs.

---

## 13. Future Roadmap

### Near-term after review

1. improve depression class imbalance handling further
2. add threshold tuning for depression vision
3. add calibration views and threshold selection to the app
4. make benchmark tables cleaner for paper drafting
5. continue cleaning repository/documentation consistency

### Mid-term

1. implement stronger fusion evaluation
2. implement true calibration pipeline
3. implement end-to-end fusion training
4. package the app for hosted demo deployment
5. add MLflow / registry improvements

### Long-term

1. expand paper-grade benchmarking
2. add missing-modality ablations
3. revisit MCI as future work
4. convert the demo into a more production-grade service split if needed

---

## 14. Recommended Operating Principles Going Forward

To keep the project healthy, the following principles should guide the next work:

### Principle 1: Honest metrics over pretty metrics

Balanced accuracy, calibration, and confusion behavior matter more than headline accuracy on imbalanced data.

### Principle 2: Product polish should not outpace scientific honesty

The demo should look good, but the app should continue to present limitations clearly.

### Principle 3: Parkinson's is the anchor branch

Parkinson's is currently the best branch for:

- demo stability
- benchmark strength
- research storytelling

### Principle 4: Depression remains active, but experimental

The depression track should remain part of v1, but should be presented as a benchmark-under-improvement rather than a solved branch.

### Principle 5: MLOps is part of the contribution

For this project, the system engineering work is not secondary. It is part of the value:

- orchestrated training
- saved artifacts
- report generation
- CI/CD
- deployment scaffold

---

## 15. Final Current Assessment

NeuroAid is now in a significantly better state than it was at the start of this stabilization effort.

### Before

- mislabeled or unlabeled data could silently poison results
- weak branches looked stronger than they were
- fusion had structural failures
- reporting was thin
- inference and training gains were disconnected
- deployment/demo readiness was incomplete

### Now

- structurally stable training pipeline
- honest skip/fail behavior
- stronger Parkinson audio branch
- inference wired to trained artifacts
- depression branch honestly benchmarked
- dashboard and reports improved
- local demo working
- CI/CD added
- deployment scaffold added
- review flow significantly clearer

### Final truth right now

NeuroAid is:

- **review-ready**
- **demo-ready**
- **research-promising**
- **not yet clinically mature**
- **not yet fully publication-ready on all branches**

That is a strong and honest place to be.

---

## 16. Short One-Line Description

If a very short description is needed, use:

> NeuroAid is a multimodal open-data AI screening platform for Parkinson's and Depression that combines audio, vision, behavioral signals, benchmark reporting, and MLOps/deployment scaffolding into a review-ready research system.

