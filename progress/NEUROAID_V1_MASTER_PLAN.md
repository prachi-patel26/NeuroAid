# NeuroAid V1 Master Plan

**Created:** 2026-03-23  
**Status:** Active operating plan  
**Owner:** Project v1 direction for research, MLOps, and product execution

---

## V1 Decision

NeuroAid v1 is a **dual-disease multimodal screening platform** focused on:

1. **Parkinson's disease**
2. **Depression**

**MCI is deferred to future work.**

This is a deliberate scope decision, not a scientific retreat.

Why this scope:
- Parkinson's has the strongest open-data path across audio and behavioral signals.
- Depression gives the strongest multimodal product/demo story using audio + vision.
- MCI is still valuable, but the current open-data quality and alignment are weaker.
- Two diseases are enough to be ambitious, novel, paper-worthy, and hackathon-demoable.

---

## Product Positioning

NeuroAid v1 is **not** positioned as a diagnosis tool.

It is positioned as:

> A multimodal AI screening platform that estimates condition-specific risk from accessible, non-invasive signals and reports uncertainty-aware results.

Core product outputs:
- risk score
- confidence / uncertainty
- modality contribution
- missing-modality handling
- safe disclaimer for clinical follow-up

---

## V1 Disease Tracks

### Parkinson's Track
Primary modalities:
- voice / speech
- behavioral digital biomarkers

Current open-data backbone:
- UCI Parkinson's
- Figshare PD Voice
- Tappy
- neuroQWERTY MIT-CSXPD
- PPMI clinical data

### Depression Track
Primary modalities:
- facial video / expression
- speech

Current open-data backbone:
- DepVidMood
- FER-2013 for vision pretraining / transfer
- additional open depression audio/video datasets as available

---

## Execution Phases

## Phase 1: Lock Scope And Stabilize The Science

Goal:
- turn the current repo into a stable Parkinson's + Depression research platform

Success criteria:
- branch training completes reproducibly
- frozen fusion completes reproducibly
- splits are leakage-safe
- stage outcomes are honest (skip/fail/complete)

Immediate priorities:
1. fix weak Parkinson's audio performance on Figshare
2. keep Italian PD explicitly skipped until labeled data exists
3. keep fusion end-to-end and calibration marked as scaffolded until implemented
4. add better reporting for per-stage evaluation

## Phase 2: Research-Grade Benchmarking

Goal:
- make the project paper-worthy with rigorous experiments

Required outputs:
- unimodal baselines
- static fusion baseline
- adaptive fusion baseline
- missing-modality ablations
- calibration / uncertainty reporting
- final benchmark tables for Parkinson's and Depression

Paper-worthy contributions:
- open-data-only multimodal screening
- adaptive fusion under missing modalities
- clinically safer uncertainty-aware inference
- practical multimodal MLOps workflow

## Phase 3: MLOps Spine

Goal:
- make the system strong as an MLOps project, not just a model repo

Required capabilities:
- reproducible training pipeline
- model registry/versioned artifacts
- CI for lint/tests/smoke checks
- CD for deployment
- data validation and dataset manifests
- experiment tracking
- inference packaging

High-value MLOps deliverables:
- Dockerfiles
- GitHub Actions
- MLflow registry
- automated smoke tests for training/inference
- environment-specific deploy scripts

## Phase 4: Demo Product

Goal:
- produce a strong hackathon/demoable product

Decision:
- **web app first**
- mobile later if needed

Why web first:
- fastest to ship
- easiest to demo
- easiest to deploy
- easiest to connect to CI/CD
- easiest for multimodal upload workflows

Suggested product shape:
- user selects disease track
- uploads required/optional modalities
- backend runs condition-specific inference
- frontend shows risk, confidence, modality contribution, and disclaimer

## Phase 5: Publication Packaging

Goal:
- convert the system into a paper submission package

Required outputs:
- final architecture diagram
- method section
- ablation tables
- reproducibility appendix
- limitations section
- future work section including MCI

---

## Current Truths

These are important for honest decision-making:

- The pipeline is now structurally much healthier than before.
- The project is not yet clinically publishable based on final metrics alone.
- `audio_figshare_pd` is still weak and needs real improvement.
- `fusion_frozen` is the only implemented fusion training phase right now.
- `fusion_e2e` and `fusion_calibrate` remain scaffolded and should be treated as future implementation work.
- `italian_pd_voice` must remain skipped in supervised training unless a labeled release is obtained.

---

## Immediate Next Work

The next execution focus is:

1. improve Parkinson's audio performance
2. add stronger benchmark reporting
3. prepare real MLOps scaffolding

Concrete coding order:
1. audit and improve `audio_figshare_pd`
2. add stage-level metrics report generation
3. add deployment-oriented backend structure
4. add CI/CD and registry plumbing

### Phase 1A: Parkinson's Audio Remediation

Problem:
- `audio_figshare_pd` has been flatlining near chance when trained end-to-end.
- The dataset is too small for stable full fine-tuning of a large speech backbone.

Decision:
- use a **small-data protocol** for Figshare PD:
  - frozen WavLM-based embeddings
  - grouped participant-safe cross-validation
  - lightweight classifiers on top of frozen embeddings

Initial candidate models:
- logistic regression + scaling + PCA
- SVM (RBF) + scaling + PCA
- random forest + PCA

Why:
- this is a better fit for very small open clinical voice datasets
- it keeps the strong speech representation while reducing overfitting risk
- it gives us cleaner experiment artifacts for the paper

Outputs expected from this stage:
- saved encoder checkpoint for fusion compatibility
- saved classifier artifact
- saved metrics JSON for experiment tracking
- balanced-accuracy-first model selection

### Phase 1B: Depression Benchmark And Reporting Hardening

Problem:
- the depression path now runs end-to-end, but its reporting is not yet polished enough for paper/demo use
- headline accuracy alone is not sufficient because class imbalance and calibration matter
- the app/dashboard still emphasizes Parkinson's audio more than depression readiness

Decision:
- harden the depression track around honest evaluation and product-facing reporting before expanding model complexity

Immediate goals:
- add richer vision/depression reporting artifacts
- surface depression benchmark summaries in the app/dashboard
- make latest-run reporting downloadable and presentation-ready
- prepare a clean benchmark view for paper tables and hackathon demos

Success criteria:
- latest run reports are downloadable from the app
- depression benchmarks expose balanced accuracy, calibration, and key summary metrics
- the dashboard reflects real run outputs rather than stale placeholders

---

## Definition Of V1 Success

NeuroAid v1 is considered successful when all of the following are true:

- Parkinson's and Depression tracks both run end-to-end
- frozen fusion runs reliably
- metrics are reproducible and documented
- the repo has CI/CD and deployment flow
- a web demo is usable end-to-end
- the paper framing is supported by real experiments

---

## Out Of Scope For V1

- clinical diagnosis claims
- MCI as a first-class production task
- private/hard-to-access restricted datasets as core dependencies
- pretending scaffolded fusion phases are implemented

---

## Guiding Principle

**Build something honest, reproducible, and demoable first.**

The strongest version of this project is not the one with the largest scope.
It is the one that:
- works reliably
- tells a compelling research story
- demonstrates serious MLOps engineering
- can be shown confidently in a paper, class project, or hackathon
