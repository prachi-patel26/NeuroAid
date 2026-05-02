# NeuroAid Journal Paper Execution Plan

## Purpose

This document is the writing-time north star for NeuroAid. It answers:

- what the paper is really about
- what should and should not be claimed
- which results should anchor the narrative
- which figures and tables already exist
- what experiments remain optional vs critical

## Recommended Positioning

NeuroAid should be positioned as an:

**open-data multimodal screening framework for Parkinson's disease and Depression**

The paper should not be framed as:

- a finished clinical product
- a definitive multimodal SOTA paper
- a solved Depression screening system

The strongest framing is:

1. open-data only
2. multimodal by design
3. end-to-end from training to demo
4. honest evaluation under class imbalance
5. deployable and reproducible rather than purely academic

## Core Narrative

The system solves a practical gap:

- real screening signals are spread across voice, video, and behavioral data
- most pipelines are unimodal or are not demo/deployment friendly
- open-data multimodal work is fragmented and difficult to reproduce

NeuroAid responds to that by building:

- modality-specific branches
- a fusion path
- artifactized training
- inference pipelines
- benchmark reporting
- a local deployable demo
- a paper asset generator

## Primary Claims

These are safe claims for the current project state:

1. NeuroAid is a reproducible multimodal screening pipeline spanning audio, vision, behavioral, fusion, inference, CI/CD, and demo packaging.
2. The Parkinson's audio branch is currently the strongest validated disease track.
3. Depression vision remains challenging, and threshold-aware evaluation reveals why raw accuracy is insufficient under class imbalance.
4. The project contributes not just models, but a research-to-demo workflow.

## Current Result Hierarchy

### Tier 1: strongest evidence

- Parkinson's audio on Figshare PD Voice
- grouped CV candidate selection
- test balanced accuracy around 0.75
- inference integration is working

### Tier 2: strong support evidence

- Behavioral PPMI branch
- high validation accuracy
- useful as complementary Parkinson evidence

### Tier 3: methodological honesty evidence

- Depression vision on DepVidMood
- threshold-aware tuning improved the story from fake high accuracy to more honest minority-sensitive evaluation
- still not strong enough to claim publication-grade clinical performance

### Tier 4: engineering feasibility evidence

- Frozen fusion runs end-to-end
- local Streamlit demo works
- CI/CD workflows exist
- paper pack generation exists

## What To Emphasize In The Paper

Emphasize:

- open-data multimodal design
- reproducibility
- artifactized reporting
- threshold-aware evaluation
- deployment readiness
- Parkinson as primary success case

De-emphasize:

- raw Depression accuracy
- frozen fusion score as a scientific result
- any unimplemented or scaffolded phases

## Figure Plan

Use the generated SVGs in `reports/paper/` in roughly this order:

1. `figure_system_overview.svg`
2. `figure_data_flow.svg`
3. `figure_branch_scorecard.svg`
4. `figure_parkinsons_audio_candidates.svg`
5. `figure_parkinsons_audio_confusion.svg`
6. `figure_depression_vision_confusion.svg`
7. `figure_runtime_profile.svg`
8. `figure_readiness_matrix.svg`

## Table Plan

Main tables:

1. benchmark summary table from `reports/paper/benchmark_summary.md`
2. Parkinson audio candidate comparison from `audio_figshare_pd_metrics.json`
3. limitation and evidence matrix
4. infrastructure / MLOps table

## Suggested Paper Structure

### 1. Introduction

- motivate multimodal screening
- explain fragmentation of open-data pipelines
- explain need for deployable and reproducible systems

### 2. Related Work

- unimodal Parkinson voice work
- Depression vision / facial affect work
- multimodal clinical screening
- MLOps and reproducibility gaps in clinical AI

### 3. System Overview

- datasets
- modality branches
- fusion
- inference layer
- reporting and deployment stack

### 4. Methods

- participant-safe splits
- per-branch training
- grouped CV audio protocol
- threshold-aware evaluation
- metrics beyond raw accuracy

### 5. Results

- Parkinson main result
- PPMI support result
- Depression hard-case result
- engineering feasibility result

### 6. Discussion

- what worked
- why Depression remains hard
- why honest balanced-accuracy reporting matters
- why open-data multimodal systems are still valuable

### 7. Limitations

- class imbalance
- missing full artifact packs for some support branches
- fusion not yet publication-grade
- no external clinical validation

### 8. Conclusion

- summarize NeuroAid as a strong open-data baseline and research platform

## Optional But Valuable Follow-Ups

These are worth doing if time allows, but the paper does not need all of them before first draft:

- focal loss for Depression vision
- weighted sampler for Depression vision
- calibration plots
- per-sample artifact packs for more branches
- a real end-to-end fusion evaluation

## What The Writing Should Sound Like

The tone should be:

- ambitious
- technically grounded
- honest
- reproducible

Avoid:

- overclaiming clinical readiness
- pretending Depression is solved
- using the fusion score as the headline scientific result

## Repo Assets To Use During Writing

- `reports/paper/manuscript_starter.md`
- `reports/paper/benchmark_summary.md`
- `reports/paper/figure_manifest.json`
- `reports/paper/*.svg`
- `progress/NEUROAID_V1_MASTER_PLAN.md`
- `progress/NEUROAID_PAST_PRESENT_FUTURE_MASTER_STATUS.md`

## Final Recommendation

Write the paper around this thesis:

**NeuroAid is an open-data multimodal screening framework whose main novelty is not just model fusion, but the integration of heterogeneous clinical signals into a reproducible, deployable, and honestly evaluated research-to-demo system.**
