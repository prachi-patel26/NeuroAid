# NeuroAid Journal Paper Starter

Generated: `2026-04-05 11:40:32`

## Working Positioning

NeuroAid should be framed as an **open-data multimodal screening framework** that is strongest on Parkinson's disease and scientifically honest on Depression.

## Safe Claims

- Parkinson audio on Figshare PD Voice: balanced accuracy `75.0%`, F1 `80.0%`, AUC `82.8%`.
- Parkinson behavioral support on PPMI: best validation accuracy `N/A`.
- Depression vision on DepVidMood after threshold tuning: balanced accuracy `59.7%`, F1 `32.2%`, AUC `62.3%`.
- Frozen fusion is a feasibility and infrastructure result, not yet the final scientific flagship claim.

## Abstract Skeleton

We present NeuroAid, an open-data multimodal screening framework spanning audio, vision, behavioral, fusion, inference, experiment tracking, and demo deployment. The system unifies heterogeneous datasets under participant-aware splitting and artifactized reporting so that clinically meaningful metrics, rather than raw accuracy alone, drive evaluation. In the current release, the strongest branch is Parkinson's voice screening, where frozen WavLM embeddings plus a grouped classifier produce competitive performance on Figshare PD Voice. We also report threshold-aware visual screening on DepVidMood, highlighting the persistent challenge of class imbalance and the importance of balanced accuracy, F1, and calibration in depression screening. Together, these results position NeuroAid as a reproducible research-to-demo baseline for multimodal screening research.

## Figure Order

1. `figure_system_overview.svg`
2. `figure_data_flow.svg`
3. `figure_branch_scorecard.svg`
4. `figure_parkinsons_audio_candidates.svg`
5. `figure_parkinsons_audio_confusion.svg`
6. `figure_depression_vision_confusion.svg`
7. `figure_runtime_profile.svg`
8. `figure_readiness_matrix.svg`

## Parkinson Audio Candidate Comparison

- `logreg_pca`: grouped CV balanced accuracy `70.7%` (std `7.0%`)
- `svm_rbf_pca`: grouped CV balanced accuracy `78.6%` (std `7.3%`)
- `rf_pca`: grouped CV balanced accuracy `69.5%` (std `8.0%`)

## Limitations

- Depression vision remains a hard-case branch with modest balanced accuracy even after threshold tuning.
- Frozen fusion should be described as engineering-complete but scientifically immature.
- Some support branches still expose best validation metrics rather than full per-sample test artifact packs.

## Next Paper Experiments

- Add focal loss or weighted sampling for Depression vision and compare against the threshold-tuned baseline.
- Save full logits/probabilities for FER-2013 and behavioral branches so every table is test-based.
- Add calibration and operating-point analysis as a first-class section in the paper.
