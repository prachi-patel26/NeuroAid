# NeuroAid Benchmark Summary

Generated: `2026-04-05 11:40:32`

| Stage | Disease | Modality | Headline | Accuracy | Balanced Acc | F1 | AUC | ECE | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| audio_uci | Parkinson's | Audio (tabular) | Best validation accuracy: N/A | N/A | N/A | N/A | N/A | N/A | Warmup baseline over MDVP features. |
| audio_figshare_pd | Parkinson's | Audio | Test balanced accuracy: 75.0% | 75.0% | 75.0% | 80.0% | 82.8% | 19.6% | Selected model: svm_rbf_pca. |
| behavioral_ppmi | Parkinson's | Behavioral / clinical | Best validation accuracy: N/A | N/A | N/A | N/A | N/A | N/A | Strong clinical support branch. |
| vision_depvidmood | Depression | Vision | Test balanced accuracy: 59.7% | 63.9% | 59.7% | 32.2% | 62.3% | 28.0% | Threshold-tuned depression branch; still a hard-case result. |
| vision_fer2013 | Depression support | Vision pretraining | Best validation accuracy: 64.5% | N/A | N/A | N/A | N/A | N/A | Emotion-recognition support branch. |
| fusion_frozen | Multimodal feasibility | Fusion | Pipeline completion score: N/A | N/A | N/A | N/A | N/A | N/A | Engineering result only, not final efficacy claim. |
