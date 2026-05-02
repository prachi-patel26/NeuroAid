# NeuroAid Review Demo Guide

This guide is the fastest path to a review-ready NeuroAid demo.

## Goal

Ship a **showcaseable Streamlit interface** quickly using the current research artifacts, without waiting for more long training runs.

## Recommended Review Scope

For the near-term review, present NeuroAid as:

- a multimodal screening demo
- focused on **Parkinson's** and **Depression**
- explicitly a **research prototype**, not a diagnosis tool

## What To Demo

### Parkinson's

- trained audio benchmark from Figshare PD Voice
- audio-only inference flow through the trained Parkinson pipeline
- benchmark metrics surfaced in the dashboard

### Depression

- depression vision benchmark from DepVidMood
- clear warning that class imbalance remains an open issue
- FER-2013 transfer learning as supporting vision evidence

## Fastest Local Demo Run

```bash
pip install -r requirements-server.txt
streamlit run app.py
```

## Fastest Docker Demo Run

Build:

```bash
docker build -t neuroaid-demo .
```

Run:

```bash
docker run --rm -p 8501:8501 neuroaid-demo
```

Then open:

```text
http://localhost:8501
```

## Review Talking Points

Use this framing:

1. NeuroAid is an open-data multimodal screening platform.
2. It currently supports Parkinson's and Depression as the primary v1 tracks.
3. Parkinson's audio is the strongest validated branch so far.
4. Depression vision is integrated, benchmarked, and honestly reported, but still needs class-imbalance improvement.
5. The project already includes training orchestration, experiment reporting, artifact saving, and a deployable demo UI.

## What Not To Claim Yet

Do not claim:

- clinical diagnosis
- hospital readiness
- publication-ready depression performance
- production-grade multimodal fusion calibration

## Best Review Demo Flow

1. Open dashboard tab.
2. Show latest run downloads.
3. Show Parkinson audio benchmark card.
4. Show Depression vision benchmark and the warning about imbalance.
5. Go to audio tab and run the trained Parkinson audio pipeline on a sample.
6. Explain that the product is already demoable while the science is still being improved.

## Suggested Next Steps After Review

- improve depression class-imbalance handling
- add threshold tuning for the depression branch
- package the Streamlit app to a hosted demo target
- add CI checks for app startup and inference smoke tests
