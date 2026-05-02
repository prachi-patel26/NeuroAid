# NeuroAid Paper Asset Workflow

Run this from the repo root:

```powershell
python generate_paper_assets.py
```

It writes a full paper pack to:

```text
reports/paper/
```

## Generated Outputs

- benchmark tables in JSON, CSV, and Markdown
- manuscript starter with storyline and abstract skeleton
- SVG figures for:
  - system overview
  - data flow
  - branch scorecard
  - runtime profile
  - readiness matrix
  - Parkinson audio confusion matrix
  - Parkinson audio candidate comparison
  - Depression vision confusion matrix

## Recommended Use

1. Sync the latest metrics artifacts from the training machine.
2. Run `python generate_paper_assets.py`.
3. Start drafting from `reports/paper/manuscript_starter.md`.
4. Import the SVG figures directly into the paper or presentation deck.

## Current Storyline

- Parkinson's is the strongest validated track.
- Depression is the honest hard-case track.
- Frozen fusion is an engineering feasibility result.
- The contribution is the full open-data multimodal pipeline plus reproducible reporting and demoability.
