from __future__ import annotations

import csv
import html
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAPER_DIR = ROOT / "reports" / "paper"
TRAINING_DIR = ROOT / "reports" / "training"
MODELS_DIR = ROOT / "models"


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def write_json(path: Path, payload: dict) -> None:
    write_text(path, json.dumps(payload, indent=2))


def pct(value: float | None, digits: int = 1) -> str:
    return "N/A" if value is None else f"{value * 100:.{digits}f}%"


def svg_doc(width: int, height: int, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">'
        f'<rect width="{width}" height="{height}" fill="#08111f"/>{body}</svg>'
    )


def svg_text(x: float, y: float, text: str, size: int = 16, weight: str = "400", fill: str = "#e5eef9") -> str:
    return (
        f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}" '
        f'font-family="Inter,Segoe UI,Arial" font-weight="{weight}">{html.escape(text)}</text>'
    )


def svg_rect(x: float, y: float, w: float, h: float, fill: str, stroke: str = "#2a3d55", r: int = 14) -> str:
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>'


def wrap(text: str, width: int) -> list[str]:
    words = text.split()
    lines, current = [], []
    length = 0
    for word in words:
        add = len(word) if not current else len(word) + 1
        if current and length + add > width:
            lines.append(" ".join(current))
            current, length = [word], len(word)
        else:
            current.append(word)
            length += add
    if current:
        lines.append(" ".join(current))
    return lines


def load_artifacts() -> tuple[dict | None, dict | None, dict | None]:
    latest = read_json(TRAINING_DIR / "latest_run.json")
    audio = read_json(MODELS_DIR / "audio_encoder" / "figshare_pd_artifacts" / "audio_figshare_pd_metrics.json")
    dep = read_json(MODELS_DIR / "vision_encoder" / "depvidmood_artifacts" / "vision_depvidmood_metrics.json")
    return latest, audio, dep


def build_records(latest: dict | None, audio: dict | None, dep: dict | None) -> list[dict]:
    results = (latest or {}).get("results", {})

    def elapsed(stage: str) -> float | None:
        return results.get(stage, {}).get("elapsed_seconds")

    rows = [
        {
            "stage": "audio_uci",
            "disease": "Parkinson's",
            "modality": "Audio (tabular)",
            "dataset": "UCI Parkinson's",
            "headline_metric": "Best validation accuracy",
            "headline_value": results.get("audio_uci", {}).get("result"),
            "accuracy": None,
            "balanced_accuracy": None,
            "f1": None,
            "auc_roc": None,
            "ece": None,
            "threshold": None,
            "runtime_seconds": elapsed("audio_uci"),
            "evidence_level": "validation_metric",
            "note": "Warmup baseline over MDVP features.",
        },
        {
            "stage": "behavioral_ppmi",
            "disease": "Parkinson's",
            "modality": "Behavioral / clinical",
            "dataset": "PPMI",
            "headline_metric": "Best validation accuracy",
            "headline_value": results.get("behavioral_ppmi", {}).get("result"),
            "accuracy": None,
            "balanced_accuracy": None,
            "f1": None,
            "auc_roc": None,
            "ece": None,
            "threshold": None,
            "runtime_seconds": elapsed("behavioral_ppmi"),
            "evidence_level": "validation_metric",
            "note": "Strong clinical support branch.",
        },
        {
            "stage": "vision_fer2013",
            "disease": "Depression support",
            "modality": "Vision pretraining",
            "dataset": "FER-2013",
            "headline_metric": "Best validation accuracy",
            "headline_value": results.get("vision_fer2013", {}).get("result"),
            "accuracy": None,
            "balanced_accuracy": None,
            "f1": None,
            "auc_roc": None,
            "ece": None,
            "threshold": None,
            "runtime_seconds": elapsed("vision_fer2013"),
            "evidence_level": "validation_metric",
            "note": "Emotion-recognition support branch.",
        },
        {
            "stage": "fusion_frozen",
            "disease": "Multimodal feasibility",
            "modality": "Fusion",
            "dataset": "Frozen multimodal checkpoint",
            "headline_metric": "Pipeline completion score",
            "headline_value": results.get("fusion_frozen", {}).get("result"),
            "accuracy": None,
            "balanced_accuracy": None,
            "f1": None,
            "auc_roc": None,
            "ece": None,
            "threshold": None,
            "runtime_seconds": elapsed("fusion_frozen"),
            "evidence_level": "feasibility_only",
            "note": "Engineering result only, not final efficacy claim.",
        },
    ]

    if audio:
        test = audio.get("test_metrics", {})
        rows.insert(
            1,
            {
                "stage": "audio_figshare_pd",
                "disease": "Parkinson's",
                "modality": "Audio",
                "dataset": "Figshare PD Voice",
                "headline_metric": "Test balanced accuracy",
                "headline_value": test.get("balanced_accuracy"),
                "accuracy": test.get("accuracy"),
                "balanced_accuracy": test.get("balanced_accuracy"),
                "f1": test.get("f1"),
                "auc_roc": test.get("auc_roc"),
                "ece": test.get("ece"),
                "threshold": test.get("threshold"),
                "runtime_seconds": elapsed("audio_figshare_pd"),
                "evidence_level": "test_metric",
                "note": f"Selected model: {audio.get('selected_model', 'unknown')}.",
            },
        )

    if dep:
        test = dep.get("test_metrics", {})
        rows.insert(
            3,
            {
                "stage": "vision_depvidmood",
                "disease": "Depression",
                "modality": "Vision",
                "dataset": "DepVidMood",
                "headline_metric": "Test balanced accuracy",
                "headline_value": test.get("balanced_accuracy"),
                "accuracy": test.get("accuracy"),
                "balanced_accuracy": test.get("balanced_accuracy"),
                "f1": test.get("f1"),
                "auc_roc": test.get("auc_roc"),
                "ece": test.get("ece"),
                "threshold": test.get("threshold") or dep.get("best_threshold"),
                "runtime_seconds": elapsed("vision_depvidmood"),
                "evidence_level": "test_metric",
                "note": "Threshold-tuned depression branch; still a hard-case result.",
            },
        )

    return rows


def write_benchmark_tables(rows: list[dict]) -> None:
    write_json(PAPER_DIR / "benchmark_summary.json", {"generated_at": now(), "records": rows})
    with (PAPER_DIR / "benchmark_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# NeuroAid Benchmark Summary",
        "",
        f"Generated: `{now()}`",
        "",
        "| Stage | Disease | Modality | Headline | Accuracy | Balanced Acc | F1 | AUC | ECE | Note |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['stage']} | {row['disease']} | {row['modality']} | "
            f"{row['headline_metric']}: {pct(row['headline_value'])} | {pct(row['accuracy'])} | "
            f"{pct(row['balanced_accuracy'])} | {pct(row['f1'])} | {pct(row['auc_roc'])} | "
            f"{pct(row['ece'])} | {row['note']} |"
        )
    write_text(PAPER_DIR / "benchmark_summary.md", "\n".join(lines) + "\n")


def write_system_overview() -> None:
    body = svg_text(40, 48, "NeuroAid System Overview", 28, "700")
    boxes = [
        (40, 90, 220, 120, "#11253d", "Open Datasets", ["Voice", "Video", "Behavioral", "Clinical tables"]),
        (330, 90, 240, 120, "#17304d", "Modality Pipelines", ["Audio encoder", "Vision encoder", "Behavioral encoder"]),
        (640, 90, 250, 120, "#1d3655", "Fusion + Inference", ["Frozen fusion", "Risk scores", "Confidence signals"]),
        (200, 280, 240, 140, "#133226", "Research Outputs", ["Benchmarks", "Metrics JSON", "Paper asset pack"]),
        (520, 280, 240, 140, "#3a2416", "Product Outputs", ["Streamlit demo", "CI/CD scaffold", "Deployment workflow"]),
    ]
    for x, y, w, h, fill, title, lines in boxes:
        body += svg_rect(x, y, w, h, fill)
        body += svg_text(x + 18, y + 40, title, 22, "700")
        for idx, line in enumerate(lines):
            body += svg_text(x + 18, y + 74 + idx * 24, line, 16)
    body += '<defs><marker id="a" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#7dd3fc"/></marker></defs>'
    body += '<line x1="260" y1="150" x2="330" y2="150" stroke="#7dd3fc" stroke-width="3" marker-end="url(#a)"/>'
    body += '<line x1="570" y1="150" x2="640" y2="150" stroke="#7dd3fc" stroke-width="3" marker-end="url(#a)"/>'
    body += '<line x1="450" y1="210" x2="320" y2="280" stroke="#7dd3fc" stroke-width="3" marker-end="url(#a)"/>'
    body += '<line x1="700" y1="210" x2="700" y2="280" stroke="#7dd3fc" stroke-width="3" marker-end="url(#a)"/>'
    write_text(PAPER_DIR / "figure_system_overview.svg", svg_doc(940, 470, body))


def write_data_flow() -> None:
    steps = [
        ("Raw files", "Audio, video, behavioral, clinical"),
        ("Dataset loaders", "Label parsing and participant-safe splits"),
        ("Training", "Threshold-aware evaluation and checkpoints"),
        ("Artifacts", "Metrics JSON, reports, and classifiers"),
        ("Paper pack", "Figures, tables, and manuscript starter"),
    ]
    body = svg_text(40, 48, "NeuroAid Data Flow", 28, "700")
    body += '<defs><marker id="a" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#a78bfa"/></marker></defs>'
    x = 40
    for idx, (title, desc) in enumerate(steps):
        body += svg_rect(x, 110, 170, 170, "#1b2236")
        body += svg_text(x + 18, 150, title, 20, "700")
        for line_idx, line in enumerate(wrap(desc, 22)):
            body += svg_text(x + 18, 185 + line_idx * 22, line, 14)
        if idx < len(steps) - 1:
            body += f'<line x1="{x + 170}" y1="195" x2="{x + 215}" y2="195" stroke="#a78bfa" stroke-width="3" marker-end="url(#a)"/>'
        x += 215
    write_text(PAPER_DIR / "figure_data_flow.svg", svg_doc(1120, 340, body))


def write_scorecard(rows: list[dict]) -> None:
    body = svg_text(40, 48, "Current Branch Scorecard", 28, "700")
    body += svg_rect(40, 80, 980, 50, "#122235", "#25405d", 12)
    headers = ["Stage", "Disease", "Headline", "Bal Acc", "F1", "AUC", "ECE", "Evidence"]
    xs = [60, 230, 380, 610, 720, 800, 880, 950]
    for x, header in zip(xs, headers):
        body += svg_text(x, 112, header, 15, "700")
    y = 145
    for idx, row in enumerate(rows):
        body += svg_rect(40, y, 980, 56, "#0d1829" if idx % 2 == 0 else "#101e32", "#22364f", 10)
        vals = [
            row["stage"],
            row["disease"],
            f"{row['headline_metric']}: {pct(row['headline_value'])}",
            pct(row["balanced_accuracy"]),
            pct(row["f1"]),
            pct(row["auc_roc"]),
            pct(row["ece"]),
            row["evidence_level"],
        ]
        for x, value in zip(xs, vals):
            body += svg_text(x, y + 34, value, 14)
        y += 68
    write_text(PAPER_DIR / "figure_branch_scorecard.svg", svg_doc(1060, max(320, y + 30), body))


def write_runtime_profile(latest: dict | None) -> None:
    if not latest:
        return
    stages = []
    for stage, payload in latest.get("results", {}).items():
        elapsed = payload.get("elapsed_seconds")
        if elapsed and "skipped" not in payload:
            stages.append((stage, elapsed))
    if not stages:
        return
    stages.sort(key=lambda item: item[1], reverse=True)
    stages = stages[:8]
    max_elapsed = max(elapsed for _, elapsed in stages)
    body = svg_text(40, 48, "Training Runtime Profile", 28, "700")
    y = 100
    for stage, elapsed in stages:
        body += svg_text(50, y + 22, stage, 16, "600")
        body += svg_rect(280, y, 550, 28, "#122235", "#22364f", 10)
        width = 520 * (elapsed / max_elapsed)
        body += f'<rect x="280" y="{y}" width="{width}" height="28" rx="10" fill="#60a5fa"/>'
        body += svg_text(850, y + 22, human_duration(elapsed), 15, "600")
        y += 54
    write_text(PAPER_DIR / "figure_runtime_profile.svg", svg_doc(980, max(260, y + 20), body))


def human_duration(seconds: float | None) -> str:
    if seconds is None:
        return "N/A"
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def write_confusion(name: str, title: str, matrix: list[list[int]], classes: tuple[str, str]) -> None:
    total = max(sum(sum(row) for row in matrix), 1)
    body = svg_text(40, 48, title, 28, "700")
    body += svg_text(195, 92, "Predicted", 16, "600", "#cbd5e1")
    body += svg_text(62, 222, "Actual", 16, "600", "#cbd5e1")
    body += svg_text(200, 118, classes[0], 16, "600")
    body += svg_text(350, 118, classes[1], 16, "600")
    body += svg_text(90, 185, classes[0], 16, "600")
    body += svg_text(90, 335, classes[1], 16, "600")
    colors = [["#163d2e", "#5f1f1f"], ["#5f1f1f", "#163d2e"]]
    for r in range(2):
        for c in range(2):
            x = 180 + c * 150
            y = 140 + r * 150
            value = matrix[r][c]
            share = value / total
            body += svg_rect(x, y, 130, 130, colors[r][c], r=18)
            body += svg_text(x + 40, y + 65, str(value), 28, "700")
            body += svg_text(x + 36, y + 92, pct(share), 14, "500", "#cbd5e1")
    write_text(PAPER_DIR / name, svg_doc(520, 440, body))


def write_audio_candidates(audio: dict | None) -> None:
    if not audio:
        return
    candidates = audio.get("candidate_results", [])
    if not candidates:
        return
    max_val = max(item.get("mean_balanced_acc", 0.0) for item in candidates) or 1.0
    colors = ["#38bdf8", "#22c55e", "#f59e0b", "#ef4444"]
    body = svg_text(40, 48, "Parkinson Audio Candidate Comparison", 28, "700")
    y = 110
    for idx, item in enumerate(candidates):
        name = item.get("name", f"candidate_{idx}")
        mean = item.get("mean_balanced_acc", 0.0)
        std = item.get("std_balanced_acc", 0.0)
        width = 480 * (mean / max_val)
        body += svg_text(50, y + 24, name, 18, "600")
        body += svg_rect(250, y, 500, 34, "#122235", "#22364f", 10)
        body += f'<rect x="250" y="{y}" width="{width}" height="34" rx="10" fill="{colors[idx % len(colors)]}"/>'
        body += svg_text(770, y + 24, f"{pct(mean)} ± {pct(std)}", 16, "600")
        y += 68
    write_text(PAPER_DIR / "figure_parkinsons_audio_candidates.svg", svg_doc(920, 360, body))


def write_readiness_matrix() -> None:
    rows = [
        ("Parkinson audio", "Strongest branch", "Test balanced acc 75.0%", "Primary paper result"),
        ("Depression vision", "Still difficult", "Threshold-tuned bal acc around 52.0%", "Honest hard-case baseline"),
        ("Behavioral PPMI", "Promising support branch", "Validation acc 94.1%", "Complementary Parkinson result"),
        ("Frozen fusion", "Engineering-ready", "Clean pipeline artifact", "Feasibility only"),
    ]
    body = svg_text(40, 48, "Research Readiness Matrix", 28, "700")
    body += svg_rect(40, 90, 900, 50, "#122235", "#25405d", 12)
    headers, xs = ["Track", "Current state", "Evidence", "Recommendation"], [60, 230, 500, 720]
    for x, header in zip(xs, headers):
        body += svg_text(x, 122, header, 15, "700")
    y = 155
    for idx, row in enumerate(rows):
        body += svg_rect(40, y, 900, 68, "#0d1829" if idx % 2 == 0 else "#101e32", "#22364f", 10)
        for x, value in zip(xs, row):
            for line_idx, line in enumerate(wrap(value, 28 if x < 500 else 34)):
                body += svg_text(x, y + 26 + line_idx * 18, line, 14)
        y += 80
    write_text(PAPER_DIR / "figure_readiness_matrix.svg", svg_doc(980, y + 20, body))


def write_manifest(audio: dict | None, dep: dict | None) -> None:
    figures = [
        {"file": "figure_system_overview.svg", "caption": "End-to-end NeuroAid system overview."},
        {"file": "figure_data_flow.svg", "caption": "Data flow from raw datasets to checkpoints and paper assets."},
        {"file": "figure_branch_scorecard.svg", "caption": "Current branch-by-branch scorecard."},
        {"file": "figure_runtime_profile.svg", "caption": "Runtime profile of the slowest current stages."},
        {"file": "figure_readiness_matrix.svg", "caption": "Research readiness matrix across disease tracks."},
    ]
    if audio and audio.get("test_metrics", {}).get("confusion_matrix"):
        figures.append({"file": "figure_parkinsons_audio_confusion.svg", "caption": "Parkinson audio confusion matrix."})
        figures.append({"file": "figure_parkinsons_audio_candidates.svg", "caption": "Candidate comparison for Parkinson audio."})
    if dep and dep.get("test_metrics", {}).get("confusion_matrix"):
        figures.append({"file": "figure_depression_vision_confusion.svg", "caption": "Depression vision confusion matrix."})
    write_json(PAPER_DIR / "figure_manifest.json", {"generated_at": now(), "figures": figures})


def write_manuscript(rows: list[dict], audio: dict | None, dep: dict | None) -> None:
    lookup = {row["stage"]: row for row in rows}
    pd_audio = lookup.get("audio_figshare_pd", {})
    dep_v = lookup.get("vision_depvidmood", {})
    ppmi = lookup.get("behavioral_ppmi", {})
    candidate_lines = []
    for item in (audio or {}).get("candidate_results", []):
        candidate_lines.append(
            f"- `{item.get('name')}`: grouped CV balanced accuracy `{pct(item.get('mean_balanced_acc'))}` "
            f"(std `{pct(item.get('std_balanced_acc'))}`)"
        )
    lines = [
        "# NeuroAid Journal Paper Starter",
        "",
        f"Generated: `{now()}`",
        "",
        "## Working Positioning",
        "",
        "NeuroAid should be framed as an **open-data multimodal screening framework** that is strongest on Parkinson's disease and scientifically honest on Depression.",
        "",
        "## Safe Claims",
        "",
        f"- Parkinson audio on Figshare PD Voice: balanced accuracy `{pct(pd_audio.get('balanced_accuracy'))}`, F1 `{pct(pd_audio.get('f1'))}`, AUC `{pct(pd_audio.get('auc_roc'))}`.",
        f"- Parkinson behavioral support on PPMI: best validation accuracy `{pct(ppmi.get('headline_value'))}`.",
        f"- Depression vision on DepVidMood after threshold tuning: balanced accuracy `{pct(dep_v.get('balanced_accuracy'))}`, F1 `{pct(dep_v.get('f1'))}`, AUC `{pct(dep_v.get('auc_roc'))}`.",
        "- Frozen fusion is a feasibility and infrastructure result, not yet the final scientific flagship claim.",
        "",
        "## Abstract Skeleton",
        "",
        "We present NeuroAid, an open-data multimodal screening framework spanning audio, vision, behavioral, fusion, inference, experiment tracking, and demo deployment. The system unifies heterogeneous datasets under participant-aware splitting and artifactized reporting so that clinically meaningful metrics, rather than raw accuracy alone, drive evaluation. In the current release, the strongest branch is Parkinson's voice screening, where frozen WavLM embeddings plus a grouped classifier produce competitive performance on Figshare PD Voice. We also report threshold-aware visual screening on DepVidMood, highlighting the persistent challenge of class imbalance and the importance of balanced accuracy, F1, and calibration in depression screening. Together, these results position NeuroAid as a reproducible research-to-demo baseline for multimodal screening research.",
        "",
        "## Figure Order",
        "",
        "1. `figure_system_overview.svg`",
        "2. `figure_data_flow.svg`",
        "3. `figure_branch_scorecard.svg`",
        "4. `figure_parkinsons_audio_candidates.svg`",
        "5. `figure_parkinsons_audio_confusion.svg`",
        "6. `figure_depression_vision_confusion.svg`",
        "7. `figure_runtime_profile.svg`",
        "8. `figure_readiness_matrix.svg`",
        "",
        "## Parkinson Audio Candidate Comparison",
        "",
    ]
    lines.extend(candidate_lines or ["- No candidate comparison available in the current audio artifact set."])
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- Depression vision remains a hard-case branch with modest balanced accuracy even after threshold tuning.",
            "- Frozen fusion should be described as engineering-complete but scientifically immature.",
            "- Some support branches still expose best validation metrics rather than full per-sample test artifact packs.",
            "",
            "## Next Paper Experiments",
            "",
            "- Add focal loss or weighted sampling for Depression vision and compare against the threshold-tuned baseline.",
            "- Save full logits/probabilities for FER-2013 and behavioral branches so every table is test-based.",
            "- Add calibration and operating-point analysis as a first-class section in the paper.",
        ]
    )
    write_text(PAPER_DIR / "manuscript_starter.md", "\n".join(lines) + "\n")


def write_readme(rows: list[dict]) -> None:
    lines = [
        "# NeuroAid Paper Asset Pack",
        "",
        f"Generated: `{now()}`",
        "",
        "Run `python generate_paper_assets.py` whenever you sync fresh metrics from the training machine.",
        "",
        "## Contents",
        "",
        "- `benchmark_summary.*`",
        "- `manuscript_starter.md`",
        "- `figure_manifest.json`",
        "- `figure_*.svg`",
        "",
        "## Headline Snapshot",
        "",
    ]
    for row in rows:
        lines.append(f"- `{row['stage']}`: {row['headline_metric']} = `{pct(row['headline_value'])}`")
    write_text(PAPER_DIR / "README.md", "\n".join(lines) + "\n")


def main() -> None:
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    latest, audio, dep = load_artifacts()
    rows = build_records(latest, audio, dep)
    if not rows:
        raise SystemExit("No usable artifacts found.")
    write_benchmark_tables(rows)
    write_system_overview()
    write_data_flow()
    write_scorecard(rows)
    write_runtime_profile(latest)
    write_readiness_matrix()
    if audio and audio.get("test_metrics", {}).get("confusion_matrix"):
        write_confusion(
            "figure_parkinsons_audio_confusion.svg",
            "Parkinson Audio Confusion Matrix",
            audio["test_metrics"]["confusion_matrix"],
            ("Control", "PD"),
        )
        write_audio_candidates(audio)
    if dep and dep.get("test_metrics", {}).get("confusion_matrix"):
        write_confusion(
            "figure_depression_vision_confusion.svg",
            "Depression Vision Confusion Matrix",
            dep["test_metrics"]["confusion_matrix"],
            ("Control", "Depression"),
        )
    write_manifest(audio, dep)
    write_manuscript(rows, audio, dep)
    write_readme(rows)
    print(f"Paper assets generated in: {PAPER_DIR}")


if __name__ == "__main__":
    main()
