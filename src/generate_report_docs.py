"""Generate academic report artifacts (ER diagram, SQL outputs, benchmark tables, 300-DPI figures)."""

import json
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from db.database import get_session
from db.models import ModelRun
from db.queries import PREBUILT_QUERIES, get_table_counts, run_readonly_sql
from src.config import DOCS_DIR, DOMAINS, FIGURES_DIR, MODELS_DIR

ER_DIAGRAM_MERMAID = """```mermaid
erDiagram
    audio_samples ||--o| audio_features : "1:1 has extracted"
    audio_samples ||--o{ predictions : "1:N evaluated on"
    model_runs ||--o{ predictions : "1:N produces"

    audio_samples {
        int id PK
        string domain
        string source_dataset
        string file_path
        string filename
        string label
        string split
        string group_split
        float duration_sec
        int sample_rate
        text metadata_json
        datetime created_at
    }

    audio_features {
        int id PK
        int sample_id FK
        float mfcc_1_mean_to_20
        float mfcc_1_std_to_20
        float delta_mfcc_1_mean_to_20
        float delta2_mfcc_1_mean_to_20
        float chroma_1_mean_to_12
        float spectral_contrast_1_mean_to_7
        float pitch_f0_stats_4
        float zcr_centroid_bw_rolloff_rms_8
        string mel_spec_path
        datetime extracted_at
    }

    model_runs {
        int id PK
        string domain
        string split_strategy
        string model_name
        string feature_type
        text hyperparams_json
        int train_size
        int val_size
        int test_size
        float accuracy
        float precision_macro
        float recall_macro
        float f1_macro
        float roc_auc
        text confusion_matrix_json
        text class_labels_json
        text classification_report_json
        text roc_curves_json
        text history_json
        float training_time_sec
        string artifact_path
        datetime trained_at
    }

    predictions {
        int id PK
        string domain
        int sample_id FK
        string input_filename
        int model_run_id FK
        string true_label
        string predicted_label
        float confidence
        text probabilities_json
        string inference_source
        datetime predicted_at
    }
```"""


def _df_to_markdown(df) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)]
    return "\n".join([header, sep] + rows)


def _get_latest_runs(domain: str, split_strategy: str) -> List[ModelRun]:
    with get_session() as session:
        runs = (
            session.query(ModelRun)
            .filter(ModelRun.domain == domain, ModelRun.split_strategy == split_strategy)
            .order_by(ModelRun.id.desc())
            .all()
        )
    seen = set()
    out: List[ModelRun] = []
    for r in runs:
        if r.model_name not in seen:
            seen.add(r.model_name)
            out.append(r)
    return sorted(out, key=lambda x: x.model_name)


def generate_figures() -> List[Path]:
    """Generate publication-ready 300-DPI Matplotlib PNG figures into docs/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    # 1. Benchmark Comparison (Stratified across both domains)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    fig.patch.set_facecolor("#FFFFFF")
    legend_handles = [
        Patch(facecolor="#1D4ED8", label="Best: Accuracy (%)"),
        Patch(facecolor="#0F766E", label="Best: Macro F1 (%)"),
        Patch(facecolor="#15803D", label="Best: ROC-AUC (%)"),
        Patch(facecolor="#94A3B8", label="Other Models"),
    ]
    for ax, domain in zip(axes, ["machine_fault", "speech_emotion"]):
        runs = _get_latest_runs(domain, "stratified")
        if not runs:
            continue
        names = [r.model_name for r in runs]
        accs = [r.accuracy * 100 for r in runs]
        f1s = [r.f1_macro * 100 for r in runs]
        aucs = [r.roc_auc * 100 for r in runs]
        best_idx = int(np.argmax(f1s))
        best_accent = "#1D4ED8" if domain == "machine_fault" else "#0F766E"
        band_tint = "#EFF6FF" if domain == "machine_fault" else "#F0FDFA"

        ax.set_facecolor("#FFFFFF")
        ax.axvspan(best_idx - 0.44, best_idx + 0.44, color=band_tint, zorder=0)

        x = np.arange(len(names))
        w = 0.25
        acc_colors = ["#1D4ED8" if i == best_idx else "#CBD5E1" for i in range(len(names))]
        f1_colors = ["#0F766E" if i == best_idx else "#94A3B8" for i in range(len(names))]
        auc_colors = ["#15803D" if i == best_idx else "#64748B" for i in range(len(names))]

        ax.bar(x - w, accs, w, color=acc_colors, zorder=3)
        ax.bar(x, f1s, w, color=f1_colors, zorder=3)
        ax.bar(x + w, aucs, w, color=auc_colors, zorder=3)

        for dx, val, col in [
            (-w, accs[best_idx], "#1D4ED8"),
            (0.0, f1s[best_idx], "#0F766E"),
            (w, aucs[best_idx], "#15803D"),
        ]:
            ax.text(
                best_idx + dx,
                val + 1.4,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
                color=col,
                zorder=4,
            )

        top_y = max(accs[best_idx], f1s[best_idx], aucs[best_idx])
        ax.text(
            best_idx,
            top_y + 7.0,
            "BEST",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=best_accent,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=best_accent, linewidth=1.0),
            zorder=5,
        )

        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=10)
        for tick_idx, tick_lbl in enumerate(ax.get_xticklabels()):
            if tick_idx == best_idx:
                tick_lbl.set_fontweight("bold")
                tick_lbl.set_color(best_accent)
            else:
                tick_lbl.set_color("#44403C")
        ax.set_ylim(0, 114)
        ax.set_ylabel("Score (%)", color="#44403C", fontsize=9.5)
        ax.set_title(DOMAINS[domain]["display_name"], fontweight="bold", color="#141413", fontsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#D6D3CD")
        ax.spines["bottom"].set_color("#D6D3CD")
        ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=1)
        ax.legend(
            handles=legend_handles,
            loc="lower right",
            fontsize=8,
            frameon=True,
            facecolor="#FFFFFF",
            edgecolor="#E4E2DC",
            framealpha=0.96,
        )
    fig.suptitle("Supervised Model Benchmark Comparison (Stratified Held-Out Test Split)", fontsize=13, fontweight="bold", color="#141413")
    plt.tight_layout()
    p1 = FIGURES_DIR / "benchmark_comparison.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    saved.append(p1)

    # 2 & 3. ROC Curves per domain
    for domain in ["machine_fault", "speech_emotion"]:
        runs = _get_latest_runs(domain, "stratified")
        if domain == "machine_fault":
            runs = runs + _get_latest_runs(domain, "unsupervised_normal_only")
        if not runs:
            continue
        fig, ax = plt.subplots(figsize=(7.5, 6))
        for r in runs:
            if not r.roc_curves_json:
                continue
            curves = json.loads(r.roc_curves_json)
            if domain == "machine_fault" and "anomaly" in curves:
                c = curves["anomaly"]
                lbl = f"{r.model_name} ({'Unsup.' if 'unsupervised' in r.split_strategy else 'Sup.'}, AUC={c['auc']:.3f})"
                ax.plot(c["fpr"], c["tpr"], linewidth=2, label=lbl)
            else:
                # Macro-average interpolated ROC curve across all 8 emotion classes
                mean_fpr = np.linspace(0, 1, 100)
                tprs = [np.interp(mean_fpr, c["fpr"], c["tpr"]) for c in curves.values()]
                mean_tpr = np.mean(tprs, axis=0)
                ax.plot(mean_fpr, mean_tpr, linewidth=2, label=f"{r.model_name} (Macro AUC={r.roc_auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Baseline")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curves — {DOMAINS[domain]['display_name']}")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.35)
        plt.tight_layout()
        p_roc = FIGURES_DIR / f"roc_curves_{domain}.png"
        fig.savefig(p_roc, dpi=300)
        plt.close(fig)
        saved.append(p_roc)

    # 4. ResNet18 2D-CNN Learning Curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, domain in zip(axes, ["machine_fault", "speech_emotion"]):
        runs = [r for r in _get_latest_runs(domain, "stratified") if r.model_name == "2D-CNN" and r.history_json]
        if not runs:
            continue
        hist = json.loads(runs[0].history_json)
        epochs = hist["epoch"]
        ax.plot(epochs, hist["train_loss"], label="Train Loss", marker="o", markersize=3)
        ax.plot(epochs, hist["val_loss"], label="Val Loss", marker="s", markersize=3)
        ax2 = ax.twinx()
        ax2.plot(epochs, [v * 100 for v in hist["val_f1"]], color="#10b981", linestyle="--", label="Val Macro F1 (%)")
        ax.set_title(f"ResNet18 Learning Curve — {DOMAINS[domain]['short_name']}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-Entropy Loss")
        ax2.set_ylabel("Val Macro F1 (%)")
        ax.grid(alpha=0.3)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8)
    plt.tight_layout()
    p_lc = FIGURES_DIR / "cnn_learning_curves.png"
    fig.savefig(p_lc, dpi=300)
    plt.close(fig)
    saved.append(p_lc)

    # 5. Global SHAP Top-15 Features
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, domain in zip(axes, ["machine_fault", "speech_emotion"]):
        shap_path = MODELS_DIR / domain / "shap_summary.json"
        if not shap_path.exists():
            continue
        summary = json.loads(shap_path.read_text(encoding="utf-8"))
        top15 = summary["top_features"][:15][::-1]
        ax.barh([x["feature"] for x in top15], [x["mean_abs_shap"] for x in top15], color="#0284c7")
        ax.set_title(f"Global SHAP Top 15 — {DOMAINS[domain]['short_name']}")
        ax.set_xlabel("Mean |SHAP Value|")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    p_shap = FIGURES_DIR / "shap_top_features.png"
    fig.savefig(p_shap, dpi=300)
    plt.close(fig)
    saved.append(p_shap)

    print(f"[Report] Exported {len(saved)} publication figures into {FIGURES_DIR}")
    return saved


def generate_report_artifacts() -> Path:
    """Query SQLite, generate figures, and write docs/report_artifacts.md."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    figures = generate_figures()
    out_path = DOCS_DIR / "report_artifacts.md"

    counts = get_table_counts()
    sections = [
        "# Project #24 — Report Artifacts (Database, SQL, Benchmarks & Figures)",
        "",
        "This document is automatically generated by querying the `data/audio_intelligence.db` SQLite database.",
        "",
        "## 1. Database Entity-Relationship (ER) Diagram",
        "",
        ER_DIAGRAM_MERMAID,
        "",
        "### Table Row Counts",
        "",
        "| Table | Row Count |",
        "| :--- | ---: |",
    ]
    for tbl, cnt in counts.items():
        sections.append(f"| `{tbl}` | {cnt} |")

    sections.append("")
    sections.append("## 2. Dataset Distribution & Benchmark Tables (SQL Outputs)")
    sections.append("")

    query_order = [
        "split_distribution",
        "model_leaderboard",
        "speaker_vs_stratified",
        "supervised_vs_unsupervised",
        "acoustic_profile",
        "per_class_accuracy",
    ]
    for key in query_order:
        q = PREBUILT_QUERIES[key]
        df = run_readonly_sql(q["sql"])
        sections.append(f"### {q['title']}")
        sections.append(f"_{q['description']}_")
        sections.append("")
        sections.append("```sql")
        sections.append(q["sql"])
        sections.append("```")
        sections.append("")
        if not df.empty:
            sections.append(_df_to_markdown(df))
        else:
            sections.append("_No records found._")
        sections.append("")

    sections.append("## 3. Exported Publication Figures (`docs/figures/`)")
    sections.append("")
    for fig_path in figures:
        rel = fig_path.relative_to(DOCS_DIR).as_posix()
        sections.append(f"- `{fig_path.name}`: `docs/{rel}`")
    sections.append("")

    out_path.write_text("\n".join(sections), encoding="utf-8")
    print(f"[Report] Generated {out_path}")
    return out_path


if __name__ == "__main__":
    generate_report_artifacts()
