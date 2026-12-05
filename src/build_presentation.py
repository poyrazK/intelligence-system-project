"""Build a 15-slide widescreen PowerPoint presentation directly from SQLite and exported figures."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from db.database import get_session
from db.models import ModelRun
from db.queries import PREBUILT_QUERIES, get_table_counts, run_readonly_sql
from src.config import DOCS_DIR, FIGURES_DIR
from src.generate_report_docs import generate_figures

# Swiss / Acoustic Lab editorial palette
C_BG = RGBColor(0xF8, 0xF7, 0xF4)       # Warm archival paper
C_CARD = RGBColor(0xFF, 0xFF, 0xFF)     # Pure white card surface
C_BORDER = RGBColor(0xE4, 0xE2, 0xDC)   # Subtle hairline border
C_INK = RGBColor(0x14, 0x14, 0x13)      # Primary charcoal ink
C_MUTED = RGBColor(0x57, 0x53, 0x4E)    # Secondary stone ink
C_LIGHT_INK = RGBColor(0x78, 0x71, 0x6C)
C_ACCENT = RGBColor(0x1D, 0x4E, 0xD8)   # Cobalt accent
C_TEAL = RGBColor(0x0F, 0x76, 0x6E)
C_GREEN = RGBColor(0x15, 0x80, 0x3D)
C_AMBER = RGBColor(0xB4, 0x53, 0x09)
C_ROW_ALT = RGBColor(0xF4, 0xF3, 0xEF)

FONT_SANS = "Inter"
FONT_MONO = "Menlo"


def generate_er_diagram_png() -> Path:
    """Render a crisp 300-DPI ER diagram of the 4 SQLite tables to docs/figures/er_diagram.png."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / "er_diagram.png"

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    def draw_table(x: float, y: float, w: float, h: float, title: str, fields: List[Tuple[str, str]]) -> None:
        rect = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.3,rounding_size=1.0",
            linewidth=1.2,
            edgecolor="#D6D3CD",
            facecolor="#FFFFFF",
            zorder=2,
        )
        ax.add_patch(rect)
        hdr_h = 4.6
        hdr = patches.FancyBboxPatch(
            (x, y + h - hdr_h),
            w,
            hdr_h,
            boxstyle="round,pad=0.3,rounding_size=0.8",
            linewidth=0,
            facecolor="#1D4ED8",
            zorder=3,
        )
        ax.add_patch(hdr)
        ax.text(
            x + 1.5,
            y + h - hdr_h / 2.0,
            title,
            color="#FFFFFF",
            fontsize=10,
            fontweight="bold",
            va="center",
            ha="left",
            family="monospace",
            zorder=4,
        )
        row_step = (h - hdr_h - 1.2) / max(1, len(fields))
        for idx, (col_name, col_type) in enumerate(fields):
            cy = y + h - hdr_h - 1.4 - idx * row_step
            is_key = "PK" in col_type or "FK" in col_type
            ax.text(
                x + 1.4,
                cy,
                col_name,
                color="#141413" if is_key else "#44403C",
                fontsize=8.0,
                fontweight="bold" if is_key else "normal",
                va="center",
                ha="left",
                family="monospace",
                zorder=4,
            )
            ax.text(
                x + w - 1.2,
                cy,
                col_type,
                color="#1D4ED8" if "PK" in col_type else ("#0F766E" if "FK" in col_type else "#78716C"),
                fontsize=7.5,
                fontweight="bold" if is_key else "normal",
                va="center",
                ha="right",
                family="monospace",
                zorder=4,
            )

    draw_table(
        3, 33, 41, 26,
        "audio_samples",
        [
            ("id", "INT PK"),
            ("domain", "STR(64)"),
            ("source_dataset", "STR(128)"),
            ("file_path", "STR UNIQUE"),
            ("label", "STR(64)"),
            ("split", "train/val/test"),
            ("group_split", "speaker/id"),
            ("duration_sec", "FLOAT"),
            ("sample_rate", "INT"),
        ],
    )
    draw_table(
        56, 33, 41, 26,
        "audio_features",
        [
            ("id", "INT PK"),
            ("sample_id", "INT FK UNIQUE"),
            ("mfcc_1..20_mean/std", "FLOAT x40"),
            ("delta/delta2_mfcc", "FLOAT x40"),
            ("chroma_1..12_mean", "FLOAT x12"),
            ("spectral_contrast_1..7", "FLOAT x7"),
            ("pitch_f0_mean/std/min/max", "FLOAT x4"),
            ("zcr/centroid/bw/roll/rms", "FLOAT x8"),
            ("mel_spec_path", "STR (.npy 3ch)"),
        ],
    )
    draw_table(
        3, 3, 41, 24,
        "model_runs",
        [
            ("id", "INT PK"),
            ("domain", "STR(64)"),
            ("split_strategy", "STR(32)"),
            ("model_name", "STR(64)"),
            ("accuracy / f1_macro", "FLOAT"),
            ("roc_auc", "FLOAT"),
            ("confusion_matrix_json", "TEXT"),
            ("roc_curves_json", "TEXT"),
            ("history_json", "TEXT"),
        ],
    )
    draw_table(
        56, 3, 41, 24,
        "predictions",
        [
            ("id", "INT PK"),
            ("domain", "STR(64)"),
            ("sample_id", "INT FK (NULL)"),
            ("model_run_id", "INT FK"),
            ("input_filename", "STR(256)"),
            ("true_label", "STR(64)"),
            ("predicted_label", "STR(64)"),
            ("confidence", "FLOAT"),
            ("inference_source", "test_eval/live_ui"),
        ],
    )

    ax.annotate("", xy=(56, 46), xytext=(44.3, 46), arrowprops=dict(arrowstyle="-|>", color="#1D4ED8", lw=1.8), zorder=5)
    ax.text(50.1, 47.6, "1 : 1", color="#1D4ED8", fontsize=8.5, fontweight="bold", ha="center", family="monospace")

    ax.annotate(
        "",
        xy=(56, 20),
        xytext=(44.3, 38),
        arrowprops=dict(arrowstyle="-|>", color="#0F766E", lw=1.6, connectionstyle="arc3,rad=0.15"),
        zorder=5,
    )
    ax.text(50.2, 30.2, "1 : N", color="#0F766E", fontsize=8.5, fontweight="bold", ha="center", family="monospace")

    ax.annotate("", xy=(56, 14), xytext=(44.3, 14), arrowprops=dict(arrowstyle="-|>", color="#141413", lw=1.8), zorder=5)
    ax.text(50.1, 15.6, "1 : N", color="#141413", fontsize=8.5, fontweight="bold", ha="center", family="monospace")

    plt.tight_layout(pad=0.3)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _load_live_metrics() -> Tuple[Dict[str, int], List[ModelRun]]:
    counts = get_table_counts()
    with get_session() as session:
        runs = session.query(ModelRun).order_by(ModelRun.id.desc()).all()
    seen = set()
    latest: List[ModelRun] = []
    for r in runs:
        key = (r.domain, r.split_strategy, r.model_name)
        if key not in seen:
            seen.add(key)
            latest.append(r)
    return counts, sorted(latest, key=lambda r: (r.domain, r.split_strategy, -r.f1_macro))


def _set_bg(slide, color: RGBColor = C_BG) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor = C_CARD,
    border_color: RGBColor | None = C_BORDER,
    border_pt: float = 1.0,
    rounded: bool = False,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if rounded:
        shape.adjustments[0] = 0.04
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shape.line.color.rgb = border_color
        shape.line.width = Pt(border_pt)
    else:
        shape.line.fill.background()
    shape.shadow.inherit = False
    return shape


def _add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    font_size: int = 13,
    bold: bool = False,
    color: RGBColor = C_INK,
    font_name: str = FONT_SANS,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font_name
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def _add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: List[Tuple[str, str]],
    font_size: int = 12,
    space_after: int = 7,
) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)

    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.18
        if lead:
            r1 = p.add_run()
            r1.text = f"{lead} "
            r1.font.name = FONT_SANS
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = C_INK
        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT_SANS
        r2.font.size = Pt(font_size)
        r2.font.bold = False
        r2.font.color.rgb = C_MUTED


def _add_header_and_footer(slide, kicker: str, title: str, slide_num: int, total_slides: int) -> None:
    _set_bg(slide, C_BG)
    _add_textbox(slide, 0.65, 0.36, 9.0, 0.28, kicker.upper(), font_size=9, bold=True, color=C_ACCENT, font_name=FONT_MONO)
    _add_textbox(slide, 0.65, 0.60, 12.0, 0.50, title, font_size=24, bold=True, color=C_INK)
    _add_rect(slide, 0.65, 1.15, 12.03, 0.015, fill_color=C_BORDER, border_color=None)
    _add_rect(slide, 0.65, 7.05, 12.03, 0.012, fill_color=C_BORDER, border_color=None)
    _add_textbox(
        slide,
        0.65,
        7.11,
        8.5,
        0.26,
        "PROJECT #24  |  ACOUSTIC INTELLIGENCE SYSTEM (MIMII PUMP + RAVDESS)",
        font_size=8,
        color=C_LIGHT_INK,
        font_name=FONT_MONO,
    )
    _add_textbox(
        slide,
        11.2,
        7.11,
        1.48,
        0.26,
        f"{slide_num:02d} / {total_slides:02d}",
        font_size=8,
        bold=True,
        color=C_MUTED,
        font_name=FONT_MONO,
        align=PP_ALIGN.RIGHT,
    )


def _add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
    with Image.open(img_path) as im:
        px_w, px_h = im.size
    ratio = px_w / max(1, px_h)
    box_ratio = max_w / max(0.01, max_h)
    if ratio > box_ratio:
        w = max_w
        h = w / ratio
        dx = 0.0
        dy = (max_h - h) / 2.0
    else:
        h = max_h
        w = h * ratio
        dx = (max_w - w) / 2.0
        dy = 0.0
    slide.shapes.add_picture(str(img_path), Inches(left + dx), Inches(top + dy), width=Inches(w), height=Inches(h))


def _add_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: List[str],
    rows: List[List[str]],
    col_widths: List[float] | None = None,
    font_size: int = 10,
    right_align_from: int = 2,
) -> None:
    tbl_shape = slide.shapes.add_table(
        len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tbl = tbl_shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)

    for c_idx, h_text in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_INK
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c_idx < right_align_from else PP_ALIGN.RIGHT
        r = p.add_run()
        r.text = h_text
        r.font.name = FONT_SANS
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = C_CARD

    for r_idx, row in enumerate(rows, start=1):
        bg = C_CARD if r_idx % 2 == 1 else C_ROW_ALT
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx < right_align_from else PP_ALIGN.RIGHT
            r = p.add_run()
            r.text = val
            r.font.name = FONT_MONO if c_idx >= right_align_from else FONT_SANS
            r.font.size = Pt(font_size)
            r.font.bold = c_idx == 0
            r.font.color.rgb = C_INK


def _set_notes(slide, notes_text: str) -> None:
    slide.notes_slide.notes_text_frame.text = notes_text


def build_presentation() -> Path:
    """Generate docs/Project24_Presentation.pptx (15 slides) using live SQLite metrics and 300-DPI figures."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    er_png = generate_er_diagram_png()
    if not (FIGURES_DIR / "benchmark_comparison.png").exists():
        generate_figures()

    counts, runs = _load_live_metrics()
    out_path = DOCS_DIR / "Project24_Presentation.pptx"

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]
    total_slides = 15

    run_map = {(r.domain, r.split_strategy, r.model_name): r for r in runs}

    # =========================================================================
    # SLIDE 1: Title Slide
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    _set_bg(s1, C_BG)
    _add_rect(s1, 0.75, 0.75, 0.08, 3.6, fill_color=C_ACCENT, border_color=None)
    _add_textbox(
        s1, 1.05, 0.80, 10.5, 0.35,
        "INTRODUCTION TO INTELLIGENT SYSTEMS  |  PROJECT #24",
        font_size=11, bold=True, color=C_ACCENT, font_name=FONT_MONO,
    )
    _add_textbox(
        s1, 1.05, 1.25, 11.4, 1.45,
        "Machine Fault & Speech Emotion Detection\nfrom Audio Signals",
        font_size=36, bold=True, color=C_INK,
    )
    _add_textbox(
        s1, 1.05, 2.85, 10.8, 0.85,
        "Dual-domain audio intelligence pipeline combining SQLite persistence, 111 acoustic features,\n"
        "classical & transfer-learning models, SHAP + Grad-CAM explainability, and an interactive Streamlit dashboard.",
        font_size=15, color=C_MUTED,
    )
    _add_textbox(
        s1, 1.05, 3.92, 10.8, 0.40,
        "Data: Zenodo MIMII Pump & RAVDESS  |  Tools: Python 3.12, Librosa, SQLite, Scikit-learn, XGBoost, PyTorch ResNet18, SHAP, Streamlit",
        font_size=10.5, color=C_LIGHT_INK, font_name=FONT_MONO,
    )

    kpis = [
        (f"{counts['audio_samples']:,}", "Audio Samples in SQLite", "912 Pump + 1,440 Speech"),
        ("111 + 3-Ch", "Acoustic Representations", "Tabular + Log-Mel/Delta/Delta2"),
        (f"{counts['model_runs']}", "Benchmarked Model Runs", "6 Algorithm Families Tested"),
        ("SHAP + CAM", "Explainable AI + Live UI", "Local/Global XAI & Mic Capture"),
    ]
    for i, (val, lbl, sub) in enumerate(kpis):
        cx = 0.75 + i * 3.02
        _add_rect(s1, cx, 4.95, 2.82, 1.75, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
        _add_rect(s1, cx, 4.95, 2.82, 0.06, fill_color=C_ACCENT if i == 0 else C_INK, border_color=None)
        _add_textbox(s1, cx + 0.18, 5.15, 2.46, 0.55, val, font_size=24, bold=True, color=C_INK, font_name=FONT_MONO)
        _add_textbox(s1, cx + 0.18, 5.75, 2.46, 0.35, lbl, font_size=12, bold=True, color=C_INK)
        _add_textbox(s1, cx + 0.18, 6.10, 2.46, 0.40, sub, font_size=10, color=C_MUTED)

    _set_notes(
        s1,
        "Introduce Project #24: a dual-domain audio intelligence system covering industrial machine fault detection (MIMII Pump) "
        "and English speech emotion recognition (RAVDESS), built around SQLite, 6 algorithm families, systematic optimization, and XAI."
    )

    # =========================================================================
    # SLIDE 2: Problem Statement & Scope
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s2, "01 / Motivation & Scope", "Problem Statement & Course Requirements", 2, total_slides)

    _add_rect(s2, 0.65, 1.40, 5.85, 2.55, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_textbox(s2, 0.90, 1.55, 5.3, 0.35, "Track A: Industrial Machine Fault Detection", font_size=15, bold=True, color=C_ACCENT)
    _add_bullets(
        s2, 0.90, 1.98, 5.35, 1.85,
        [
            ("Goal:", "Detect abnormal industrial pump operation from 10-second acoustic recordings before mechanical failure."),
            ("Challenge:", "Stationary background factory noise and acoustic variation across 4 physical pump units."),
            ("Evaluation:", "Supervised classification vs. realistic normal-only unsupervised anomaly detection baselines."),
        ],
        font_size=12,
    )

    _add_rect(s2, 6.83, 1.40, 5.85, 2.55, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_textbox(s2, 7.08, 1.55, 5.3, 0.35, "Track B: Speech Emotion Recognition (SER)", font_size=15, bold=True, color=C_TEAL)
    _add_bullets(
        s2, 7.08, 1.98, 5.35, 1.85,
        [
            ("Goal:", "Classify spoken English utterances into 8 distinct emotional states from prosody and spectral timbre."),
            ("Challenge:", "8-class fine-grained separation (12.5% chance baseline) and generalizing to unseen speakers."),
            ("Evaluation:", "Both speaker-dependent stratified split and strict speaker-independent evaluation (Actors 21-24)."),
        ],
        font_size=12,
    )

    _add_rect(s2, 0.65, 4.18, 12.03, 2.62, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_textbox(s2, 0.90, 4.32, 11.5, 0.35, "Mandatory Project & Publication Criteria Fulfillment", font_size=14, bold=True, color=C_INK)
    _add_bullets(
        s2, 0.90, 4.74, 11.5, 1.95,
        [
            ("1. Python Ecosystem:", "Built with Python 3.12, librosa, Scikit-learn, XGBoost, PyTorch + Torchvision (ResNet18 on MPS), SHAP, and Streamlit."),
            ("2. Mandatory DB Integration:", "SQLite via SQLAlchemy ORM; zero CSV training — raw paths, splits, 111 features, model runs, and live logs reside in DB."),
            ("3. Comparative Benchmarking:", "6 algorithm families evaluated on identical DB splits with Accuracy, Macro F1, Precision, Recall, and ROC-AUC."),
            ("4. Optimization, XAI & Reporting:", "GridSearchCV + CosineAnnealingLR tuning, Global/Local SHAP + Grad-CAM, ER diagram, and SQL Explorer UI."),
        ],
        font_size=11.5, space_after=6,
    )

    _set_notes(
        s2,
        "Summarize the two domains and show how every mandatory requirement and Section 3 publication criterion from the "
        "course project guide is satisfied."
    )

    # =========================================================================
    # SLIDE 3: Tools Used & Why (NEW)
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s3, "02 / Technology Stack", "Tools Used & Architectural Rationale", 3, total_slides)

    tool_rows = [
        ["Python 3.12 (.venv)", "Core runtime & pipeline", "Full wheel support for PyTorch 2.15, librosa, SHAP, and XGBoost on Apple Silicon (arm64)."],
        ["librosa + soundfile", "Audio DSP & feature extraction", "Industry-standard resampling (16 kHz), YIN pitch tracking, MFCC/Delta/Chroma, and Log-Mel spectrograms."],
        ["SQLite + SQLAlchemy 2.x", "Relational DB & ORM", "Zero-config portable DB file enforcing foreign keys & WAL mode; 1-line switchable to PostgreSQL."],
        ["Scikit-learn", "Classical ML, tuning & metrics", "Unified Pipeline, GridSearchCV, CalibratedClassifierCV, RandomForest, OneClassSVM, IsolationForest, ROC."],
        ["XGBoost (Histogram)", "Gradient boosted trees", "Fast histogram tree builder handling non-linear acoustic feature interactions and class sample weights."],
        ["PyTorch + Torchvision", "Deep learning (ResNet18) on MPS", "Hardware-accelerated Apple Metal (MPS) training, CosineAnnealingLR, and clean hook API for Grad-CAM."],
        ["SHAP (TreeExplainer)", "Tabular explainable AI", "Exact polynomial-time Shapley values revealing which MFCC/pitch bands drive individual and global decisions."],
        ["Streamlit + Plotly + Matplotlib", "Interactive UI & 300-DPI plots", "Rapid multi-view web lab with live microphone capture (st.audio_input), interactive ROCs, and static figures."],
        ["pytest + python-pptx", "QA & automated reporting", "Automated integrity/SQL guardrail tests and live SQLite-backed slide generation."],
    ]
    _add_table(
        s3, 0.65, 1.38, 12.03, 5.45,
        ["Tool / Library", "Role in Project", "Why We Chose It"],
        tool_rows,
        col_widths=[2.65, 2.75, 6.63],
        font_size=10,
        right_align_from=99,
    )

    _set_notes(
        s3,
        "Walk through the engineering justification behind each tool: Python 3.12 was explicitly chosen over system Python 3.15 "
        "for full scientific wheel compatibility; SQLite + SQLAlchemy provides zero-setup portability while staying PostgreSQL-compatible; "
        "PyTorch leverages Apple Silicon MPS GPU; and SHAP + Grad-CAM provide complementary tabular and visual explainability."
    )

    # =========================================================================
    # SLIDE 4: Where We Got the Data & Provenance (UPGRADED)
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s4, "03 / Data Provenance", "Where We Got the Data & Split Methodology", 4, total_slides)

    _add_rect(s4, 0.65, 1.38, 5.85, 5.42, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s4, 0.65, 1.38, 5.85, 0.08, fill_color=C_ACCENT, border_color=None)
    _add_textbox(s4, 0.90, 1.56, 5.35, 0.35, "DCASE 2020 Task 2 — MIMII Industrial Pump", font_size=15, bold=True, color=C_INK)
    _add_textbox(
        s4, 0.90, 1.92, 5.35, 0.30,
        "Source: Zenodo Record 3678171  |  DOI: 10.5281/zenodo.3678171 (Hitachi Ltd.)",
        font_size=9.5, bold=True, color=C_ACCENT, font_name=FONT_MONO,
    )
    _add_bullets(
        s4, 0.90, 2.28, 5.35, 2.35,
        [
            ("Automated Acquisition:", "Streamed dev_data_pump.zip (~1.03 GB) via download_data.py and extracted selectively in memory before deleting the zip."),
            ("Balanced Extraction:", "All 456 anomaly clips + 456 normal clips matched 1:1 across 4 physical pump units (id_00, id_02, id_04, id_06)."),
            ("Signal Standard:", "10.0 s at 16 kHz mono; silence trimming disabled to retain continuous mechanical pump hum."),
            ("Two Evaluation Regimes:", "Stratified 70/15/15 split + Normal-Only Unsupervised training (319 normal train clips)."),
        ],
        font_size=11,
        space_after=5,
    )
    _add_table(
        s4, 0.90, 4.92, 5.35, 1.65,
        ["Class", "Train", "Val", "Test", "Total"],
        [
            ["normal", "319", "68", "69", "456"],
            ["anomaly", "319", "69", "68", "456"],
        ],
        col_widths=[1.55, 0.95, 0.95, 0.95, 0.95],
        font_size=10,
    )

    _add_rect(s4, 6.83, 1.38, 5.85, 5.42, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s4, 6.83, 1.38, 5.85, 0.08, fill_color=C_TEAL, border_color=None)
    _add_textbox(s4, 7.08, 1.56, 5.35, 0.35, "RAVDESS — English Emotional Speech", font_size=15, bold=True, color=C_INK)
    _add_textbox(
        s4, 7.08, 1.92, 5.35, 0.30,
        "Source: Zenodo Record 1188976  |  DOI: 10.5281/zenodo.1188976 (Ryerson Univ.)",
        font_size=9.5, bold=True, color=C_TEAL, font_name=FONT_MONO,
    )
    _add_bullets(
        s4, 7.08, 2.28, 5.35, 2.35,
        [
            ("Automated Acquisition:", "Downloaded Audio_Speech_Actors_01-24.zip (~208 MB) via download_data.py and organized by filename emotion codes (01-08)."),
            ("Balanced Actor Corpus:", "1,440 speech clips from 24 professional North American actors (12 male, 12 female) across 8 emotions."),
            ("Signal Standard:", "Silence-trimmed (top_db=25) and standardized to 3.0 s windows at 16 kHz mono."),
            ("Speaker-Independent Split:", "Stratified (1,008/216/216) PLUS strict Actor split: Actors 01-16 Train, 17-20 Val, unseen 21-24 Test."),
        ],
        font_size=11,
        space_after=5,
    )
    _add_table(
        s4, 7.08, 4.92, 5.35, 1.72,
        ["Emotion", "Total", "Emotion", "Total"],
        [
            ["angry", "192", "happy", "192"],
            ["calm", "192", "neutral", "96"],
            ["disgust", "192", "sad", "192"],
            ["fearful", "192", "surprised", "192"],
        ],
        col_widths=[1.5, 1.15, 1.5, 1.2],
        font_size=9.5,
        right_align_from=1,
    )

    _set_notes(
        s4,
        "State explicitly where both datasets come from: DCASE 2020 Task 2 MIMII Pump (Zenodo Record 3678171) and "
        "RAVDESS English Speech (Zenodo Record 1188976). Explain our automated streaming extraction in src/download_data.py "
        "that avoided bloated disk usage and enforced balanced machine IDs and gender-balanced unseen test actors."
    )

    # =========================================================================
    # SLIDE 5: End-to-End System Architecture
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s5, "04 / Architecture", "End-to-End Pipeline & Data Flow", 5, total_slides)

    stages = [
        ("1. Zenodo Fetch", "MIMII Pump (912)\nRAVDESS (1,440)\n16 kHz Mono WAV", C_INK),
        ("2. SQLite Ingest", "Stratified 70/15/15\n+ Group Splits\n-> audio_samples", C_ACCENT),
        ("3. Feature Engine", "111 Scalar Features\n(3, 64, 128) Mel Spec\n-> audio_features", C_TEAL),
        ("4. Model Suite", "SVM, RF, XGBoost\nResNet18 2D-CNN\nOC-SVM, IsoForest", C_ACCENT),
        ("5. DB, XAI & UI", "Metrics, ROC, History\nSHAP + Grad-CAM\n-> Streamlit App", C_INK),
    ]
    for i, (st_title, st_body, accent) in enumerate(stages):
        sx = 0.65 + i * 2.47
        _add_rect(s5, sx, 1.65, 2.18, 2.15, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
        _add_rect(s5, sx, 1.65, 2.18, 0.38, fill_color=accent, border_color=None)
        _add_textbox(s5, sx + 0.1, 1.69, 1.98, 0.30, st_title, font_size=11, bold=True, color=C_CARD, align=PP_ALIGN.CENTER)
        _add_textbox(s5, sx + 0.12, 2.18, 1.94, 1.45, st_body, font_size=11, color=C_MUTED, align=PP_ALIGN.CENTER)
        if i < len(stages) - 1:
            arr = s5.shapes.add_shape(
                MSO_SHAPE.RIGHT_ARROW, Inches(sx + 2.23), Inches(2.58), Inches(0.19), Inches(0.24)
            )
            arr.fill.solid()
            arr.fill.fore_color.rgb = C_LIGHT_INK
            arr.line.fill.background()

    _add_rect(s5, 0.65, 4.18, 5.85, 2.55, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_textbox(s5, 0.90, 4.32, 5.3, 0.32, "Zero Static CSV Training Guarantee", font_size=14, bold=True, color=C_INK)
    _add_bullets(
        s5, 0.90, 4.72, 5.35, 1.85,
        [
            ("Single Source of Truth:", "Every train/val/test partition is stored once in audio_samples so all models evaluate on identical splits."),
            ("Reproducible Orchestration:", "run_pipeline.py executes ingestion, feature extraction, 14 model trainings, SHAP, and report generation end-to-end."),
        ],
        font_size=11.5,
    )

    _add_rect(s5, 6.83, 4.18, 5.85, 2.55, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_textbox(s5, 7.08, 4.32, 5.3, 0.32, "Live Inference & Caching Layer", font_size=14, bold=True, color=C_INK)
    _add_bullets(
        s5, 7.08, 4.72, 5.35, 1.85,
        [
            ("In-Memory Model Cache:", "Loads SVM, RF, XGBoost, SHAP TreeExplainer, and ResNet18 once per domain (~100-150 ms per inference)."),
            ("Session Deduplication:", "UI hashes audio clips so repeated chart clicks never insert duplicate rows into SQLite."),
        ],
        font_size=11.5,
    )

    _set_notes(
        s5,
        "Walk through the 5-stage architecture. Emphasize that all splits, features, metrics, and predictions flow cleanly "
        "through SQLite, and that live inference caches model weights and TreeExplainer in RAM for sub-200 ms UX latency."
    )

    # =========================================================================
    # SLIDE 6: Database Schema & ER Diagram
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s6, "05 / Relational Persistence", "SQLite Schema, ER Diagram & SQL Analytics", 6, total_slides)

    _add_rect(s6, 0.65, 1.40, 7.55, 5.40, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_picture_fit(s6, er_png, 0.75, 1.50, 7.35, 5.20)

    _add_rect(s6, 8.42, 1.40, 4.26, 2.75, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_textbox(s6, 8.64, 1.54, 3.85, 0.32, "Database Engineering Highlights", font_size=14, bold=True, color=C_INK)
    _add_bullets(
        s6, 8.64, 1.92, 3.85, 2.15,
        [
            ("Referential Integrity:", "Enforces PRAGMA foreign_keys=ON and WAL mode on every SQLAlchemy session."),
            ("Rich Telemetry:", "Persists 111 float columns per clip, ROC curves, CNN epoch histories, and live timestamps."),
            ("SQL Guardrails:", "Read-only query runner permits SELECT/WITH only and blocks all DDL/DML keywords."),
        ],
        font_size=11,
        space_after=6,
    )

    _add_rect(s6, 8.42, 4.30, 4.26, 2.50, fill_color=C_INK, border_color=None, rounded=True)
    _add_textbox(s6, 8.64, 4.42, 3.85, 0.28, "Sample Analytical SQL (Leaderboard CTE)", font_size=10, bold=True, color=RGBColor(0x93, 0xC5, 0xFD), font_name=FONT_MONO)
    sql_preview = (
        "WITH latest_runs AS (\n"
        "  SELECT MAX(id) AS max_id FROM model_runs\n"
        "  GROUP BY domain, split_strategy, model_name\n"
        ")\n"
        "SELECT mr.domain, mr.model_name,\n"
        "  ROUND(mr.accuracy*100, 2) AS acc_pct,\n"
        "  ROUND(mr.f1_macro*100, 2) AS f1_pct\n"
        "FROM model_runs mr\n"
        "JOIN latest_runs lr ON mr.id = lr.max_id;"
    )
    _add_textbox(s6, 8.64, 4.76, 3.85, 1.95, sql_preview, font_size=9.5, color=C_CARD, font_name=FONT_MONO)

    _set_notes(
        s6,
        "Explain the 4-table ER diagram: audio_samples (2,352 rows) has a 1:1 link to audio_features (2,352 rows), "
        "and model_runs (14 rows) + audio_samples connect 1:N to predictions (separating test_eval from live_ui logs)."
    )

    # =========================================================================
    # SLIDE 7: Acoustic Signal Processing & Feature Engineering
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s7, "06 / Signal Processing", "111 Acoustic Features & 3-Channel Spectrograms", 7, total_slides)

    _add_rect(s7, 0.65, 1.42, 6.20, 5.35, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_textbox(s7, 0.90, 1.60, 5.7, 0.35, "111-Dimensional Tabular Feature Vector", font_size=16, bold=True, color=C_ACCENT)
    _add_bullets(
        s7, 0.90, 2.05, 5.7, 4.55,
        [
            ("MFCCs (40):", "20 Mel-Frequency Cepstral Coefficient means + 20 standard deviations capturing vocal tract / mechanical timbre."),
            ("Delta & Delta-Delta MFCCs (40):", "First- and second-order temporal derivatives capturing transient acoustic bursts and spectral motion."),
            ("Chroma STFT (12):", "12 pitch-class energy bands encoding harmonic structure."),
            ("Spectral Contrast (7):", "Peak-to-valley energy differences across 7 frequency sub-bands."),
            ("Pitch / F0 via YIN (4):", "Voiced fundamental frequency (55-495 Hz) mean, std, min, and max — critical for emotion arousal & pump whine."),
            ("Spectral & Energy Stats (8):", "Zero-Crossing Rate, Spectral Centroid, Bandwidth, Rolloff, and RMS Energy (mean/std)."),
        ],
        font_size=11.5,
        space_after=8,
    )

    _add_rect(s7, 7.12, 1.42, 5.56, 5.35, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_textbox(s7, 7.37, 1.60, 5.05, 0.35, "3-Channel Tensor Representation (3 x 64 x 128)", font_size=16, bold=True, color=C_TEAL)
    _add_bullets(
        s7, 7.37, 2.05, 5.05, 4.55,
        [
            ("Channel 0 — Log-Mel Spectrogram:", "64 Mel frequency bands x 128 time frames converted to decibels (power_to_db)."),
            ("Channel 1 — First Temporal Delta:", "Captures rising/falling energy slopes and speech formants."),
            ("Channel 2 — Second Temporal Delta:", "Captures sharp mechanical impacts and onset acceleration."),
            ("Per-Channel Normalization:", "Mean and std computed strictly on the training split to prevent data leakage."),
            ("Why Both Representations?:", "Tabular summaries excel on stationary machine hum, while 2D tensors preserve time-frequency structure for CNNs."),
        ],
        font_size=11.5,
        space_after=10,
    )

    _set_notes(
        s7,
        "Detail why we extract both representations: stationary motor faults are well summarized by global spectral/pitch "
        "statistics (111 features), whereas emotional prosody unfolds across time-frequency contours better captured by 3-channel spectrograms."
    )

    # =========================================================================
    # SLIDE 8: Algorithms Used & Why (NEW)
    # =========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s8, "07 / Algorithm Selection", "Which Algorithms We Used & Why", 8, total_slides)

    algo_rows = [
        [
            "Calibrated SVM (RBF)",
            "111 Tabular\n(Scaled)",
            "Maximum-margin non-linear RBF hyperplane works well in medium-dimensional (111-D) acoustic spaces with ~1k clips.",
            "Top ROC-AUC on Pump (96.74%); strong classical baseline on RAVDESS.",
        ],
        [
            "Random Forest",
            "111 Tabular",
            "Bagged decision trees handle mixed feature scales without preprocessing, resist overfitting, and pair with exact SHAP TreeExplainer.",
            "Highest accuracy on MIMII Pump (89.78%) + drives SHAP XAI.",
        ],
        [
            "XGBoost (Hist)",
            "111 Tabular",
            "Sequential gradient boosting corrects residual errors on hard boundary samples with L1/L2 tree regularization.",
            "Competitive accuracy across both domains (86.86% Pump, 64.35% RAVDESS).",
        ],
        [
            "ResNet18 2D-CNN\n(Transfer Learning)",
            "3 x 64 x 128\nMel Tensor",
            "ImageNet-pretrained 2D convolutions extract local time-frequency edges and formant contours without overfitting small datasets.",
            "Dominates 8-class RAVDESS (79.63% / 97.05% AUC) & unseen speakers (69.17%).",
        ],
        [
            "One-Class SVM",
            "111 Tabular\n(Normal-Only)",
            "Learns a tight boundary around normal machine acoustics when zero fault recordings exist at training time.",
            "Baseline normal-only anomaly detector (61.87% AUC).",
        ],
        [
            "Isolation Forest",
            "111 Tabular\n(Normal-Only)",
            "Isolates out-of-distribution mechanical anomalies via shallow random split path lengths without fault labels.",
            "Quantifies unsupervised vs. supervised gap (58.39% Acc vs. 89.78%).",
        ],
    ]
    _add_table(
        s8, 0.65, 1.38, 12.03, 5.45,
        ["Algorithm", "Input", "Why We Chose It", "Role & Observed Strength"],
        algo_rows,
        col_widths=[2.05, 1.55, 4.95, 3.48],
        font_size=10,
        right_align_from=99,
    )

    _set_notes(
        s8,
        "Walk through each of the 6 algorithm families and explain why comparing linear/kernel, bagging, boosting, deep CNN, "
        "and unsupervised anomaly methods reveals clear domain-specific inductive biases: tabular ensembles shine on stationary "
        "pump sounds, while 2D-CNN dominates dynamic 8-class speech emotion."
    )

    # =========================================================================
    # SLIDE 9: How We Optimized & Quantified Gains (NEW)
    # =========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s9, "08 / Optimization & Engineering", "How We Optimized Accuracy, Calibration & Runtime", 9, total_slides)

    opt_cards = [
        (
            "1. Feature & Data Optimization",
            C_ACCENT,
            [
                ("68 -> 111 Features:", "Added YIN Pitch F0, 12 Chroma, 7 Spectral Contrast, and 20 Delta2-MFCCs to capture pitch arousal & transients."),
                ("1-Ch -> 3-Ch Tensor:", "Stacked [Log-Mel, Delta, Delta-Delta] matching ResNet18 RGB channels."),
                ("Train Augmentations:", "Applied +/-8-frame circular time-shift, Gaussian noise (0.05), and 2x SpecAugment masks."),
            ],
        ),
        (
            "2. Model & Training Optimization",
            C_TEAL,
            [
                ("5-Fold GridSearchCV:", "Tuned SVM (C, gamma), RF (trees, depth, max_features), and XGBoost (lr, depth) for Macro F1."),
                ("SVM Calibration:", "Replaced deprecated probability=True with CalibratedClassifierCV for cleaner probabilities."),
                ("ResNet18 Fine-Tuning:", "Set conv1.stride=(1,1) for 2x spatial detail; differential AdamW (3e-4 / 1e-3), CosineAnnealingLR, label_smoothing=0.05."),
            ],
        ),
        (
            "3. System & UX Optimization",
            C_INK,
            [
                ("Apple MPS GPU:", "Trained all ResNet18 models on Apple Silicon MPS hardware acceleration."),
                ("OpenMP Stability Fix:", "Enforced OMP_NUM_THREADS=1 + xgboost-before-torch import order to eliminate macOS libomp deadlocks."),
                ("RAM & Session Cache:", "Cached loaded models + TreeExplainer in RAM and deduplicated UI predictions by clip hash."),
            ],
        ),
    ]
    for i, (ctitle, ccol, citems) in enumerate(opt_cards):
        cx = 0.65 + i * 4.10
        _add_rect(s9, cx, 1.38, 3.84, 3.12, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
        _add_rect(s9, cx, 1.38, 3.84, 0.07, fill_color=ccol, border_color=None)
        _add_textbox(s9, cx + 0.18, 1.54, 3.48, 0.32, ctitle, font_size=13, bold=True, color=C_INK)
        _add_bullets(s9, cx + 0.18, 1.92, 3.48, 2.48, citems, font_size=10.5, space_after=6)

    _add_textbox(s9, 0.65, 4.66, 12.0, 0.30, "Measured Optimization Impact (v1 Baseline: 68 Features + Scratch 4-Layer CNN  ->  v2 Optimized: 111 Features + ResNet18)", font_size=12, bold=True, color=C_INK)
    imp_rows = [
        ["MIMII Pump", "SVM (RBF)", "81.02% Acc / 91.99% AUC", "89.05% Acc / 96.74% AUC", "+8.03 pp Acc (+4.75 pp AUC)"],
        ["MIMII Pump", "RandomForest", "86.13% Acc / 95.16% AUC", "89.78% Acc / 95.79% AUC", "+3.65 pp Acc"],
        ["RAVDESS (8-cls)", "SVM (RBF)", "66.67% Acc / 95.13% AUC", "69.91% Acc / 92.18% AUC", "+3.24 pp Acc"],
        ["RAVDESS (8-cls)", "2D-CNN", "52.78% Acc / 88.31% AUC (Scratch)", "79.63% Acc / 97.05% AUC (ResNet18)", "+26.85 pp Acc (+8.74 pp AUC)"],
    ]
    _add_table(
        s9, 0.65, 5.02, 12.03, 1.85,
        ["Domain", "Model", "v1 Baseline", "v2 Optimized", "Net Improvement"],
        imp_rows,
        col_widths=[1.75, 1.55, 2.95, 3.25, 2.53],
        font_size=10,
        right_align_from=4,
    )

    _set_notes(
        s9,
        "This slide directly answers how we optimized the system and proves the gains quantitatively: expanding from 68 to 111 "
        "features lifted Pump SVM by +8.03 percentage points and Pump Random Forest to 89.78%, while moving from a scratch CNN "
        "to pretrained ResNet18 with 3-channel spectrograms and CosineAnnealingLR boosted 8-class RAVDESS accuracy by +26.85 pp."
    )

    # =========================================================================
    # SLIDE 10: Supervised Benchmark Results
    # =========================================================================
    s10 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s10, "09 / Benchmark Results", "Supervised Performance Across Both Domains", 10, total_slides)

    _add_rect(s10, 0.65, 1.40, 7.35, 5.38, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_picture_fit(s10, FIGURES_DIR / "benchmark_comparison.png", 0.75, 1.52, 7.15, 5.12)

    strat_rows = []
    for dom_key, dom_lbl in [("machine_fault", "Pump Fault"), ("speech_emotion", "RAVDESS (8-cls)")]:
        dom_runs = [r for r in runs if r.domain == dom_key and r.split_strategy == "stratified"]
        for r in dom_runs:
            strat_rows.append(
                [
                    dom_lbl,
                    r.model_name,
                    f"{r.accuracy*100:.2f}%",
                    f"{r.f1_macro*100:.2f}%",
                    f"{r.roc_auc*100:.2f}%",
                ]
            )
    _add_table(
        s10, 8.20, 1.40, 4.48, 3.15,
        ["Domain", "Model", "Acc", "F1", "AUC"],
        strat_rows,
        col_widths=[1.25, 1.15, 0.69, 0.69, 0.70],
        font_size=9.5,
    )

    _add_rect(s10, 8.20, 4.72, 4.48, 2.06, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_textbox(s10, 8.40, 4.84, 4.08, 0.30, "Key Findings", font_size=13, bold=True, color=C_INK)
    rf_mf = run_map[("machine_fault", "stratified", "RandomForest")]
    svm_mf = run_map[("machine_fault", "stratified", "SVM")]
    cnn_se = run_map[("speech_emotion", "stratified", "2D-CNN")]
    _add_bullets(
        s10, 8.40, 5.18, 4.08, 1.50,
        [
            ("Machine Fault:", f"RandomForest leads accuracy ({rf_mf.accuracy*100:.2f}%), while Calibrated SVM reaches {svm_mf.roc_auc*100:.2f}% ROC-AUC."),
            ("Speech Emotion:", f"ResNet18 2D-CNN dominates 8-class RAVDESS at {cnn_se.accuracy*100:.2f}% accuracy and {cnn_se.roc_auc*100:.2f}% macro AUC."),
        ],
        font_size=10.5,
        space_after=6,
    )

    _set_notes(
        s10,
        "Review the live SQLite leaderboard on the held-out test splits. Point out why tabular ensembles lead on stationary "
        "pump audio while ResNet18 2D-CNN excels on temporal speech emotions."
    )

    # =========================================================================
    # SLIDE 11: Generalization Analysis (Speaker-Independent & Unsupervised)
    # =========================================================================
    s11 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s11, "10 / Generalization Studies", "Speaker-Independent & Unsupervised Baselines", 11, total_slides)

    _add_rect(s11, 0.65, 1.42, 6.00, 3.65, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_textbox(s11, 0.88, 1.56, 5.55, 0.35, "RAVDESS: Stratified vs. Speaker-Independent", font_size=14, bold=True, color=C_ACCENT)
    sp_df = run_readonly_sql(PREBUILT_QUERIES["speaker_vs_stratified"]["sql"])
    sp_rows = [
        [
            str(r["model_name"]),
            "Stratified" if r["split_strategy"] == "stratified" else "Unseen Actors",
            f"{r['accuracy_pct']:.2f}%",
            f"{r['f1_macro_pct']:.2f}%",
            f"{r['roc_auc_pct']:.2f}%",
        ]
        for _, r in sp_df.iterrows()
    ]
    _add_table(
        s11, 0.88, 2.02, 5.54, 2.85,
        ["Model", "Split", "Acc", "F1", "AUC"],
        sp_rows,
        col_widths=[1.25, 1.45, 0.94, 0.94, 0.96],
        font_size=9.5,
    )

    _add_rect(s11, 6.90, 1.42, 5.78, 3.65, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_textbox(s11, 7.13, 1.56, 5.32, 0.35, "MIMII Pump: Supervised vs. Normal-Only", font_size=14, bold=True, color=C_TEAL)
    uns_df = run_readonly_sql(PREBUILT_QUERIES["supervised_vs_unsupervised"]["sql"])
    uns_rows = [
        [
            str(r["model_name"]),
            "Supervised" if r["split_strategy"] == "stratified" else "Normal-Only",
            f"{r['accuracy_pct']:.2f}%",
            f"{r['f1_macro_pct']:.2f}%",
            f"{r['roc_auc_pct']:.2f}%",
        ]
        for _, r in uns_df.iterrows()
    ]
    _add_table(
        s11, 7.13, 2.02, 5.32, 2.85,
        ["Model", "Regime", "Acc", "F1", "AUC"],
        uns_rows,
        col_widths=[1.35, 1.25, 0.90, 0.90, 0.92],
        font_size=9.5,
    )

    _add_rect(s11, 0.65, 5.25, 12.03, 1.55, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    cnn_spk = run_map[("speech_emotion", "speaker_independent", "2D-CNN")]
    if_mf = run_map[("machine_fault", "unsupervised_normal_only", "IsolationForest")]
    _add_bullets(
        s11, 0.90, 5.38, 11.55, 1.32,
        [
            ("Speaker Generalization:", f"Tabular models drop ~14-18 pp on unseen speakers (Actors 21-24), whereas ResNet18 2D-CNN retains {cnn_spk.accuracy*100:.2f}% accuracy and {cnn_spk.roc_auc*100:.2f}% ROC-AUC."),
            ("Label Scarcity in Industry:", f"Normal-only IsolationForest ({if_mf.accuracy*100:.2f}%) & One-Class SVM establish the zero-fault-label baseline (~30 pp below supervised models)."),
        ],
        font_size=11.5,
        space_after=6,
    )

    _set_notes(
        s11,
        "Discuss the two academic generalization studies: unseen-speaker testing prevents speaker voice memorization, "
        "and normal-only unsupervised testing reflects real-world factory settings where fault recordings are scarce."
    )

    # =========================================================================
    # SLIDE 12: ROC Curve Analysis
    # =========================================================================
    s12 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s12, "11 / Discrimination Analysis", "ROC Curves Across Both Domains", 12, total_slides)

    _add_rect(s12, 0.65, 1.40, 5.90, 4.65, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_picture_fit(s12, FIGURES_DIR / "roc_curves_machine_fault.png", 0.75, 1.48, 5.70, 4.48)

    _add_rect(s12, 6.78, 1.40, 5.90, 4.65, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_picture_fit(s12, FIGURES_DIR / "roc_curves_speech_emotion.png", 6.88, 1.48, 5.70, 4.48)

    _add_rect(s12, 0.65, 6.18, 12.03, 0.65, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_textbox(
        s12, 0.88, 6.32, 11.6, 0.36,
        f"Takeaway: All 4 supervised models achieve >= 0.944 ROC-AUC on MIMII Pump (SVM peak 0.967) and >= 0.907 macro OvR ROC-AUC on 8-class RAVDESS (ResNet18 peak 0.971).",
        font_size=11.5, bold=True, color=C_INK,
    )

    _set_notes(
        s12,
        "Explain the ROC curves: supervised models achieve very strong ranking separation across thresholds in both domains, "
        "while the unsupervised normal-only baselines sit near 0.60-0.62 AUC."
    )

    # =========================================================================
    # SLIDE 13: Explainable AI (SHAP + Grad-CAM) & CNN Convergence
    # =========================================================================
    s13 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s13, "12 / Explainable AI & Learning Dynamics", "Global SHAP Importance & ResNet18 Convergence", 13, total_slides)

    _add_rect(s13, 0.65, 1.40, 6.05, 4.45, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_picture_fit(s13, FIGURES_DIR / "shap_top_features.png", 0.73, 1.48, 5.89, 4.28)

    _add_rect(s13, 6.90, 1.40, 5.78, 4.45, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_picture_fit(s13, FIGURES_DIR / "cnn_learning_curves.png", 6.98, 1.48, 5.62, 4.28)

    _add_rect(s13, 0.65, 5.98, 12.03, 0.88, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_bullets(
        s13, 0.88, 6.06, 11.6, 0.74,
        [
            ("SHAP Acoustic Insight:", "Peak pitch (pitch_f0_max) and lower MFCC bands drive pump fault detection, while mfcc_2_mean and pitch variability drive emotion separation."),
            ("Grad-CAM & Convergence:", "CosineAnnealingLR + SpecAugment yield smooth convergence (best epoch 16 Pump, 19 RAVDESS); layer4[-1] Grad-CAM localizes salient frequency bands."),
        ],
        font_size=10.5,
        space_after=4,
    )

    _set_notes(
        s13,
        "Show how both modeling paradigms are interpretable: SHAP explains Random Forest feature contributions (validating that "
        "our newly engineered pitch_f0_max is the #1 driver for pump faults), while ResNet18 learning curves show smooth convergence."
    )

    # =========================================================================
    # SLIDE 14: Live Interactive Dashboard (NEW dedicated slide)
    # =========================================================================
    s14 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s14, "13 / User Interface", "Interactive 4-View Streamlit Lab (localhost:8501)", 14, total_slides)

    ui_cards = [
        (
            "View 1: Analyze",
            "Real-Time Inference & XAI",
            C_ACCENT,
            [
                ("3 Input Modes:", "SQLite test picker (class filter, Random, Hard Sample), .wav upload, and live microphone capture (st.audio_input)."),
                ("Consensus Verdict:", "4-model ensemble verdict strip showing confidence, model agreement (N/4), latency, and ground-truth match."),
                ("Deduplicated Cache:", "Session cache keyed by clip hash prevents duplicate live_ui SQLite inserts across UI reruns."),
                ("4 Output Views:", "Class probabilities, Waveform/MFCC/Mel signal plots, Local SHAP + Grad-CAM + acoustic glossary, and Live Log."),
            ],
        ),
        (
            "View 2: Benchmarks",
            "Multi-Strategy Model Comparison",
            C_TEAL,
            [
                ("Strategy Switcher:", "Toggle Stratified vs. Speaker-Independent (RAVDESS) or Supervised vs. Normal-Only (MIMII Pump)."),
                ("Interactive ROC Drill-Down:", "Switch between Macro-Average ROC across all models and Per-Class ROC for any single model."),
                ("Learning & Confusion Views:", "ResNet18 epoch loss/F1 curves, canonical 2-column confusion matrices, tuned hyperparameters, and Global SHAP Top-15."),
            ],
        ),
        (
            "View 3: Database",
            "SQLite & Read-Only SQL Explorer",
            C_AMBER,
            [
                ("Live Telemetry:", "Displays live row counts across audio_samples, audio_features, model_runs, and predictions + class distribution chart."),
                ("7 Prebuilt Queries:", "Inspect splits, leaderboards, speaker generalization, acoustic profiles, per-class accuracy, and live UI history."),
                ("Custom SQL & Export:", "Execute custom read-only SELECT/WITH queries safely and download any result table as CSV."),
            ],
        ),
        (
            "View 4: Architecture",
            "ER Diagram & Report Artifacts",
            C_INK,
            [
                ("Mermaid ER Diagram:", "Live relational schema diagram detailing keys and 1:1 / 1:N table links."),
                ("300-DPI Figure Gallery:", "Displays all exported publication PNGs directly inside the app."),
                ("One-Click Regeneration:", "Regenerate docs/report_artifacts.md and figures from live SQLite counts and download as Markdown."),
            ],
        ),
    ]

    for idx, (utitle, usub, ucol, uitems) in enumerate(ui_cards):
        col = idx % 2
        row = idx // 2
        ux = 0.65 + col * 6.14
        uy = 1.38 + row * 2.78
        _add_rect(s14, ux, uy, 5.89, 2.58, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
        _add_rect(s14, ux, uy, 5.89, 0.07, fill_color=ucol, border_color=None)
        _add_textbox(s14, ux + 0.20, uy + 0.14, 2.8, 0.32, utitle, font_size=14, bold=True, color=C_INK)
        _add_textbox(s14, ux + 2.85, uy + 0.17, 2.85, 0.28, usub, font_size=9.5, bold=True, color=ucol, font_name=FONT_MONO, align=PP_ALIGN.RIGHT)
        _add_bullets(s14, ux + 0.20, uy + 0.52, 5.48, 1.98, uitems, font_size=10, space_after=4)

    _set_notes(
        s14,
        "Walk through the 4 views of our Streamlit dashboard. Highlight the clean editorial light UI, live microphone capture, "
        "deduplicated session caching, per-class ROC drill-down, and read-only SQL explorer."
    )

    # =========================================================================
    # SLIDE 15: Verification, Conclusions & Future Work
    # =========================================================================
    s15 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s15, "14 / Verification & Outlook", "Testing, Key Takeaways & Future Work", 15, total_slides)

    _add_rect(s15, 0.65, 1.42, 5.85, 2.65, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s15, 0.65, 1.42, 5.85, 0.07, fill_color=C_GREEN, border_color=None)
    _add_textbox(s15, 0.90, 1.58, 5.35, 0.35, "Automated & Live Verification", font_size=15, bold=True, color=C_GREEN)
    _add_bullets(
        s15, 0.90, 2.00, 5.35, 1.95,
        [
            ("Pytest Suite (4/4 Passed):", "Verifies 111 feature columns, SQL injection guardrails, zero NaN/Inf across all 2,352 DB rows, and cached 4-model inference."),
            ("Browser QA Inspection:", "Tested all 4 Streamlit views and both domains on localhost:8501, verifying Random/Hard Sample/Reset, deduplication, and chart legibility."),
        ],
        font_size=11.5,
        space_after=8,
    )

    _add_rect(s15, 0.65, 4.25, 5.85, 2.52, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_textbox(s15, 0.90, 4.40, 5.35, 0.35, "Research Conclusions", font_size=15, bold=True, color=C_INK)
    _add_bullets(
        s15, 0.90, 4.82, 5.35, 1.85,
        [
            ("Domain-Matched Inductive Bias:", "111-feature tree/kernel models lead on stationary pump acoustics (89.78%), while ResNet18 leads on temporal speech emotions (79.63%)."),
            ("Optimization Matters:", "Pitch/Chroma/Contrast features + ResNet18 transfer learning delivered up to +26.85 pp accuracy improvement."),
        ],
        font_size=11.5,
        space_after=7,
    )

    _add_rect(s15, 6.83, 1.42, 5.85, 5.35, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s15, 6.83, 1.42, 5.85, 0.07, fill_color=C_ACCENT, border_color=None)
    _add_textbox(s15, 7.08, 1.58, 5.35, 0.35, "Future Enhancements", font_size=15, bold=True, color=C_ACCENT)
    _add_bullets(
        s15, 7.08, 2.04, 5.35, 4.55,
        [
            ("Self-Supervised Speech Backbones:", "Integrate pretrained Wav2Vec2 or HuBERT embeddings to push unseen-speaker RAVDESS accuracy above 80%."),
            ("Multi-Machine Industrial Expansion:", "Extend MIMII coverage to fans, valves, and slide rails with domain-adversarial adaptation across factory SNRs."),
            ("Deep Convolutional Autoencoders:", "Replace shallow normal-only baselines with spectrogram reconstruction autoencoders to close the unsupervised gap."),
            ("Edge & Streaming Deployment:", "Quantize and export ResNet18 / XGBoost models to ONNX Runtime for real-time IoT vibration and microphone monitoring."),
        ],
        font_size=11.5,
        space_after=11,
    )

    _set_notes(
        s15,
        "Conclude with our automated pytest and browser QA verification, summarize the core empirical takeaway on domain-matched "
        "representations, and highlight clear research & engineering extensions such as Wav2Vec2 embeddings and ONNX edge deployment."
    )

    prs.save(out_path)
    print(f"[Presentation] Saved {total_slides}-slide deck to {out_path}")
    return out_path


if __name__ == "__main__":
    build_presentation()
