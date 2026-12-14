"""Build a 13-slide widescreen PowerPoint presentation directly from SQLite and exported figures."""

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
from db.queries import get_table_counts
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
        p.line_spacing = 1.20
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
    """Generate docs/Project24_Presentation.pptx (13 slides) using live SQLite metrics and figures."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    er_png = generate_er_diagram_png()
    if not (FIGURES_DIR / "benchmark_comparison.png").exists() or not (FIGURES_DIR / "shap_top_features.png").exists():
        generate_figures()

    counts, runs = _load_live_metrics()
    out_path = DOCS_DIR / "Project24_Presentation.pptx"

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]
    total_slides = 13

    run_map = {(r.domain, r.split_strategy, r.model_name): r for r in runs}

    def _fmt_pct(val: float) -> str:
        return f"{val * 100:.2f}%"

    # =========================================================================
    # SLIDE 1: Title Slide
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    _set_bg(s1, C_BG)
    _add_rect(s1, 0.75, 0.75, 0.08, 3.35, fill_color=C_ACCENT, border_color=None)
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
        s1, 1.05, 2.85, 11.0, 0.55,
        "Dual-domain audio classification with SQLite, Explainable AI, and Streamlit.",
        font_size=16, color=C_MUTED,
    )
    _add_textbox(
        s1, 1.05, 3.60, 11.0, 0.40,
        "Data: MIMII Pump & RAVDESS  |  Python, SQLite, PyTorch, Streamlit",
        font_size=11, color=C_LIGHT_INK, font_name=FONT_MONO,
    )

    kpis = [
        (f"{counts['audio_samples']:,}", "Audio Clips", "912 Pump + 1,440 Speech"),
        ("111 + 3-Ch", "Audio Features", "Tabular + 3-Ch Mel Map"),
        (f"{counts['model_runs']}", "Model Runs", "6 Algorithm Families"),
        ("SHAP + CAM", "Explainable AI", "Live Streamlit App"),
    ]
    for i, (val, lbl, sub) in enumerate(kpis):
        cx = 0.75 + i * 3.02
        _add_rect(s1, cx, 4.85, 2.82, 1.80, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
        _add_rect(s1, cx, 4.85, 2.82, 0.06, fill_color=C_ACCENT if i == 0 else C_INK, border_color=None)
        _add_textbox(s1, cx + 0.18, 5.06, 2.46, 0.55, val, font_size=24, bold=True, color=C_INK, font_name=FONT_MONO)
        _add_textbox(s1, cx + 0.18, 5.68, 2.46, 0.35, lbl, font_size=13, bold=True, color=C_INK)
        _add_textbox(s1, cx + 0.18, 6.06, 2.46, 0.38, sub, font_size=10.5, color=C_MUTED)

    _set_notes(
        s1,
        "Introduce Project #24: a dual-domain audio intelligence system for MIMII industrial pump fault detection "
        "and RAVDESS English speech emotion recognition, powered by SQLite, 6 model families, SHAP + Grad-CAM, and Streamlit."
    )

    # =========================================================================
    # SLIDE 2: Problem Statement & Project Goals
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s2, "01 / Problem & Scope", "Problem Statement & Project Goals", 2, total_slides)

    _add_rect(s2, 0.65, 1.38, 5.85, 4.10, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s2, 0.65, 1.38, 5.85, 0.07, fill_color=C_ACCENT, border_color=None)
    _add_textbox(s2, 0.90, 1.62, 5.35, 0.38, "Track A: Machine Fault Detection", font_size=16, bold=True, color=C_ACCENT)
    _add_bullets(
        s2, 0.90, 2.15, 5.35, 3.10,
        [
            ("Goal:", "Flag abnormal operation from 10-second pump clips."),
            ("Challenge:", "Factory noise and variation across 4 pumps."),
            ("Evaluation:", "Compare supervised vs. normal-only anomaly models."),
        ],
        font_size=13,
        space_after=12,
    )

    _add_rect(s2, 6.83, 1.38, 5.85, 4.10, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s2, 6.83, 1.38, 5.85, 0.07, fill_color=C_TEAL, border_color=None)
    _add_textbox(s2, 7.08, 1.62, 5.35, 0.38, "Track B: Speech Emotion Recognition", font_size=16, bold=True, color=C_TEAL)
    _add_bullets(
        s2, 7.08, 2.15, 5.35, 3.10,
        [
            ("Goal:", "Classify English speech into 8 emotion classes."),
            ("Challenge:", "Pitch, tone, and delivery vary across speakers."),
            ("Evaluation:", "Test both a standard split and 4 unseen speakers."),
        ],
        font_size=13,
        space_after=12,
    )

    _add_rect(s2, 0.65, 5.72, 12.03, 1.05, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s2, 0.65, 5.72, 0.08, 1.05, fill_color=C_INK, border_color=None)
    _add_bullets(
        s2, 0.92, 5.95, 11.55, 0.65,
        [("Core Deliverables:", "Python + SQLite pipeline, 6 algorithm families compared, SHAP + Grad-CAM explanations, and a live Streamlit dashboard.")],
        font_size=12.5,
        space_after=0,
    )

    _set_notes(
        s2,
        "Summarize the two parallel tasks (industrial pump fault detection and 8-class speech emotion recognition) "
        "plus the unified engineering deliverables built around SQLite, explainability, and Streamlit."
    )

    # =========================================================================
    # SLIDE 3: Tools Used & Why We Chose Them
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s3, "02 / Tools & Stack", "Tools Used & Why We Chose Them", 3, total_slides)

    _add_table(
        s3, 0.65, 1.42, 12.03, 5.20,
        headers=["Tool Group", "Role", "Why We Chose It"],
        rows=[
            ["Python 3.12 + librosa", "Audio processing", "Load WAVs and extract pitch, MFCCs, and Mel-spectrograms."],
            ["SQLite + SQLAlchemy", "Relational storage", "Store clips, 111 features, metrics, and predictions in one portable file."],
            ["scikit-learn + XGBoost", "Classical ML", "Tune SVM, Random Forest, XGBoost, and anomaly detectors."],
            ["PyTorch + ResNet18", "Deep learning", "Fine-tune a pretrained 2D-CNN on spectrograms with MPS acceleration."],
            ["SHAP + Streamlit + Plotly", "XAI & Live UI", "Explain model decisions and test live audio recordings interactively."],
        ],
        col_widths=[2.90, 2.30, 6.83],
        font_size=12,
        right_align_from=3,
    )

    _set_notes(
        s3,
        "Walk through the five grouped layers of our stack: Python/librosa audio DSP, SQLite relational storage, "
        "scikit-learn/XGBoost tabular models, PyTorch ResNet18 deep learning, and SHAP + Streamlit interactive UX."
    )

    # =========================================================================
    # SLIDE 4: Datasets & Splits
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s4, "03 / Datasets", "Where We Got the Data & Splits", 4, total_slides)

    dataset_cards = [
        {
            "x": 0.65,
            "bar": C_ACCENT,
            "title": "MIMII Industrial Pump",
            "sub": "Zenodo 3678171  |  doi:10.5281/zenodo.3678171",
            "bullets": [
                ("912 clips:", "456 normal and 456 anomalous across 4 pumps (00, 02, 04, 06)."),
                ("Audio format:", "10-second mono WAVs at 16 kHz, keeping full pump texture."),
                ("Split setup:", "70/15/15 stratified; normal-only models fit on 319 normal clips."),
            ],
            "stats": [("Train", "638"), ("Val", "137"), ("Test", "137")],
        },
        {
            "x": 6.83,
            "bar": C_TEAL,
            "title": "RAVDESS English Speech",
            "sub": "Zenodo 1188976  |  doi:10.5281/zenodo.1188976",
            "bullets": [
                ("1,440 clips:", "24 actors speaking across 8 balanced emotion labels."),
                ("Audio format:", "Silence-trimmed 3-second mono WAVs at 16 kHz."),
                ("Split setup:", "Standard 70/15/15 plus speaker-independent test on unseen Actors 21–24."),
            ],
            "stats": [("Train", "1,008"), ("Val", "216"), ("Test", "216")],
        },
    ]

    for card in dataset_cards:
        x = card["x"]
        _add_rect(s4, x, 1.38, 5.85, 5.38, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
        _add_rect(s4, x, 1.38, 5.85, 0.07, fill_color=card["bar"], border_color=None)
        _add_textbox(s4, x + 0.25, 1.58, 5.35, 0.36, card["title"], font_size=16, bold=True, color=C_INK)
        _add_textbox(s4, x + 0.25, 1.94, 5.35, 0.28, card["sub"], font_size=9.5, bold=True, color=card["bar"], font_name=FONT_MONO)
        _add_bullets(s4, x + 0.25, 2.34, 5.35, 2.85, card["bullets"], font_size=12.5, space_after=11)

        for i, (slbl, sval) in enumerate(card["stats"]):
            sx = x + 0.25 + i * 1.835
            _add_rect(s4, sx, 5.45, 1.68, 1.05, fill_color=C_ROW_ALT, border_color=C_BORDER, rounded=True)
            _add_textbox(s4, sx + 0.10, 5.58, 1.48, 0.44, sval, font_size=19, bold=True, color=C_INK, font_name=FONT_MONO, align=PP_ALIGN.CENTER)
            _add_textbox(s4, sx + 0.10, 6.06, 1.48, 0.30, slbl, font_size=10.5, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)

    _set_notes(
        s4,
        "Both datasets are open-source Zenodo benchmarks. Note how MIMII Pump preserves full 10s recordings while RAVDESS "
        "uses silence-trimmed 3s clips plus a strict unseen-speaker split (Actors 21-24)."
    )

    # =========================================================================
    # SLIDE 5: End-to-End Pipeline & SQLite Schema
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s5, "04 / Architecture & Database", "End-to-End Pipeline & SQLite Schema", 5, total_slides)

    stages = [
        ("1. Fetch", "Zenodo WAVs", C_INK),
        ("2. SQLite", "audio_samples", C_ACCENT),
        ("3. Features", "111 + 3-Ch Map", C_TEAL),
        ("4. Train", "6 Model Families", C_ACCENT),
        ("5. XAI & UI", "SHAP + Streamlit", C_INK),
    ]
    for i, (st_title, st_body, st_col) in enumerate(stages):
        sx = 0.65 + i * 2.478
        _add_rect(s5, sx, 1.36, 2.12, 1.18, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
        _add_rect(s5, sx, 1.36, 2.12, 0.38, fill_color=st_col, border_color=None)
        _add_textbox(s5, sx + 0.08, 1.39, 1.96, 0.32, st_title, font_size=10.5, bold=True, color=C_CARD, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        _add_textbox(s5, sx + 0.10, 1.82, 1.92, 0.62, st_body, font_size=11, color=C_MUTED, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        if i < len(stages) - 1:
            _add_textbox(s5, sx + 2.14, 1.76, 0.32, 0.40, "->", font_size=14, bold=True, color=C_LIGHT_INK, font_name=FONT_MONO, align=PP_ALIGN.CENTER)

    _add_rect(s5, 0.65, 2.76, 7.55, 4.05, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_picture_fit(s5, er_png, 0.80, 2.90, 7.25, 3.77)

    _add_rect(s5, 8.42, 2.76, 4.26, 4.05, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s5, 8.42, 2.76, 4.26, 0.07, fill_color=C_ACCENT, border_color=None)
    _add_textbox(s5, 8.66, 2.98, 3.78, 0.36, "SQLite Highlights", font_size=15, bold=True, color=C_ACCENT)
    _add_bullets(
        s5, 8.66, 3.46, 3.78, 3.15,
        [
            ("4 Linked Tables:", "Samples, 111 features, model runs, and predictions."),
            ("Consistent Splits:", "Every model trains and tests on identical database splits."),
            ("SQL Explorer:", "Read-only SELECT/WITH queries and CSV export in the dashboard."),
        ],
        font_size=12,
        space_after=13,
    )

    _set_notes(
        s5,
        "Walk top-to-bottom from Zenodo ingestion into SQLite to feature computation, training, and interactive inference. "
        "The ER diagram shows strict foreign-key links across all 4 tables."
    )

    # =========================================================================
    # SLIDE 6: Two Audio Representations
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s6, "05 / Feature Engineering", "Two Audio Representations", 6, total_slides)

    _add_rect(s6, 0.65, 1.38, 5.85, 5.38, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s6, 0.65, 1.38, 5.85, 0.07, fill_color=C_ACCENT, border_color=None)
    _add_textbox(s6, 0.90, 1.60, 5.35, 0.40, "111 Tabular Features (Classical ML)", font_size=16, bold=True, color=C_ACCENT)
    _add_bullets(
        s6, 0.90, 2.18, 5.35, 4.30,
        [
            ("MFCCs & Deltas (80):", "Overall timbre and how tone shifts over time."),
            ("Chroma & Contrast (19):", "Harmonic energy and spectral peaks vs. valleys."),
            ("YIN Pitch F0 (4):", "Mean, spread, minimum, and maximum pitch."),
            ("Energy & Brightness (8):", "Loudness (RMS), centroid, bandwidth, rolloff, ZCR."),
        ],
        font_size=12.5,
        space_after=14,
    )

    _add_rect(s6, 6.83, 1.38, 5.85, 5.38, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s6, 6.83, 1.38, 5.85, 0.07, fill_color=C_TEAL, border_color=None)
    _add_textbox(s6, 7.08, 1.60, 5.35, 0.40, "3-Channel Spectrogram (ResNet18 CNN)", font_size=16, bold=True, color=C_TEAL)
    _add_bullets(
        s6, 7.08, 2.18, 5.35, 4.30,
        [
            ("Channel 1 (Log-Mel):", "Sound energy across 64 Mel bands × 128 time frames."),
            ("Channel 2 (Delta):", "How quickly spectral energy changes over time."),
            ("Channel 3 (Delta-Delta):", "Acceleration of spectral changes."),
            ("Why Both?", "Tabular features summarize a clip; spectrograms keep timing."),
        ],
        font_size=12.5,
        space_after=14,
    )

    _set_notes(
        s6,
        "Explain why we maintain two representations: 111 summary statistics favor stationary pump frequencies and tree/kernel models, "
        "while 3-channel Log-Mel spectrograms preserve temporal prosody for ResNet18."
    )

    # =========================================================================
    # SLIDE 7: Which Algorithms We Used & Why
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s7, "06 / Algorithms", "Which Algorithms We Used & Why", 7, total_slides)

    _add_table(
        s7, 0.65, 1.42, 12.03, 5.25,
        headers=["Algorithm", "Input", "Why We Chose It", "Observed Strength"],
        rows=[
            ["Calibrated SVM (RBF)", "111 scaled features", "Learns nonlinear boundaries with calibrated probabilities.", "Best Pump AUC: 96.74%"],
            ["Random Forest", "111 features", "Robust tree ensemble with native SHAP explanations.", "Best Pump Acc: 89.78%"],
            ["XGBoost", "111 features", "Boosted trees capturing nonlinear feature interactions.", "86.86% Pump / 64.35% Speech"],
            ["ResNet18 2D-CNN", "3 × 64 × 128 map", "Pretrained CNN learning time–frequency emotion cues.", "Best Speech: 79.63% / 97.05% AUC"],
            ["One-Class SVM", "Normal clips only", "Fits a boundary around normal pump sounds.", "61.87% ROC-AUC"],
            ["Isolation Forest", "Normal clips only", "Flags unusual sounds without needing fault labels.", "58.39% Accuracy"],
        ],
        col_widths=[2.35, 2.05, 4.45, 3.18],
        font_size=11,
        right_align_from=4,
    )

    _set_notes(
        s7,
        "Compare the 6 algorithm families tested: 3 classical supervised models (SVM, Random Forest, XGBoost), "
        "1 pretrained CNN (ResNet18), and 2 normal-only anomaly detectors (One-Class SVM, Isolation Forest)."
    )

    # =========================================================================
    # SLIDE 8: How We Optimized Model Performance
    # =========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s8, "07 / Optimization", "How We Optimized Model Performance", 8, total_slides)

    opt_cards = [
        ("1. Better Features", C_ACCENT, "Expanded 68 → 111 features (deltas + YIN pitch) and stacked 3-channel Log-Mel maps."),
        ("2. Tuning & Calibration", C_TEAL, "5-fold GridSearchCV optimizing macro F1, balanced weights, and SVM probability calibration."),
        ("3. Transfer Learning", C_INK, "Upgraded scratch CNN to pretrained ResNet18 with SpecAugment, time-shift, AdamW, and cosine LR."),
    ]
    for i, (otitle, ocol, obody) in enumerate(opt_cards):
        cx = 0.65 + i * 4.11
        _add_rect(s8, cx, 1.38, 3.81, 2.25, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
        _add_rect(s8, cx, 1.38, 3.81, 0.07, fill_color=ocol, border_color=None)
        _add_textbox(s8, cx + 0.22, 1.56, 3.37, 0.36, otitle, font_size=14.5, bold=True, color=C_INK)
        _add_textbox(s8, cx + 0.22, 2.02, 3.37, 1.42, obody, font_size=12, color=C_MUTED)

    _add_textbox(s8, 0.65, 3.82, 12.03, 0.30, "Before vs. After Optimization (Held-Out Test Set)", font_size=13, bold=True, color=C_INK)
    _add_table(
        s8, 0.65, 4.16, 12.03, 2.60,
        headers=["Domain", "Model", "v1 Baseline", "v2 Optimized", "Net Gain"],
        rows=[
            ["MIMII Pump", "SVM (RBF)", "81.02% Acc / 91.99% AUC", "89.05% Acc / 96.74% AUC", "+8.03 pp Acc"],
            ["MIMII Pump", "Random Forest", "86.13% Acc / 95.16% AUC", "89.78% Acc / 95.79% AUC", "+3.65 pp Acc"],
            ["RAVDESS", "SVM (RBF)", "66.67% Acc / 95.13% AUC", "69.91% Acc / 92.18% AUC", "+3.24 pp Acc"],
            ["RAVDESS", "2D-CNN", "52.78% Acc (Scratch)", "79.63% Acc (ResNet18)", "+26.85 pp Acc"],
        ],
        col_widths=[1.95, 1.85, 2.85, 2.88, 2.50],
        font_size=11,
        right_align_from=4,
    )

    _set_notes(
        s8,
        "Highlight our iterative ML engineering improvements: richer acoustic features, 5-fold macro-F1 GridSearchCV with SVM calibration, "
        "and replacing the scratch CNN with ResNet18 + SpecAugment (+26.85 pp on RAVDESS)."
    )

    # =========================================================================
    # SLIDE 9: Benchmark Results
    # =========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s9, "08 / Benchmark Results", "Supervised Performance Across Both Domains", 9, total_slides)

    _add_rect(s9, 0.65, 1.38, 7.05, 5.38, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_picture_fit(s9, FIGURES_DIR / "benchmark_comparison.png", 0.80, 1.53, 6.75, 5.08)

    mf_rf = run_map.get(("machine_fault", "stratified", "RandomForest"))
    mf_svm = run_map.get(("machine_fault", "stratified", "SVM"))
    se_cnn = run_map.get(("speech_emotion", "stratified", "2D-CNN"))

    _add_rect(s9, 7.92, 1.38, 4.76, 1.82, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s9, 7.92, 1.38, 0.08, 1.82, fill_color=C_ACCENT, border_color=None)
    _add_textbox(s9, 8.15, 1.52, 4.35, 0.34, "Top Performers", font_size=14, bold=True, color=C_ACCENT)
    _add_bullets(
        s9, 8.15, 1.92, 4.35, 1.15,
        [
            ("Pump Fault:", f"Random Forest {_fmt_pct(mf_rf.accuracy)} Acc · SVM {_fmt_pct(mf_svm.roc_auc)} AUC."),
            ("Speech Emotion:", f"ResNet18 {_fmt_pct(se_cnn.accuracy)} Acc · {_fmt_pct(se_cnn.roc_auc)} Macro AUC."),
        ],
        font_size=11.5,
        space_after=8,
    )

    comp_rows = []
    for m_name in ("RandomForest", "SVM", "XGBoost", "2D-CNN"):
        rm = run_map.get(("machine_fault", "stratified", m_name))
        rs = run_map.get(("speech_emotion", "stratified", m_name))
        m_str = f"{_fmt_pct(rm.accuracy)} / {_fmt_pct(rm.roc_auc)}" if rm else "-"
        s_str = f"{_fmt_pct(rs.accuracy)} / {_fmt_pct(rs.roc_auc)}" if rs else "-"
        comp_rows.append([m_name, m_str, s_str])

    _add_table(
        s9, 7.92, 3.42, 4.76, 3.34,
        headers=["Model", "Pump Acc / AUC", "Speech Acc / AUC"],
        rows=comp_rows,
        col_widths=[1.46, 1.65, 1.65],
        font_size=10,
        right_align_from=1,
    )

    _set_notes(
        s9,
        "Present the held-out supervised results queried directly from SQLite. Random Forest and SVM lead on stationary pump fault detection, "
        "whereas ResNet18 dominates 8-class emotional speech."
    )

    # =========================================================================
    # SLIDE 10: Harder Tests (Unseen Speakers & Normal-Only Baselines)
    # =========================================================================
    s10 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s10, "09 / Harder Tests", "Unseen Speakers & Normal-Only Baselines", 10, total_slides)

    _add_rect(s10, 0.65, 1.38, 5.85, 3.95, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s10, 0.65, 1.38, 5.85, 0.07, fill_color=C_ACCENT, border_color=None)
    _add_textbox(s10, 0.90, 1.56, 5.35, 0.36, "RAVDESS: Unseen Actors (21–24)", font_size=15, bold=True, color=C_ACCENT)

    spk_rows = []
    for m_name in ("2D-CNN", "SVM", "XGBoost", "RandomForest"):
        r_std = run_map.get(("speech_emotion", "stratified", m_name))
        r_spk = run_map.get(("speech_emotion", "speaker_independent", m_name))
        spk_rows.append([
            m_name,
            _fmt_pct(r_std.accuracy) if r_std else "-",
            _fmt_pct(r_spk.accuracy) if r_spk else "-",
            _fmt_pct(r_spk.roc_auc) if r_spk else "-",
        ])
    _add_table(
        s10, 0.90, 2.04, 5.35, 3.05,
        headers=["Model", "Standard", "Unseen", "Unseen AUC"],
        rows=spk_rows,
        col_widths=[1.55, 1.25, 1.25, 1.30],
        font_size=10.5,
        right_align_from=1,
    )

    _add_rect(s10, 6.83, 1.38, 5.85, 3.95, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s10, 6.83, 1.38, 5.85, 0.07, fill_color=C_TEAL, border_color=None)
    _add_textbox(s10, 7.08, 1.56, 5.35, 0.36, "MIMII Pump: Supervised vs. Normal-Only", font_size=15, bold=True, color=C_TEAL)

    unsup_rows = []
    for m_name, mode, strat in [
        ("RandomForest", "Supervised", "stratified"),
        ("SVM", "Supervised", "stratified"),
        ("IsolationForest", "Normal-Only", "unsupervised_normal_only"),
        ("OneClassSVM", "Normal-Only", "unsupervised_normal_only"),
    ]:
        rr = run_map.get(("machine_fault", strat, m_name))
        unsup_rows.append([
            m_name,
            mode,
            _fmt_pct(rr.accuracy) if rr else "-",
            _fmt_pct(rr.roc_auc) if rr else "-",
        ])
    _add_table(
        s10, 7.08, 2.04, 5.35, 3.05,
        headers=["Model", "Mode", "Acc", "AUC"],
        rows=unsup_rows,
        col_widths=[1.75, 1.40, 1.10, 1.10],
        font_size=10.5,
        right_align_from=2,
    )

    se_cnn_spk = run_map.get(("speech_emotion", "speaker_independent", "2D-CNN"))
    mf_iso = run_map.get(("machine_fault", "unsupervised_normal_only", "IsolationForest"))
    mf_ocsvm = run_map.get(("machine_fault", "unsupervised_normal_only", "OneClassSVM"))

    _add_rect(s10, 0.65, 5.55, 12.03, 1.22, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s10, 0.65, 5.55, 0.08, 1.22, fill_color=C_INK, border_color=None)
    _add_bullets(
        s10, 0.92, 5.70, 11.50, 0.96,
        [
            ("Unseen Speakers:", f"ResNet18 reached {_fmt_pct(se_cnn_spk.accuracy)} Acc ({_fmt_pct(se_cnn_spk.roc_auc)} AUC), beating classical models by 17+ pp."),
            ("Without Fault Labels:", f"Normal-only models reach {mf_ocsvm.accuracy*100:.0f}–{mf_iso.accuracy*100:.0f}% Acc, showing the clear value of labeled anomalies."),
        ],
        font_size=11.5,
        space_after=6,
    )

    _set_notes(
        s10,
        "Discuss real-world generalization tests: speaker-independent evaluation on unseen Actors 21-24 for RAVDESS, "
        "and normal-only unsupervised anomaly detection baselines on MIMII Pump."
    )

    # =========================================================================
    # SLIDE 11: Explainable AI (SHAP & Grad-CAM)
    # =========================================================================
    s11 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s11, "10 / Explainable AI", "Why Models Predict What They Do", 11, total_slides)

    _add_rect(s11, 0.65, 1.38, 8.10, 5.38, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_picture_fit(s11, FIGURES_DIR / "shap_top_features.png", 0.80, 1.53, 7.80, 5.08)

    _add_rect(s11, 8.95, 1.38, 3.73, 5.38, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s11, 8.95, 1.38, 3.73, 0.07, fill_color=C_ACCENT, border_color=None)
    _add_textbox(s11, 9.18, 1.60, 3.27, 0.38, "SHAP & Grad-CAM Insights", font_size=15.5, bold=True, color=C_ACCENT)
    _add_bullets(
        s11, 9.18, 2.15, 3.27, 4.35,
        [
            ("Pump Faults (SHAP):", "Peak pitch (pitch_f0_max) and mid-band MFCCs drive anomaly alerts."),
            ("Speech Emotions (SHAP):", "MFCC timbre (mfcc_2, mfcc_5) and pitch spread (pitch_f0_std) matter most."),
            ("ResNet18 (Grad-CAM):", "Highlights the exact time–frequency regions behind each CNN decision in the app."),
        ],
        font_size=12,
        space_after=14,
    )

    _set_notes(
        s11,
        "Show global SHAP feature importance side by side for both domains cleanly, paired with how Grad-CAM "
        "explains individual ResNet18 predictions inside the Streamlit app."
    )

    # =========================================================================
    # SLIDE 12: Live Interface (Streamlit Dashboard)
    # =========================================================================
    s12 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s12, "11 / Live Interface", "Interactive Streamlit Dashboard", 12, total_slides)

    _add_rect(s12, 0.65, 1.38, 8.25, 5.38, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_picture_fit(s12, FIGURES_DIR / "ui_benchmarks.png", 0.77, 1.50, 8.01, 5.14)

    _add_rect(s12, 9.10, 1.38, 3.58, 5.38, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s12, 9.10, 1.38, 3.58, 0.07, fill_color=C_TEAL, border_color=None)
    _add_textbox(s12, 9.32, 1.60, 3.14, 0.38, "4 Interactive Views", font_size=15.5, bold=True, color=C_TEAL)
    _add_bullets(
        s12, 9.32, 2.15, 3.14, 4.35,
        [
            ("Analyze:", "Test held-out clips, WAV uploads, or live mic input with SHAP & Grad-CAM."),
            ("Benchmarks:", "Compare models, ROC curves, confusion matrices, and learning curves."),
            ("Database:", "Run read-only SQL queries and export CSVs."),
            ("Architecture:", "View the ER diagram and regenerate report figures."),
        ],
        font_size=11.5,
        space_after=12,
    )

    _set_notes(
        s12,
        "Showcase the live Streamlit dashboard screenshot (Benchmarks view) and briefly explain all four interactive tabs."
    )

    # =========================================================================
    # SLIDE 13: Key Takeaways & Future Work
    # =========================================================================
    s13 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s13, "12 / Conclusions", "Key Takeaways & Future Work", 13, total_slides)

    _add_rect(s13, 0.65, 1.38, 5.85, 5.38, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s13, 0.65, 1.38, 5.85, 0.07, fill_color=C_GREEN, border_color=None)
    _add_textbox(s13, 0.90, 1.60, 5.35, 0.38, "Key Takeaways", font_size=16, bold=True, color=C_GREEN)
    _add_bullets(
        s13, 0.90, 2.15, 5.35, 4.35,
        [
            ("Pump Detection:", f"Classical tabular models led — Random Forest {_fmt_pct(mf_rf.accuracy)} Acc, SVM {_fmt_pct(mf_svm.roc_auc)} AUC."),
            ("Speech Emotion:", f"Pretrained ResNet18 led at {_fmt_pct(se_cnn.accuracy)} Acc and {_fmt_pct(se_cnn.roc_auc)} AUC (+26.85 pp over scratch)."),
            ("Generalization:", f"ResNet18 held {_fmt_pct(se_cnn_spk.accuracy)} Acc on unseen speakers, far ahead of classical models."),
            ("Verified Pipeline:", "End-to-end SQLite pipeline, 4/4 pytest checks, and live Streamlit lab."),
        ],
        font_size=12,
        space_after=13,
    )

    _add_rect(s13, 6.83, 1.38, 5.85, 5.38, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s13, 6.83, 1.38, 5.85, 0.07, fill_color=C_ACCENT, border_color=None)
    _add_textbox(s13, 7.08, 1.60, 5.35, 0.38, "Future Work", font_size=16, bold=True, color=C_ACCENT)
    _add_bullets(
        s13, 7.08, 2.15, 5.35, 4.35,
        [
            ("Speech Foundation Models:", "Test Wav2Vec2 or HuBERT for stronger unseen-speaker accuracy."),
            ("More Machines:", "Extend fault detection to fans, sliders, valves, and noisier factories."),
            ("Deep Anomaly Detection:", "Explore spectrogram autoencoders for unlabeled industrial data."),
            ("Edge Deployment:", "Export models to ONNX for low-latency on-device monitoring."),
        ],
        font_size=12,
        space_after=13,
    )

    _set_notes(
        s13,
        "Close with the headline findings across both domains, automated verification summary, and four practical research extensions."
    )

    prs.save(out_path)
    print(f"[Presentation] Saved {total_slides}-slide deck to {out_path}")
    return out_path


if __name__ == "__main__":
    build_presentation()
