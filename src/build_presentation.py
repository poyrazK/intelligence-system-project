"""Build a 10-slide widescreen PowerPoint presentation focused on the best model per pipeline."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.patches as patches
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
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
C_BEST_BLUE_BG = RGBColor(0xDB, 0xEA, 0xFE)
C_BEST_TEAL_BG = RGBColor(0xCC, 0xFB, 0xF1)
C_BEST_GREEN_BG = RGBColor(0xDC, 0xFC, 0xE7)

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
    highlight_rows: Dict[int, Tuple[RGBColor, RGBColor]] | None = None,
    highlight_cells: Dict[Tuple[int, int], Tuple[RGBColor, RGBColor]] | None = None,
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
        data_row_idx = r_idx - 1
        base_bg = C_CARD if r_idx % 2 == 1 else C_ROW_ALT
        row_hl = highlight_rows.get(data_row_idx) if highlight_rows else None
        for c_idx, val in enumerate(row):
            cell_hl = highlight_cells.get((data_row_idx, c_idx)) if highlight_cells else None
            active_hl = cell_hl or row_hl
            bg = active_hl[0] if active_hl else base_bg
            fg = active_hl[1] if active_hl else C_INK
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
            r.font.bold = True if active_hl else (c_idx == 0)
            r.font.color.rgb = fg


def _set_notes(slide, notes_text: str) -> None:
    slide.notes_slide.notes_text_frame.text = notes_text


def generate_best_models_chart_png(run_map: Dict[Tuple[str, str, str], ModelRun]) -> Path:
    """Render a crisp 300-DPI chart showing only the best model per pipeline."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / "best_models_summary.png"

    mf_rf = run_map[("machine_fault", "stratified", "RandomForest")]
    se_std = run_map[("speech_emotion", "stratified", "2D-CNN")]
    se_spk = run_map[("speech_emotion", "speaker_independent", "2D-CNN")]

    groups = [
        ("Pump · Random Forest", mf_rf, ["#1D4ED8", "#3B82F6", "#1E3A8A"], "#EFF6FF", "#1D4ED8"),
        ("Speech · ResNet18\n(Standard)", se_std, ["#0F766E", "#14B8A6", "#115E59"], "#F0FDFA", "#0F766E"),
        ("Speech · ResNet18\n(Unseen Actors)", se_spk, ["#15803D", "#22C55E", "#166534"], "#F0FDF4", "#15803D"),
    ]

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    w = 0.24
    offsets = [-w, 0.0, w]
    x_positions = np.arange(len(groups))

    for g_idx, (label, run_obj, bar_cols, band_col, accent_col) in enumerate(groups):
        ax.axvspan(g_idx - 0.42, g_idx + 0.42, color=band_col, zorder=0)
        vals = [run_obj.accuracy * 100, run_obj.f1_macro * 100, run_obj.roc_auc * 100]
        for dx, val, bcol in zip(offsets, vals, bar_cols):
            ax.bar(g_idx + dx, val, w, color=bcol, zorder=3)
            ax.text(
                g_idx + dx,
                val + 1.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color=accent_col,
                zorder=4,
            )

    ax.set_xticks(x_positions)
    ax.set_xticklabels([g[0] for g in groups], fontsize=10, fontweight="bold", color="#141413")
    ax.set_ylim(0, 112)
    ax.set_ylabel("Held-Out Test Score (%)", fontsize=10, color="#44403C")
    ax.set_title("Best Model Results per Pipeline", fontsize=12.5, fontweight="bold", color="#141413", pad=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D6D3CD")
    ax.spines["bottom"].set_color("#D6D3CD")
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=1)

    legend_handles = [
        Patch(facecolor="#475569", label="Left bar: Accuracy (%)"),
        Patch(facecolor="#94A3B8", label="Middle bar: Macro F1 (%)"),
        Patch(facecolor="#1E293B", label="Right bar: ROC-AUC (%)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower right",
        fontsize=8.2,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E4E2DC",
        framealpha=0.96,
    )

    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def build_presentation() -> Path:
    """Generate docs/Project24_Presentation.pptx (10 slides) focused on the best model per pipeline."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    if not (FIGURES_DIR / "shap_top_features.png").exists():
        generate_figures()

    counts, runs = _load_live_metrics()
    out_path = DOCS_DIR / "Project24_Presentation.pptx"

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]
    total_slides = 10

    run_map = {(r.domain, r.split_strategy, r.model_name): r for r in runs}
    best_chart_png = generate_best_models_chart_png(run_map)

    def _fmt_pct(val: float) -> str:
        return f"{val * 100:.2f}%"

    mf_rf = run_map[("machine_fault", "stratified", "RandomForest")]
    se_cnn = run_map[("speech_emotion", "stratified", "2D-CNN")]
    se_cnn_spk = run_map[("speech_emotion", "speaker_independent", "2D-CNN")]

    # =========================================================================
    # SLIDE 1: Title Slide
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    _set_bg(s1, C_BG)
    _add_rect(s1, 0.75, 1.95, 0.08, 3.45, fill_color=C_ACCENT, border_color=None)
    _add_textbox(
        s1, 1.05, 2.02, 10.5, 0.35,
        "INTRODUCTION TO INTELLIGENT SYSTEMS  |  PROJECT #24",
        font_size=11, bold=True, color=C_ACCENT, font_name=FONT_MONO,
    )
    _add_textbox(
        s1, 1.05, 2.50, 11.4, 1.50,
        "Machine Fault & Speech Emotion Detection\nfrom Audio Signals",
        font_size=40, bold=True, color=C_INK,
    )
    _add_textbox(
        s1, 1.05, 4.18, 11.4, 0.55,
        "Two specialized audio pipelines: Random Forest for pump faults and ResNet18 for speech emotions.",
        font_size=16.5, color=C_MUTED,
    )
    _add_textbox(
        s1, 1.05, 4.92, 11.0, 0.40,
        "MIMII Pump & RAVDESS  |  Python, SQLite, scikit-learn, PyTorch, Streamlit",
        font_size=11.5, color=C_LIGHT_INK, font_name=FONT_MONO,
    )

    _set_notes(
        s1,
        "Introduce Project #24: two specialized audio intelligence pipelines — Random Forest for industrial pump fault detection "
        "and ResNet18 2D-CNN for English speech emotion recognition, backed by SQLite, XAI, and Streamlit."
    )

    # =========================================================================
    # SLIDE 2: Problem Statement & Project Goals
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s2, "01 / Problem & Scope", "Problem Statement & Project Goals", 2, total_slides)

    _add_rect(s2, 0.65, 1.65, 5.85, 4.75, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s2, 0.65, 1.65, 5.85, 0.07, fill_color=C_ACCENT, border_color=None)
    _add_textbox(s2, 0.90, 1.95, 5.35, 0.42, "Track A: Machine Fault Detection", font_size=18, bold=True, color=C_ACCENT)
    _add_bullets(
        s2, 0.90, 2.65, 5.35, 3.40,
        [
            ("Goal:", "Flag abnormal operation from 10-second pump clips."),
            ("Challenge:", "Factory noise and variation across 4 pumps."),
        ],
        font_size=15,
        space_after=20,
    )

    _add_rect(s2, 6.83, 1.65, 5.85, 4.75, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s2, 6.83, 1.65, 5.85, 0.07, fill_color=C_TEAL, border_color=None)
    _add_textbox(s2, 7.08, 1.95, 5.35, 0.42, "Track B: Speech Emotion Recognition", font_size=18, bold=True, color=C_TEAL)
    _add_bullets(
        s2, 7.08, 2.65, 5.35, 3.40,
        [
            ("Goal:", "Classify English speech into 8 emotion classes."),
            ("Challenge:", "Pitch, tone, and delivery vary across speakers."),
        ],
        font_size=15,
        space_after=20,
    )

    _set_notes(
        s2,
        "Summarize the two parallel tasks: industrial pump fault detection and 8-class speech emotion recognition."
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
            ["scikit-learn", "Random Forest (Pump)", "Train and tune a 5-fold cross-validated tree ensemble on 111 features."],
            ["PyTorch + ResNet18", "2D-CNN (Speech)", "Fine-tune a pretrained CNN on spectrograms with MPS acceleration."],
            ["SHAP + Grad-CAM + Streamlit", "XAI & Live UI", "Explain Random Forest & ResNet18 decisions and test live recordings."],
        ],
        col_widths=[3.10, 2.40, 6.53],
        font_size=12,
        right_align_from=3,
    )

    _set_notes(
        s3,
        "Walk through the five tool groups supporting our two winning pipelines: Python/librosa audio DSP, SQLite storage, "
        "scikit-learn for Random Forest, PyTorch ResNet18 for speech emotion, and SHAP + Grad-CAM + Streamlit."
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
                ("Split setup:", "Balanced 70/15/15 stratified train, validation, and held-out test split."),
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
        "Both datasets are open-source Zenodo benchmarks. MIMII Pump preserves full 10s recordings while RAVDESS "
        "uses silence-trimmed 3s clips plus a strict unseen-speaker test on Actors 21-24."
    )

    # =========================================================================
    # SLIDE 5: Feature Engineering (Per Pipeline)
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s5, "04 / Feature Engineering", "Audio Representations per Pipeline", 5, total_slides)

    _add_rect(s5, 0.65, 1.38, 5.85, 5.38, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s5, 0.65, 1.38, 5.85, 0.07, fill_color=C_ACCENT, border_color=None)
    _add_textbox(s5, 0.90, 1.60, 5.35, 0.40, "111 Tabular Features → Random Forest (Pump)", font_size=15, bold=True, color=C_ACCENT)
    _add_bullets(
        s5, 0.90, 2.18, 5.35, 4.30,
        [
            ("MFCCs & Deltas (80):", "Overall timbre and how tone shifts over time."),
            ("Chroma & Contrast (19):", "Harmonic energy and spectral peaks vs. valleys."),
            ("YIN Pitch F0 (4):", "Mean, spread, minimum, and maximum pitch."),
            ("Energy & Brightness (8):", "Loudness (RMS), centroid, bandwidth, rolloff, ZCR."),
        ],
        font_size=12.5,
        space_after=14,
    )

    _add_rect(s5, 6.83, 1.38, 5.85, 5.38, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s5, 6.83, 1.38, 5.85, 0.07, fill_color=C_TEAL, border_color=None)
    _add_textbox(s5, 7.08, 1.60, 5.35, 0.40, "3-Channel Spectrogram → ResNet18 (Speech)", font_size=15, bold=True, color=C_TEAL)
    _add_bullets(
        s5, 7.08, 2.18, 5.35, 4.30,
        [
            ("Channel 1 (Log-Mel):", "Sound energy across 64 Mel bands × 128 time frames."),
            ("Channel 2 (Delta):", "How quickly spectral energy changes over time."),
            ("Channel 3 (Delta-Delta):", "Acceleration of spectral changes."),
            ("Why Both?", "Summary statistics suit steady pump sound; spectrograms preserve speech timing."),
        ],
        font_size=12.5,
        space_after=14,
    )

    _set_notes(
        s5,
        "Explain how each pipeline matches the acoustic structure of its signal: 111 summary features for steady pump textures "
        "with Random Forest, and 3-channel Log-Mel spectrograms preserving vocal prosody timing for ResNet18."
    )

    # =========================================================================
    # SLIDE 6: Best Model Chosen for Each Pipeline
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s6, "05 / Selected Models", "Best Model Chosen for Each Pipeline", 6, total_slides)

    _add_rect(s6, 0.65, 1.38, 5.85, 5.38, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s6, 0.65, 1.38, 5.85, 0.07, fill_color=C_ACCENT, border_color=None)
    _add_textbox(s6, 0.90, 1.60, 5.35, 0.38, "Pump Fault Pipeline: Random Forest", font_size=16, bold=True, color=C_ACCENT)
    _add_bullets(
        s6, 0.90, 2.12, 5.35, 3.20,
        [
            ("Input:", "111 summary acoustic features extracted from each 10s pump clip."),
            ("Why Random Forest:", "Captures nonlinear spectral thresholds cleanly and resists steady factory noise."),
            ("Explainability:", "Native TreeSHAP pinpoints the exact pitch and MFCC drivers."),
        ],
        font_size=12.5,
        space_after=13,
    )
    _add_rect(s6, 0.90, 5.55, 5.35, 0.92, fill_color=C_BEST_BLUE_BG, border_color=C_ACCENT, border_pt=1.2, rounded=True)
    _add_textbox(
        s6, 0.98, 5.65, 5.19, 0.72,
        f"{_fmt_pct(mf_rf.accuracy)} Acc  ·  {_fmt_pct(mf_rf.f1_macro)} Macro F1  ·  {_fmt_pct(mf_rf.roc_auc)} ROC-AUC",
        font_size=12.5,
        bold=True,
        color=C_ACCENT,
        font_name=FONT_MONO,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    _add_rect(s6, 6.83, 1.38, 5.85, 5.38, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s6, 6.83, 1.38, 5.85, 0.07, fill_color=C_TEAL, border_color=None)
    _add_textbox(s6, 7.08, 1.60, 5.35, 0.38, "Speech Emotion Pipeline: ResNet18 2D-CNN", font_size=16, bold=True, color=C_TEAL)
    _add_bullets(
        s6, 7.08, 2.12, 5.35, 3.20,
        [
            ("Input:", "3-channel Log-Mel + Delta + Delta-Delta spectrogram (3 × 64 × 128)."),
            ("Why ResNet18:", "Pretrained 2D convolutions capture pitch contours and emotion timing across speech."),
            ("Explainability:", "Grad-CAM highlights the exact time–frequency regions behind each prediction."),
        ],
        font_size=12.5,
        space_after=13,
    )
    _add_rect(s6, 7.08, 5.55, 5.35, 0.92, fill_color=C_BEST_TEAL_BG, border_color=C_TEAL, border_pt=1.2, rounded=True)
    _add_textbox(
        s6, 7.16, 5.65, 5.19, 0.72,
        f"{_fmt_pct(se_cnn.accuracy)} Acc  ·  {_fmt_pct(se_cnn.f1_macro)} Macro F1  ·  {_fmt_pct(se_cnn.roc_auc)} Macro AUC",
        font_size=12.5,
        bold=True,
        color=C_TEAL,
        font_name=FONT_MONO,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    _set_notes(
        s6,
        "Present the single chosen best model per track cleanly: Random Forest on 111 features for industrial pumps, "
        "and transfer-learned ResNet18 on 3-channel spectrograms for spoken emotions."
    )

    # =========================================================================
    # SLIDE 7: Optimization of Both Winning Models
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s7, "06 / Optimization", "How We Optimized Both Winning Models", 7, total_slides)

    _add_rect(s7, 0.65, 1.38, 5.85, 2.45, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s7, 0.65, 1.38, 5.85, 0.07, fill_color=C_ACCENT, border_color=None)
    _add_textbox(s7, 0.90, 1.58, 5.35, 0.36, "Optimizing Random Forest (Pump)", font_size=15, bold=True, color=C_ACCENT)
    _add_textbox(
        s7, 0.90, 2.04, 5.35, 1.55,
        "Expanded from 68 to 111 acoustic features (adding deltas, YIN pitch, and spectral contrast) "
        "and tuned tree depth, splits, and estimators via 5-fold macro-F1 GridSearchCV.",
        font_size=12.5,
        color=C_MUTED,
    )

    _add_rect(s7, 6.83, 1.38, 5.85, 2.45, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s7, 6.83, 1.38, 5.85, 0.07, fill_color=C_TEAL, border_color=None)
    _add_textbox(s7, 7.08, 1.58, 5.35, 0.36, "Optimizing ResNet18 (Speech)", font_size=15, bold=True, color=C_TEAL)
    _add_textbox(
        s7, 7.08, 2.04, 5.35, 1.55,
        "Replaced a scratch CNN with pretrained ResNet18 fine-tuned using SpecAugment masking, "
        "circular time-shift augmentation, AdamW, label smoothing, and cosine LR decay.",
        font_size=12.5,
        color=C_MUTED,
    )

    _add_textbox(s7, 0.65, 4.02, 12.03, 0.32, "Before vs. After Optimization (Held-Out Test Set)", font_size=13.5, bold=True, color=C_INK)
    _add_table(
        s7, 0.65, 4.38, 12.03, 2.30,
        headers=["Pipeline", "Winning Model", "v1 Baseline", "v2 Optimized", "Net Gain"],
        rows=[
            ["MIMII Pump", "Random Forest", "86.13% Acc / 95.16% AUC", f"{_fmt_pct(mf_rf.accuracy)} Acc / {_fmt_pct(mf_rf.roc_auc)} AUC", "+3.65 pp Acc"],
            ["RAVDESS Speech", "ResNet18 2D-CNN", "52.78% Acc (Scratch)", f"{_fmt_pct(se_cnn.accuracy)} Acc (ResNet18)", "+26.85 pp Acc"],
        ],
        col_widths=[2.00, 2.15, 2.85, 2.93, 2.10],
        font_size=11.5,
        right_align_from=4,
        highlight_cells={
            (0, 4): (C_BEST_BLUE_BG, C_ACCENT),
            (1, 4): (C_BEST_GREEN_BG, C_GREEN),
        },
    )

    _set_notes(
        s7,
        "Show the exact before/after gains for each pipeline's final model: richer acoustic features + GridSearchCV for Random Forest "
        "(+3.65 pp), and transfer learning + SpecAugment for ResNet18 (+26.85 pp)."
    )

    # =========================================================================
    # SLIDE 8: Best Model Performance Across Both Pipelines
    # =========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s8, "07 / Final Results", "Best Model Performance Across Both Pipelines", 8, total_slides)

    _add_rect(s8, 0.65, 1.38, 7.15, 5.38, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_picture_fit(s8, best_chart_png, 0.80, 1.53, 6.85, 5.08)

    _add_table(
        s8, 8.00, 1.38, 4.68, 3.20,
        headers=["Pipeline", "Acc", "F1", "AUC"],
        rows=[
            ["Pump · Random Forest", _fmt_pct(mf_rf.accuracy), _fmt_pct(mf_rf.f1_macro), _fmt_pct(mf_rf.roc_auc)],
            ["Speech · ResNet18 (Std)", _fmt_pct(se_cnn.accuracy), _fmt_pct(se_cnn.f1_macro), _fmt_pct(se_cnn.roc_auc)],
            ["Speech · ResNet18 (Unseen)", _fmt_pct(se_cnn_spk.accuracy), _fmt_pct(se_cnn_spk.f1_macro), _fmt_pct(se_cnn_spk.roc_auc)],
        ],
        col_widths=[1.88, 0.90, 0.90, 1.00],
        font_size=10,
        right_align_from=1,
        highlight_rows={
            0: (C_BEST_BLUE_BG, C_ACCENT),
            1: (C_BEST_TEAL_BG, C_TEAL),
            2: (C_BEST_GREEN_BG, C_GREEN),
        },
    )

    _add_rect(s8, 8.00, 4.78, 4.68, 1.98, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s8, 8.00, 4.78, 0.08, 1.98, fill_color=C_ACCENT, border_color=None)
    _add_textbox(s8, 8.22, 4.92, 4.30, 0.34, "Headline Results", font_size=13.5, bold=True, color=C_ACCENT)
    _add_bullets(
        s8, 8.22, 5.32, 4.30, 1.30,
        [
            ("Pump (RF):", f"{_fmt_pct(mf_rf.accuracy)} Acc and {_fmt_pct(mf_rf.roc_auc)} ROC-AUC on held-out clips."),
            ("Speech (ResNet18):", f"{_fmt_pct(se_cnn.accuracy)} Acc overall; {_fmt_pct(se_cnn_spk.accuracy)} on unseen speakers."),
        ],
        font_size=11.5,
        space_after=8,
    )

    _set_notes(
        s8,
        "Present the final held-out results for both pipelines from SQLite, including how ResNet18 generalizes to "
        "completely unseen speakers (Actors 21-24)."
    )

    # =========================================================================
    # SLIDE 9: Explainable AI (SHAP & Grad-CAM)
    # =========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s9, "08 / Explainable AI", "Why Our Models Predict What They Do", 9, total_slides)

    _add_rect(s9, 0.65, 1.38, 8.10, 5.38, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_picture_fit(s9, FIGURES_DIR / "shap_top_features.png", 0.80, 1.53, 7.80, 5.08)

    _add_rect(s9, 8.95, 1.38, 3.73, 5.38, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s9, 8.95, 1.38, 3.73, 0.07, fill_color=C_ACCENT, border_color=None)
    _add_textbox(s9, 9.18, 1.60, 3.27, 0.38, "SHAP & Grad-CAM Insights", font_size=15.5, bold=True, color=C_ACCENT)
    _add_bullets(
        s9, 9.18, 2.15, 3.27, 4.35,
        [
            ("Pump Faults (Random Forest):", "TreeSHAP shows peak pitch (pitch_f0_max) and mid-band MFCCs drive anomaly alerts."),
            ("Speech Emotions (SHAP):", "MFCC timbre (mfcc_2, mfcc_5) and pitch spread (pitch_f0_std) separate emotions."),
            ("ResNet18 (Grad-CAM):", "Highlights the exact time–frequency regions behind each CNN decision in Streamlit."),
        ],
        font_size=12,
        space_after=14,
    )

    _set_notes(
        s9,
        "Show global SHAP feature importance side by side cleanly, paired with how Grad-CAM "
        "explains individual ResNet18 speech emotion predictions in the Streamlit app."
    )

    # =========================================================================
    # SLIDE 10: Key Takeaways & Future Work
    # =========================================================================
    s10 = prs.slides.add_slide(blank_layout)
    _add_header_and_footer(s10, "09 / Conclusions", "Key Takeaways & Future Work", 10, total_slides)

    _add_rect(s10, 0.65, 1.38, 5.85, 5.38, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s10, 0.65, 1.38, 5.85, 0.07, fill_color=C_GREEN, border_color=None)
    _add_textbox(s10, 0.90, 1.60, 5.35, 0.38, "Key Takeaways", font_size=16, bold=True, color=C_GREEN)
    _add_bullets(
        s10, 0.90, 2.15, 5.35, 4.35,
        [
            ("Pump Detection:", f"Random Forest achieved {_fmt_pct(mf_rf.accuracy)} Acc and {_fmt_pct(mf_rf.roc_auc)} ROC-AUC on 111 acoustic features."),
            ("Speech Emotion:", f"Pretrained ResNet18 reached {_fmt_pct(se_cnn.accuracy)} Acc and {_fmt_pct(se_cnn.roc_auc)} AUC (+26.85 pp over scratch)."),
            ("Unseen Speakers:", f"ResNet18 held {_fmt_pct(se_cnn_spk.accuracy)} Acc ({_fmt_pct(se_cnn_spk.roc_auc)} AUC) on 4 completely unseen actors."),
            ("Explainable App:", "Verified pipeline with SHAP, Grad-CAM, 4/4 pytest checks, and live Streamlit mic testing."),
        ],
        font_size=12,
        space_after=13,
    )

    _add_rect(s10, 6.83, 1.38, 5.85, 5.38, fill_color=C_CARD, border_color=C_BORDER, rounded=True)
    _add_rect(s10, 6.83, 1.38, 5.85, 0.07, fill_color=C_ACCENT, border_color=None)
    _add_textbox(s10, 7.08, 1.60, 5.35, 0.38, "Future Work", font_size=16, bold=True, color=C_ACCENT)
    _add_bullets(
        s10, 7.08, 2.15, 5.35, 4.35,
        [
            ("Speech Foundation Models:", "Test Wav2Vec2 or HuBERT for stronger unseen-speaker accuracy."),
            ("More Machines:", "Extend fault detection to fans, sliders, valves, and noisier factories."),
            ("Unlabeled Data:", "Explore spectrogram autoencoders for label-free industrial monitoring."),
            ("Edge Deployment:", "Export Random Forest and ResNet18 to ONNX for low-latency on-device alerts."),
        ],
        font_size=12,
        space_after=13,
    )

    _set_notes(
        s10,
        "Close with the core headline results for Random Forest (Pump) and ResNet18 (Speech), "
        "explainability + live app delivery, and four practical extensions."
    )

    prs.save(out_path)
    print(f"[Presentation] Saved {total_slides}-slide deck to {out_path}")
    return out_path


if __name__ == "__main__":
    build_presentation()


if __name__ == "__main__":
    build_presentation()
