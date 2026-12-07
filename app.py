"""Multi-page Streamlit Dashboard for Project #24: Dual-Domain Audio Intelligence System."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import hashlib
import json
import tempfile
import time
from pathlib import Path
from typing import Dict, List

import xgboost  # noqa: F401
import torch

torch.set_num_threads(1)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from db.database import get_session, init_db
from db.models import AudioSample, ModelRun, Prediction
from db.queries import PREBUILT_QUERIES, get_table_counts, run_readonly_sql
from src.config import DOMAINS, FIGURES_DIR, MODELS_DIR, PROJECT_ROOT
from src.generate_report_docs import ER_DIAGRAM_MERMAID, generate_report_artifacts
from src.predict import _MODEL_CACHE, predict_audio

st.set_page_config(
    page_title="Acoustic Lab 24 | Machine Fault & Speech Emotion",
    layout="wide",
    initial_sidebar_state="expanded",
)

EDITORIAL_PALETTE = [
    "#141413",
    "#1D4ED8",
    "#0F766E",
    "#B45309",
    "#6D28D9",
    "#B91C1C",
    "#475569",
    "#0369A1",
]

PLOTLY_CFG = {"displayModeBar": False}

STATUS_COLORS: Dict[str, str] = {
    "normal": "#15803D",
    "anomaly": "#B91C1C",
    "angry": "#B91C1C",
    "calm": "#0F766E",
    "disgust": "#4D7C0F",
    "fearful": "#6D28D9",
    "happy": "#B45309",
    "neutral": "#57534E",
    "sad": "#1D4ED8",
    "surprised": "#BE185D",
}

SIDEBAR_DOMAIN_LABELS: Dict[str, str] = {
    "machine_fault": "Machine Fault · MIMII Pump",
    "speech_emotion": "Speech Emotion · RAVDESS",
}

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #141413;
    }
    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E4E2DC;
    }
    section[data-testid="stSidebar"] .stRadio label p {
        white-space: nowrap;
        font-size: 0.9rem;
    }
    h1, h2, h3 {
        letter-spacing: -0.02em;
        color: #141413;
        font-weight: 600;
    }
    .lab-wordmark {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #57534E;
        padding-bottom: 10px;
        margin-bottom: 12px;
        border-bottom: 1px solid #E4E2DC;
    }
    .page-kicker {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #57534E;
        margin-bottom: 2px;
    }
    .page-title {
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        color: #141413;
        margin: 0 0 4px 0;
    }
    .page-subtitle {
        font-size: 0.92rem;
        color: #57534E;
        margin-bottom: 16px;
    }
    .verdict-strip {
        background: #FFFFFF;
        border: 1px solid #E4E2DC;
        border-radius: 6px;
        padding: 16px 20px;
        margin: 8px 0 14px 0;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 16px;
    }
    .verdict-label-row {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-top: 4px;
    }
    .status-dot {
        width: 9px;
        height: 9px;
        border-radius: 50%;
        display: inline-block;
        flex-shrink: 0;
    }
    .verdict-text {
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #141413;
    }
    .verdict-meta {
        display: flex;
        gap: 20px;
        flex-wrap: wrap;
        align-items: center;
    }
    .meta-cell {
        border-left: 1px solid #E4E2DC;
        padding-left: 16px;
    }
    .meta-k {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #78716C;
    }
    .meta-v {
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 0.92rem;
        font-weight: 600;
        color: #141413;
        margin-top: 2px;
    }
    .model-cell {
        background: #FFFFFF;
        border: 1px solid #E4E2DC;
        border-radius: 6px;
        padding: 12px 14px;
        margin-bottom: 10px;
    }
    .model-name {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #78716C;
    }
    .model-pred-row {
        display: flex;
        align-items: center;
        gap: 8px;
        margin-top: 5px;
    }
    .model-pred {
        font-size: 1.08rem;
        font-weight: 600;
        color: #141413;
    }
    .model-conf {
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 0.82rem;
        color: #57534E;
        margin-top: 3px;
    }
    .xai-note {
        background: #FFFFFF;
        border: 1px solid #E4E2DC;
        border-left: 3px solid #1D4ED8;
        border-radius: 4px;
        padding: 12px 16px;
        font-size: 0.86rem;
        color: #44403C;
        line-height: 1.6;
        margin-top: 8px;
    }
    .xai-note code {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        background: #F4F3EF;
        padding: 1px 5px;
        border-radius: 3px;
        color: #141413;
    }
    .sidebar-meta {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        color: #57534E;
        line-height: 1.65;
        border-top: 1px solid #E4E2DC;
        padding-top: 12px;
        margin-top: 12px;
    }
    .sidebar-meta strong {
        color: #141413;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

init_db()


def _status_color(label: str) -> str:
    return STATUS_COLORS.get(label.lower(), "#1D4ED8")


def _describe_feature(name: str) -> str:
    if name.startswith("mfcc_") and name.endswith("_mean"):
        idx = name.split("_")[1]
        return f"MFCC #{idx} mean (spectral envelope / timbre shape)"
    if name.startswith("mfcc_") and name.endswith("_std"):
        idx = name.split("_")[1]
        return f"MFCC #{idx} std (temporal timbre variability)"
    if name.startswith("delta_mfcc_"):
        idx = name.split("_")[2]
        return f"Delta-MFCC #{idx} (spectral rate of change)"
    if name.startswith("delta2_mfcc_"):
        idx = name.split("_")[2]
        return f"Delta2-MFCC #{idx} (transient spectral acceleration)"
    if name.startswith("chroma_"):
        idx = name.split("_")[1]
        return f"Chroma band #{idx} (harmonic pitch-class energy)"
    if name.startswith("spectral_contrast_"):
        idx = name.split("_")[2]
        return f"Spectral Contrast #{idx} (peak-to-valley energy gap)"
    mapping = {
        "pitch_f0_mean": "Mean fundamental pitch F0 (Hz)",
        "pitch_f0_std": "Pitch F0 standard deviation (Hz)",
        "pitch_f0_min": "Minimum voiced pitch F0 (Hz)",
        "pitch_f0_max": "Peak voiced pitch F0 (Hz)",
        "zcr_mean": "Mean Zero-Crossing Rate (noisiness / HF energy)",
        "zcr_std": "Zero-Crossing Rate variability",
        "spectral_centroid_mean": "Mean Spectral Centroid (Hz, tonal brightness)",
        "spectral_centroid_std": "Spectral Centroid variability",
        "spectral_bandwidth_mean": "Mean Spectral Bandwidth (Hz)",
        "spectral_rolloff_mean": "Mean Spectral Rolloff (Hz, 85% energy cutoff)",
        "rms_mean": "Mean RMS Energy (signal intensity)",
        "rms_std": "RMS Energy variability (amplitude modulation)",
    }
    return mapping.get(name, name)


def _apply_editorial_mpl(fig: plt.Figure, axes) -> None:
    fig.patch.set_facecolor("#FFFFFF")
    ax_list = axes if isinstance(axes, (list, np.ndarray)) else [axes]
    for ax in ax_list:
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#D6D3CD")
        ax.spines["bottom"].set_color("#D6D3CD")
        ax.tick_params(colors="#57534E", labelsize=8.5)
        ax.xaxis.label.set_color("#44403C")
        ax.yaxis.label.set_color("#44403C")
        ax.title.set_color("#141413")
        ax.title.set_fontsize(10)
        ax.title.set_fontweight("semibold")


def _apply_editorial_plotly(
    fig: go.Figure,
    height: int | None = None,
    legend_bottom: bool = False,
    margin: Dict[str, int] | None = None,
) -> go.Figure:
    default_margin = margin or (
        dict(l=50, r=20, t=48, b=90) if legend_bottom else dict(l=50, r=20, t=48, b=44)
    )
    layout_kwargs = dict(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", color="#141413", size=12),
        title_font=dict(size=14, color="#141413"),
        margin=default_margin,
        xaxis=dict(gridcolor="#EFECE6", zerolinecolor="#D6D3CD"),
        yaxis=dict(gridcolor="#EFECE6", zerolinecolor="#D6D3CD"),
    )
    if legend_bottom:
        layout_kwargs["legend"] = dict(
            orientation="h",
            yanchor="top",
            y=-0.20,
            xanchor="left",
            x=0,
            title_text="",
            font=dict(size=11),
        )
    if height is not None:
        layout_kwargs["height"] = height
    fig.update_layout(**layout_kwargs)
    return fig


def _reorder_confusion_matrix(
    cm: np.ndarray, stored_labels: List[str], canonical_labels: List[str]
) -> tuple[np.ndarray, List[str]]:
    if stored_labels == canonical_labels:
        return cm, canonical_labels
    idx_map = {lbl: i for i, lbl in enumerate(stored_labels)}
    valid = [lbl for lbl in canonical_labels if lbl in idx_map]
    if len(valid) != len(stored_labels):
        return cm, stored_labels
    order = [idx_map[lbl] for lbl in valid]
    reordered = cm[np.ix_(order, order)]
    return reordered, valid


def _load_latest_runs(
    domain: str | None = None, split_strategies: List[str] | None = None
) -> List[ModelRun]:
    with get_session() as session:
        q = session.query(ModelRun)
        if domain:
            q = q.filter(ModelRun.domain == domain)
        if split_strategies:
            q = q.filter(ModelRun.split_strategy.in_(split_strategies))
        runs = q.order_by(ModelRun.id.desc()).all()

    seen = set()
    latest: List[ModelRun] = []
    for r in runs:
        key = (r.domain, r.split_strategy, r.model_name)
        if key not in seen:
            seen.add(key)
            latest.append(r)
    return sorted(latest, key=lambda x: (x.domain, x.split_strategy, -x.f1_macro))


def _load_test_samples(domain: str) -> List[AudioSample]:
    with get_session() as session:
        return (
            session.query(AudioSample)
            .filter(AudioSample.domain == domain, AudioSample.split == "test")
            .order_by(AudioSample.id)
            .all()
        )


def _load_misclassified_test_ids(domain: str) -> List[int]:
    with get_session() as session:
        rows = (
            session.query(Prediction.sample_id)
            .join(ModelRun, Prediction.model_run_id == ModelRun.id)
            .filter(
                Prediction.domain == domain,
                Prediction.inference_source == "test_eval",
                ModelRun.split_strategy == "stratified",
                Prediction.sample_id.isnot(None),
                Prediction.true_label != Prediction.predicted_label,
            )
            .distinct()
            .all()
        )
    return [r[0] for r in rows if r[0] is not None]


def _format_sample_option(s: AudioSample) -> str:
    return f"#{s.id} · {s.label} · {s.filename}"


def render_live_analysis(domain: str) -> None:
    cfg = DOMAINS[domain]
    st.markdown(
        f"""
        <div class="page-kicker">Inference &amp; Explainability</div>
        <div class="page-title">{cfg['display_name']}</div>
        <div class="page-subtitle">
            Select a held-out SQLite test clip, upload a .wav file, or record audio. Results are cached per unique clip so UI interactions never duplicate database logs.
        </div>
        """,
        unsafe_allow_html=True,
    )

    sel_key = f"sel_{domain}"
    cls_key = f"cls_filt_{domain}"
    cache_store = st.session_state.setdefault("analysis_cache", {})

    def _on_reset() -> None:
        st.session_state[cls_key] = "All Classes"
        st.session_state[sel_key] = "-- Select --"
        st.session_state.pop(f"hard_notice_{domain}", None)

    src_col, reset_col = st.columns([5, 1], vertical_alignment="bottom")
    with src_col:
        input_mode = st.segmented_control(
            "Audio Input Source",
            options=["SQLite Test Sample", "Upload .wav", "Record Microphone"],
            default="SQLite Test Sample",
            selection_mode="single",
            required=True,
            key=f"input_mode_{domain}",
        )
    with reset_col:
        st.button("Reset", width="stretch", key=f"clear_{domain}", on_click=_on_reset)

    test_samples = _load_test_samples(domain)
    input_key: str | None = None
    audio_bytes: bytes | None = None
    audio_path_existing: Path | None = None
    filename_display: str = ""
    sample_id_val: int | None = None
    true_label_val: str | None = None

    if input_mode == "SQLite Test Sample":
        class_filter_opts = ["All Classes"] + cfg["classes"]
        if cls_key not in st.session_state or st.session_state[cls_key] not in class_filter_opts:
            st.session_state[cls_key] = "All Classes"

        # Determine filtered pool before widget callbacks
        active_cls = st.session_state[cls_key]
        filtered_samples = (
            test_samples
            if active_cls == "All Classes"
            else [s for s in test_samples if s.label == active_cls]
        )
        sample_map = {_format_sample_option(s): s for s in filtered_samples}
        keys_list = list(sample_map.keys())
        options_list = ["-- Select --"] + keys_list

        if sel_key not in st.session_state or st.session_state[sel_key] not in options_list:
            st.session_state[sel_key] = "-- Select --"

        def _pick_random() -> None:
            if not keys_list:
                return
            current = st.session_state.get(sel_key)
            pool = [k for k in keys_list if k != current] or keys_list
            st.session_state[sel_key] = pool[int(np.random.randint(0, len(pool)))]
            st.session_state.pop(f"hard_notice_{domain}", None)

        def _pick_hard() -> None:
            err_ids = set(_load_misclassified_test_ids(domain))
            err_keys = [_format_sample_option(s) for s in filtered_samples if s.id in err_ids]
            if not err_keys:
                st.session_state[f"hard_notice_{domain}"] = "No misclassified test samples in current class filter."
                return
            current = st.session_state.get(sel_key)
            pool = [k for k in err_keys if k != current] or err_keys
            st.session_state[sel_key] = pool[int(np.random.randint(0, len(pool)))]
            st.session_state.pop(f"hard_notice_{domain}", None)

        def _on_class_change() -> None:
            new_cls = st.session_state[cls_key]
            new_pool = (
                test_samples
                if new_cls == "All Classes"
                else [s for s in test_samples if s.label == new_cls]
            )
            valid_opts = {"-- Select --"} | {_format_sample_option(s) for s in new_pool}
            if st.session_state.get(sel_key) not in valid_opts:
                st.session_state[sel_key] = "-- Select --"

        c_filt, c_sel, c_rnd, c_err = st.columns([1.0, 2.7, 0.9, 1.0], vertical_alignment="bottom")
        with c_filt:
            st.selectbox(
                "Class Filter",
                options=class_filter_opts,
                key=cls_key,
                on_change=_on_class_change,
            )
        with c_sel:
            selected_key = st.selectbox(
                f"Test Samples ({len(filtered_samples)})",
                options=options_list,
                key=sel_key,
            )
        with c_rnd:
            st.button("Random", width="stretch", key=f"rnd_{domain}", on_click=_pick_random)
        with c_err:
            st.button("Hard Sample", width="stretch", key=f"err_{domain}", on_click=_pick_hard)

        if st.session_state.get(f"hard_notice_{domain}"):
            st.info(st.session_state.pop(f"hard_notice_{domain}"))

        if selected_key != "-- Select --" and selected_key in sample_map:
            chosen = sample_map[selected_key]
            audio_path_existing = PROJECT_ROOT / chosen.file_path
            filename_display = chosen.filename
            sample_id_val = chosen.id
            true_label_val = chosen.label
            input_key = f"sample:{chosen.id}"

    elif input_mode == "Upload .wav":
        uploaded = st.file_uploader("Upload Audio File (.wav)", type=["wav"], key=f"up_{domain}")
        if uploaded is not None:
            audio_bytes = uploaded.getvalue()
            digest = hashlib.sha256(audio_bytes).hexdigest()[:16]
            filename_display = uploaded.name
            input_key = f"upload:{filename_display}:{digest}"

    else:
        recorded = st.audio_input("Record Audio Clip", key=f"mic_{domain}")
        if recorded is not None:
            audio_bytes = recorded.getvalue()
            digest = hashlib.sha256(audio_bytes).hexdigest()[:16]
            filename_display = f"mic_recording_{domain}_{digest[:6]}.wav"
            input_key = f"mic:{digest}"

    required_models = ("svm.joblib", "random_forest.joblib", "xgboost.joblib", "cnn2d.pt")
    models_ready = all((MODELS_DIR / domain / fname).exists() for fname in required_models)

    cached_bundle = None
    if input_key is not None:
        if not models_ready:
            st.warning(
                f"Trained model weights for '{domain}' were not found in models/{domain}/. "
                "Run `python run_pipeline.py` first to download datasets and train local models."
            )
            return
        if audio_bytes is None and (audio_path_existing is None or not audio_path_existing.exists()):
            st.warning(
                f"Audio clip `{filename_display}` is not downloaded locally yet. "
                "Run `python run_pipeline.py` to fetch the datasets, or upload/record a `.wav` file after training."
            )
            return

        cache_key = f"{domain}:{input_key}"
        if cache_key in cache_store:
            cached_bundle = cache_store[cache_key]
        else:
            tmp_file_path: Path | None = None
            try:
                if audio_bytes is not None:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                        tmp.write(audio_bytes)
                        tmp_file_path = Path(tmp.name)
                    target_path = tmp_file_path
                else:
                    target_path = audio_path_existing

                if target_path is not None and target_path.exists():
                    t0 = time.perf_counter()
                    with st.spinner("Extracting 111 acoustic features and running 4 models..."):
                        result = predict_audio(
                            audio_path=target_path,
                            domain=domain,
                            input_filename=filename_display,
                            sample_id=sample_id_val,
                            true_label=true_label_val,
                            log_to_db=True,
                        )
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    playback_bytes = audio_bytes if audio_bytes is not None else target_path.read_bytes()
                    cached_bundle = {
                        "input_key": input_key,
                        "result": result,
                        "latency_ms": latency_ms,
                        "playback_bytes": playback_bytes,
                    }
                    cache_store[cache_key] = cached_bundle
            finally:
                if tmp_file_path is not None and tmp_file_path.exists():
                    tmp_file_path.unlink(missing_ok=True)

    if cached_bundle is None:
        st.info("Choose a sample above, click Random / Hard Sample, upload a .wav file, or record audio to inspect predictions and XAI.")
        return

    result = cached_bundle["result"]
    latency_ms = cached_bundle["latency_ms"]
    ens = result["ensemble"]
    dot_color = _status_color(ens["predicted_label"])

    model_preds = [
        result["models"][m]["predicted_label"] for m in ("SVM", "RandomForest", "XGBoost", "2D-CNN")
    ]
    agree_count = sum(1 for p in model_preds if p == ens["predicted_label"])

    t_label = result.get("true_label")
    if t_label:
        match_str = "MATCH" if ens["predicted_label"] == t_label else "MISMATCH"
        truth_k = "Ground Truth"
        truth_v = f"{t_label.upper()} ({match_str})"
    else:
        truth_k = "Source File"
        truth_v = result["filename"]

    st.markdown(
        f"""
        <div class="verdict-strip">
            <div>
                <div class="meta-k">Ensemble Verdict</div>
                <div class="verdict-label-row">
                    <span class="status-dot" style="background:{dot_color};"></span>
                    <span class="verdict-text">{ens['predicted_label'].upper()}</span>
                </div>
            </div>
            <div class="verdict-meta">
                <div class="meta-cell">
                    <div class="meta-k">Confidence</div>
                    <div class="meta-v">{ens['confidence']*100:.1f}%</div>
                </div>
                <div class="meta-cell">
                    <div class="meta-k">Consensus</div>
                    <div class="meta-v">{agree_count}/4 Models</div>
                </div>
                <div class="meta-cell">
                    <div class="meta-k">Latency</div>
                    <div class="meta-v">{latency_ms:.0f} ms</div>
                </div>
                <div class="meta-cell">
                    <div class="meta-k">{truth_k}</div>
                    <div class="meta-v">{truth_v}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.audio(cached_bundle["playback_bytes"], format="audio/wav")

    cols = st.columns(4)
    for idx, mname in enumerate(["SVM", "RandomForest", "XGBoost", "2D-CNN"]):
        mres = result["models"][mname]
        mdot = _status_color(mres["predicted_label"])
        label_title = "2D-CNN (ResNet18)" if mname == "2D-CNN" else mname
        with cols[idx]:
            st.markdown(
                f"""<div class="model-cell">
                    <div class="model-name">{label_title}</div>
                    <div class="model-pred-row">
                        <span class="status-dot" style="background:{mdot};"></span>
                        <span class="model-pred">{mres['predicted_label'].upper()}</span>
                    </div>
                    <div class="model-conf">{mres['confidence']*100:.1f}% confidence</div>
                </div>""",
                unsafe_allow_html=True,
            )

    logged_ids = result["logged_prediction_ids"]
    if logged_ids:
        id_str = ", ".join(f"{k} #{v}" for k, v in logged_ids.items())
        st.caption(f"SQLite predictions logged once for this clip (source=live_ui): {id_str}")

    out_view = st.segmented_control(
        "Output View",
        options=["Probabilities", "Signal", "Explainability", "Live Log"],
        default="Probabilities",
        selection_mode="single",
        required=True,
        label_visibility="collapsed",
        key=f"out_view_{domain}",
    )

    if out_view == "Probabilities":
        prob_rows = []
        for mname in ["SVM", "RandomForest", "XGBoost", "2D-CNN"]:
            for cls_name, pval in result["models"][mname]["probabilities"].items():
                prob_rows.append({"Model": mname, "Class": cls_name, "Probability (%)": pval * 100.0})
        prob_df = pd.DataFrame(prob_rows)
        fig_prob = px.bar(
            prob_df,
            x="Class",
            y="Probability (%)",
            color="Model",
            barmode="group",
            color_discrete_sequence=EDITORIAL_PALETTE,
            title="Class Probability Distribution by Model",
            range_y=[0, 100],
        )
        _apply_editorial_plotly(fig_prob, height=400, legend_bottom=True)
        st.plotly_chart(fig_prob, width="stretch", config=PLOTLY_CFG)

    elif out_view == "Signal":
        sig = result["signal"]
        fig_sig, axes = plt.subplots(1, 3, figsize=(15, 3.9))
        _apply_editorial_mpl(fig_sig, axes)

        times = np.linspace(0, len(sig["waveform"]) / sig["sr"], num=len(sig["waveform"]))
        axes[0].plot(times, sig["waveform"], linewidth=0.65, color="#141413")
        axes[0].set_title("Normalized Waveform")
        axes[0].set_xlabel("Time (s)")
        axes[0].set_ylabel("Amplitude")
        axes[0].grid(axis="y", color="#EFECE6", linewidth=0.7)

        im1 = axes[1].imshow(sig["mfcc_matrix"], aspect="auto", origin="lower", cmap="RdBu_r")
        axes[1].set_title("MFCC Matrix (20 Coefficients)")
        axes[1].set_xlabel("Frame")
        axes[1].set_ylabel("MFCC Index")
        cb1 = fig_sig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
        cb1.ax.tick_params(colors="#57534E", labelsize=8)
        cb1.set_label("Coeff.", color="#44403C", fontsize=8)

        im2 = axes[2].imshow(sig["mel_spectrogram"], aspect="auto", origin="lower", cmap="magma_r")
        axes[2].set_title("Log-Mel Spectrogram (64 x 128)")
        axes[2].set_xlabel("Time Frame")
        axes[2].set_ylabel("Mel Band")
        cb2 = fig_sig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
        cb2.ax.tick_params(colors="#57534E", labelsize=8)
        cb2.set_label("dB", color="#44403C", fontsize=8)

        plt.tight_layout()
        st.pyplot(fig_sig)
        plt.close(fig_sig)

    elif out_view == "Explainability":
        sig = result["signal"]
        xai_col1, xai_col2 = st.columns(2)
        with xai_col1:
            shap_items = result["xai"]["shap_top_features"]
            shap_df = pd.DataFrame(shap_items).iloc[::-1]
            colors = ["#B91C1C" if v < 0 else "#15803D" for v in shap_df["shap_value"]]
            fig_shap = go.Figure(
                go.Bar(
                    x=shap_df["shap_value"],
                    y=shap_df["feature"],
                    orientation="h",
                    marker_color=colors,
                    customdata=shap_df["feature_value"],
                    hovertemplate="%{y}<br>SHAP: %{x:.4f}<br>Value: %{customdata:.3f}<extra></extra>",
                )
            )
            fig_shap.update_layout(
                title=f"RandomForest Local SHAP ({result['models']['RandomForest']['predicted_label']})",
                xaxis_title="SHAP Value (Impact)",
                yaxis_title="",
            )
            _apply_editorial_plotly(
                fig_shap,
                height=410,
                margin=dict(l=165, r=24, t=48, b=48),
            )
            st.plotly_chart(fig_shap, width="stretch", config=PLOTLY_CFG)

        with xai_col2:
            fig_cam, ax_cam = plt.subplots(figsize=(7, 4.35))
            _apply_editorial_mpl(fig_cam, ax_cam)
            ax_cam.imshow(sig["mel_spectrogram"], aspect="auto", origin="lower", cmap="Greys")
            im_cam = ax_cam.imshow(
                result["xai"]["gradcam_map"],
                aspect="auto",
                origin="lower",
                cmap="YlOrRd",
                alpha=0.55,
            )
            ax_cam.set_title(
                f"2D-CNN (ResNet18) Grad-CAM ({result['models']['2D-CNN']['predicted_label']})"
            )
            ax_cam.set_xlabel("Time Frame")
            ax_cam.set_ylabel("Mel Frequency Band")
            cb_cam = fig_cam.colorbar(im_cam, ax=ax_cam, fraction=0.046, pad=0.04)
            cb_cam.ax.tick_params(colors="#57534E", labelsize=8)
            cb_cam.set_label("Attention", color="#44403C", fontsize=8)
            plt.tight_layout()
            st.pyplot(fig_cam)
            plt.close(fig_cam)

        top3 = result["xai"]["shap_top_features"][:3]
        bullets = " &nbsp;|&nbsp; ".join(
            f"<code>{item['feature']}</code> ({item['shap_value']:+.4f}): {_describe_feature(item['feature'])}"
            for item in top3
        )
        st.markdown(
            f"<div class='xai-note'><strong>Top Acoustic Drivers (RandomForest SHAP)</strong><br>{bullets}</div>",
            unsafe_allow_html=True,
        )

    else:
        live_df = run_readonly_sql(PREBUILT_QUERIES["recent_live_predictions"]["sql"])
        if not live_df.empty:
            live_disp = live_df.copy()
            live_disp["domain"] = live_disp["domain"].map(
                {"machine_fault": "Fault", "speech_emotion": "Emotion"}
            ).fillna(live_disp["domain"])
            live_disp["predicted_at"] = pd.to_datetime(live_disp["predicted_at"]).dt.strftime("%Y-%m-%d %H:%M")
            live_disp = live_disp.rename(
                columns={
                    "id": "ID",
                    "domain": "Domain",
                    "input_filename": "File",
                    "model_name": "Model",
                    "true_label": "True",
                    "predicted_label": "Predicted",
                    "confidence_pct": "Conf.",
                    "predicted_at": "Time (UTC)",
                }
            )
            st.dataframe(
                live_disp,
                width="stretch",
                hide_index=True,
                column_config={
                    "ID": st.column_config.NumberColumn(width="small"),
                    "Domain": st.column_config.TextColumn(width="small"),
                    "File": st.column_config.TextColumn(width="medium"),
                    "Model": st.column_config.TextColumn(width="small"),
                    "True": st.column_config.TextColumn(width="small"),
                    "Predicted": st.column_config.TextColumn(width="small"),
                    "Conf.": st.column_config.NumberColumn(format="%.2f%%", width="small"),
                    "Time (UTC)": st.column_config.TextColumn(width="small"),
                },
            )
            st.download_button(
                "Export Live Predictions (CSV)",
                data=live_disp.to_csv(index=False).encode("utf-8"),
                file_name="live_predictions.csv",
                mime="text/csv",
            )
        else:
            st.caption("No live predictions recorded yet.")


def render_benchmarking(domain: str) -> None:
    cfg = DOMAINS[domain]
    st.markdown(
        f"""
        <div class="page-kicker">Model Evaluation</div>
        <div class="page-title">{cfg['display_name']}</div>
        <div class="page-subtitle">
            Held-out test set comparison queried directly from SQLite model_runs.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if domain == "speech_emotion":
        strategy_choice = st.segmented_control(
            "Evaluation Split Strategy",
            options=["stratified", "speaker_independent"],
            default="stratified",
            selection_mode="single",
            required=True,
            format_func=lambda s: (
                "Stratified (Speaker-Dependent)"
                if s == "stratified"
                else "Speaker-Independent (Actors 21-24)"
            ),
            key="bench_strat_se",
        )
        strategies = [strategy_choice]
    else:
        strategy_choice = st.segmented_control(
            "Evaluation Strategy",
            options=["all", "stratified", "unsupervised_normal_only"],
            default="all",
            selection_mode="single",
            required=True,
            format_func=lambda s: {
                "all": "All (Supervised + Unsupervised)",
                "stratified": "Supervised Only",
                "unsupervised_normal_only": "Unsupervised (Normal-Only)",
            }[s],
            key="bench_strat_mf",
        )
        strategies = (
            ["stratified", "unsupervised_normal_only"]
            if strategy_choice == "all"
            else [strategy_choice]
        )

    runs = _load_latest_runs(domain, split_strategies=strategies)
    if not runs:
        st.warning("No trained models found in the database for this domain/strategy yet.")
        return

    rows = [
        {
            "Run ID": r.id,
            "Model": r.model_name,
            "Strategy": r.split_strategy,
            "Features": r.feature_type,
            "Accuracy (%)": round(r.accuracy * 100, 2),
            "Precision (%)": round(r.precision_macro * 100, 2),
            "Recall (%)": round(r.recall_macro * 100, 2),
            "Macro F1 (%)": round(r.f1_macro * 100, 2),
            "ROC-AUC (%)": round(r.roc_auc * 100, 2),
            "Train (s)": round(r.training_time_sec, 2),
            "Split (Tr/Va/Te)": f"{r.train_size}/{r.val_size}/{r.test_size}",
        }
        for r in runs
    ]
    df_bench = pd.DataFrame(rows)
    st.dataframe(df_bench, width="stretch", hide_index=True)

    melted = df_bench.melt(
        id_vars=["Model", "Strategy"],
        value_vars=["Accuracy (%)", "Macro F1 (%)", "ROC-AUC (%)"],
        var_name="Metric",
        value_name="Score (%)",
    )
    fig_bar = px.bar(
        melted,
        x="Model",
        y="Score (%)",
        color="Metric",
        barmode="group",
        color_discrete_sequence=EDITORIAL_PALETTE,
        range_y=[0, 105],
        title="Test Performance Across Algorithms",
    )
    _apply_editorial_plotly(fig_bar, height=390, legend_bottom=True)
    st.plotly_chart(fig_bar, width="stretch", config=PLOTLY_CFG)

    roc_col, lc_col = st.columns(2)
    with roc_col:
        roc_mode = st.segmented_control(
            "ROC Curve View",
            options=["Macro Average", "Per-Class (Single Model)"],
            default="Macro Average",
            selection_mode="single",
            required=True,
            key=f"roc_mode_{domain}",
        )
        fig_roc = go.Figure()
        if roc_mode == "Macro Average":
            for idx, r in enumerate(runs):
                if not r.roc_curves_json:
                    continue
                curves = json.loads(r.roc_curves_json)
                color = EDITORIAL_PALETTE[idx % len(EDITORIAL_PALETTE)]
                tag = " [Unsup]" if "unsupervised" in r.split_strategy else ""
                if domain == "machine_fault" and "anomaly" in curves:
                    c = curves["anomaly"]
                    fig_roc.add_trace(
                        go.Scatter(
                            x=c["fpr"],
                            y=c["tpr"],
                            mode="lines",
                            line=dict(color=color, width=2),
                            name=f"{r.model_name}{tag} ({c['auc']:.3f})",
                        )
                    )
                else:
                    mean_fpr = np.linspace(0, 1, 100)
                    tprs = [np.interp(mean_fpr, c["fpr"], c["tpr"]) for c in curves.values()]
                    mean_tpr = np.mean(tprs, axis=0)
                    fig_roc.add_trace(
                        go.Scatter(
                            x=mean_fpr,
                            y=mean_tpr,
                            mode="lines",
                            line=dict(color=color, width=2),
                            name=f"{r.model_name} ({r.roc_auc:.3f})",
                        )
                    )
            roc_title = "ROC Curves — All Models"
        else:
            roc_runs = [r for r in runs if r.roc_curves_json]
            chosen_run = st.selectbox(
                "Model",
                options=roc_runs,
                format_func=lambda r: f"{r.model_name} ({r.split_strategy})",
                key=f"roc_single_{domain}",
            )
            curves = json.loads(chosen_run.roc_curves_json)
            for idx, (cls_name, c) in enumerate(curves.items()):
                fig_roc.add_trace(
                    go.Scatter(
                        x=c["fpr"],
                        y=c["tpr"],
                        mode="lines",
                        line=dict(color=EDITORIAL_PALETTE[idx % len(EDITORIAL_PALETTE)], width=2),
                        name=f"{cls_name} ({c['auc']:.3f})",
                    )
                )
            roc_title = f"Per-Class ROC — {chosen_run.model_name}"

        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                line=dict(dash="dash", color="#A8A29E", width=1.2),
                name="Chance",
            )
        )
        fig_roc.update_layout(
            title=roc_title,
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
        )
        _apply_editorial_plotly(
            fig_roc,
            height=470,
            legend_bottom=True,
            margin=dict(l=52, r=20, t=48, b=135),
        )
        st.plotly_chart(fig_roc, width="stretch", config=PLOTLY_CFG)

    with lc_col:
        cnn_runs = [r for r in runs if r.model_name == "2D-CNN" and r.history_json]
        if cnn_runs:
            hist = json.loads(cnn_runs[0].history_json)
            fig_lc = go.Figure()
            fig_lc.add_trace(
                go.Scatter(
                    x=hist["epoch"],
                    y=hist["train_loss"],
                    mode="lines+markers",
                    line=dict(color="#141413", width=2),
                    marker=dict(size=4),
                    name="Train Loss",
                )
            )
            fig_lc.add_trace(
                go.Scatter(
                    x=hist["epoch"],
                    y=hist["val_loss"],
                    mode="lines+markers",
                    line=dict(color="#B45309", width=2),
                    marker=dict(size=4),
                    name="Val Loss",
                )
            )
            fig_lc.add_trace(
                go.Scatter(
                    x=hist["epoch"],
                    y=hist["val_f1"],
                    mode="lines+markers",
                    line=dict(color="#1D4ED8", width=2, dash="dot"),
                    marker=dict(size=4),
                    name="Val Macro F1",
                    yaxis="y2",
                )
            )
            fig_lc.update_layout(
                title=f"ResNet18 Learning Curve ({cnn_runs[0].split_strategy})",
                xaxis_title="Epoch",
                yaxis_title="Cross-Entropy Loss",
                yaxis2=dict(title="Val Macro F1", overlaying="y", side="right", range=[0, 1]),
            )
            _apply_editorial_plotly(
                fig_lc,
                height=470,
                legend_bottom=True,
                margin=dict(l=52, r=48, t=48, b=110),
            )
            st.plotly_chart(fig_lc, width="stretch", config=PLOTLY_CFG)
        else:
            st.info("Select a strategy including 2D-CNN to inspect its training history.")

    if domain == "speech_emotion":
        st.subheader("Speaker-Dependent vs. Speaker-Independent Generalization")
        sp_df = run_readonly_sql(PREBUILT_QUERIES["speaker_vs_stratified"]["sql"]).rename(
            columns={
                "model_name": "Model",
                "split_strategy": "Split Strategy",
                "train_size": "Train N",
                "test_size": "Test N",
                "accuracy_pct": "Accuracy (%)",
                "f1_macro_pct": "Macro F1 (%)",
                "roc_auc_pct": "ROC-AUC (%)",
            }
        )
        st.dataframe(sp_df, width="stretch", hide_index=True)

    st.subheader("Confusion Matrices")
    canonical_labels = cfg["classes"]
    cm_cols = st.columns(2)
    cm_height = 430 if len(canonical_labels) > 4 else 320
    for idx, r in enumerate(runs):
        cm_raw = np.asarray(json.loads(r.confusion_matrix_json))
        stored_labels = json.loads(r.class_labels_json)
        cm, labels = _reorder_confusion_matrix(cm_raw, stored_labels, canonical_labels)
        fig_cm = px.imshow(
            cm,
            x=labels,
            y=labels,
            text_auto=True,
            color_continuous_scale="Blues",
            labels={"x": "Predicted", "y": "True", "color": "Count"},
            title=f"{r.model_name} ({r.split_strategy}, {r.accuracy*100:.1f}%)",
        )
        _apply_editorial_plotly(
            fig_cm,
            height=cm_height,
            margin=dict(l=70, r=20, t=48, b=68),
        )
        fig_cm.update_xaxes(dtick=1, tickangle=-30)
        fig_cm.update_yaxes(dtick=1)
        fig_cm.update_layout(coloraxis_showscale=False)
        cm_cols[idx % 2].plotly_chart(fig_cm, width="stretch", config=PLOTLY_CFG)

    st.subheader("Hyperparameters & Global SHAP Importance")
    hp_col, shap_col = st.columns([1, 1.4])
    with hp_col:
        for r in runs:
            with st.expander(f"{r.model_name} ({r.split_strategy})", expanded=False):
                st.json(json.loads(r.hyperparams_json))

    with shap_col:
        shap_path = MODELS_DIR / domain / "shap_summary.json"
        if shap_path.exists():
            summary = json.loads(shap_path.read_text(encoding="utf-8"))
            top15 = pd.DataFrame(summary["top_features"][:15]).iloc[::-1]
            fig_gshap = px.bar(
                top15,
                x="mean_abs_shap",
                y="feature",
                orientation="h",
                color_discrete_sequence=["#1D4ED8"],
                title=f"Global SHAP Top 15 Features (RandomForest, Test N={summary['n_test_samples']})",
                labels={"mean_abs_shap": "Mean |SHAP|", "feature": ""},
            )
            _apply_editorial_plotly(
                fig_gshap,
                height=430,
                margin=dict(l=165, r=24, t=48, b=48),
            )
            st.plotly_chart(fig_gshap, width="stretch", config=PLOTLY_CFG)

    st.subheader("Cross-Domain Summary (All Latest Model Runs)")
    all_runs = _load_latest_runs(None)
    if all_runs:
        all_df = pd.DataFrame(
            [
                {
                    "Domain": DOMAINS[r.domain]["short_name"],
                    "Strategy": r.split_strategy,
                    "Model": r.model_name,
                    "Accuracy (%)": round(r.accuracy * 100, 2),
                    "Macro F1 (%)": round(r.f1_macro * 100, 2),
                    "ROC-AUC (%)": round(r.roc_auc * 100, 2),
                    "Test N": r.test_size,
                }
                for r in all_runs
            ]
        )
        st.dataframe(all_df, width="stretch", hide_index=True)


def render_db_explorer() -> None:
    st.markdown(
        """
        <div class="page-kicker">SQLite Persistence</div>
        <div class="page-title">Database &amp; SQL Explorer</div>
        <div class="page-subtitle">
            Inspect table counts, class balance, prebuilt analytical queries, or execute custom read-only SELECT statements.
        </div>
        """,
        unsafe_allow_html=True,
    )

    counts = get_table_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Audio Samples", f"{counts['audio_samples']:,}")
    c2.metric("Extracted Features", f"{counts['audio_features']:,}")
    c3.metric("Model Runs", f"{counts['model_runs']:,}")
    c4.metric("Logged Predictions", f"{counts['predictions']:,}")

    split_df = run_readonly_sql(PREBUILT_QUERIES["split_distribution"]["sql"])
    if not split_df.empty:
        plot_df = split_df.copy()
        plot_df["Domain"] = plot_df["domain"].map(
            {"machine_fault": "Machine Fault", "speech_emotion": "Speech Emotion"}
        ).fillna(plot_df["domain"])
        plot_df = plot_df.rename(columns={"label": "Class", "total_count": "Sample Count"})
        max_cnt = int(plot_df["Sample Count"].max())
        fig_dist = px.bar(
            plot_df,
            x="Class",
            y="Sample Count",
            color="Domain",
            barmode="group",
            color_discrete_sequence=EDITORIAL_PALETTE,
            title="Stored Sample Distribution by Class and Domain",
            text="Sample Count",
            range_y=[0, int(max_cnt * 1.18)],
        )
        fig_dist.update_traces(textposition="outside", textangle=0)
        _apply_editorial_plotly(fig_dist, height=380, legend_bottom=True)
        st.plotly_chart(fig_dist, width="stretch", config=PLOTLY_CFG)

    st.subheader("Prebuilt Report Queries")
    query_keys = list(PREBUILT_QUERIES.keys())
    selected_q_key = st.selectbox(
        "Select Query",
        options=query_keys,
        format_func=lambda k: PREBUILT_QUERIES[k]["title"],
    )
    q_info = PREBUILT_QUERIES[selected_q_key]
    st.caption(q_info["description"])
    st.code(q_info["sql"], language="sql")
    q_df = run_readonly_sql(q_info["sql"])
    col_cfg = {}
    if "avg_duration_sec" in q_df.columns:
        col_cfg["avg_duration_sec"] = st.column_config.NumberColumn("Avg Duration (s)", format="%.2f")
    if "confidence_pct" in q_df.columns:
        col_cfg["confidence_pct"] = st.column_config.NumberColumn("Confidence (%)", format="%.2f%%")
    st.dataframe(q_df, width="stretch", hide_index=True, column_config=col_cfg)
    if not q_df.empty:
        st.download_button(
            "Download CSV",
            data=q_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{selected_q_key}.csv",
            mime="text/csv",
        )

    st.subheader("Custom Read-Only SQL")
    custom_sql = st.text_area(
        "SQL (Only SELECT / WITH statements allowed)",
        value="SELECT domain, split, COUNT(*) AS sample_count, ROUND(AVG(duration_sec), 2) AS avg_duration_sec FROM audio_samples GROUP BY domain, split;",
        height=100,
    )
    if st.button("Run Query"):
        try:
            res_df = run_readonly_sql(custom_sql)
            st.dataframe(res_df, width="stretch", hide_index=True)
            if not res_df.empty:
                st.download_button(
                    "Download Custom Results (CSV)",
                    data=res_df.to_csv(index=False).encode("utf-8"),
                    file_name="custom_query_results.csv",
                    mime="text/csv",
                )
        except Exception as exc:
            st.error(f"Query error: {exc}")


def render_architecture() -> None:
    st.markdown(
        """
        <div class="page-kicker">System Design</div>
        <div class="page-title">Architecture &amp; ER Diagram</div>
        <div class="page-subtitle">
            End-to-end audio intelligence pipeline uniting industrial anomaly detection and speech emotion recognition over SQLite.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        1. **Datasets & Evaluation Splits:**
           - **DCASE 2020 Task 2 — MIMII Pump (`machine_fault`):** Industrial pump recordings (`normal` vs `anomaly`, balanced across machine IDs), evaluated with both **Supervised** and **Normal-Only Unsupervised Anomaly Detection** (`One-Class SVM`, `Isolation Forest`).
           - **RAVDESS (`speech_emotion`):** English emotional speech (8 classes: `angry`, `calm`, `disgust`, `fearful`, `happy`, `neutral`, `sad`, `surprised`), evaluated under both **Stratified** and **Speaker-Independent (Unseen Actors 21-24)** splits.
        2. **Feature Extraction (`librosa`):**
           - **Tabular (111 features):** 20 MFCC means, 20 MFCC stds, 20 Delta-MFCC means, 20 Delta-Delta MFCC means, 12 Chroma STFT bands, 7 Spectral Contrast bands, 4 Pitch/F0 statistics (`librosa.yin`), ZCR, Spectral Centroid, Spectral Bandwidth, Spectral Rolloff, and RMS Energy.
           - **3-Channel Tensor (`3 x 64 x 128`):** `[Log-Mel Spectrogram, Delta, Delta-Delta]`.
        3. **Comparative Models & Explainability:**
           - **Calibrated SVM (RBF)** — `GridSearchCV` + `CalibratedClassifierCV`
           - **Random Forest** — `GridSearchCV` + Global & Local **SHAP** (`TreeExplainer`)
           - **XGBoost** — `GridSearchCV` + class-balanced sample weights
           - **2D-CNN (Transfer-Learning ResNet18)** — 3-channel spectrogram input + `SpecAugment` + `CosineAnnealingLR` + **Grad-CAM**
        """
    )
    st.subheader("Entity-Relationship (ER) Diagram")
    st.markdown(ER_DIAGRAM_MERMAID)

    if FIGURES_DIR.exists():
        pngs = sorted(FIGURES_DIR.glob("*.png"))
        if pngs:
            with st.expander(f"Exported 300-DPI Report Figures ({len(pngs)})", expanded=True):
                grid_pngs = pngs[:4]
                fig_cols = st.columns(2)
                for idx, p in enumerate(grid_pngs):
                    fig_cols[idx % 2].image(str(p), caption=p.name, width="stretch")
                for p in pngs[4:]:
                    st.image(str(p), caption=p.name, width="stretch")

    report_path = PROJECT_ROOT / "docs" / "report_artifacts.md"
    regen_clicked = False
    act_c1, act_c2 = st.columns([1.2, 1.2], vertical_alignment="top")
    with act_c1:
        if st.button("Regenerate Report Artifacts from Live DB", width="stretch"):
            generate_report_artifacts()
            regen_clicked = True
    with act_c2:
        if report_path.exists():
            report_txt = report_path.read_text(encoding="utf-8")
            st.download_button(
                "Download Report Artifacts (Markdown)",
                data=report_txt.encode("utf-8"),
                file_name="report_artifacts.md",
                mime="text/markdown",
                width="stretch",
            )
    if regen_clicked:
        st.success("Updated docs/report_artifacts.md and 300-DPI figures from SQLite.")

    if report_path.exists():
        with st.expander("Preview Report Artifacts (docs/report_artifacts.md)"):
            st.markdown(report_path.read_text(encoding="utf-8"))


def main() -> None:
    st.sidebar.markdown('<div class="lab-wordmark">Acoustic Lab / Project 24</div>', unsafe_allow_html=True)

    domain = st.sidebar.radio(
        "Domain",
        options=list(DOMAINS.keys()),
        format_func=lambda k: SIDEBAR_DOMAIN_LABELS[k],
    )
    page = st.sidebar.radio(
        "View",
        options=["Analyze", "Benchmarks", "Database", "Architecture"],
    )

    sidebar_footer = st.sidebar.empty()

    if page == "Analyze":
        render_live_analysis(domain)
    elif page == "Benchmarks":
        render_benchmarking(domain)
    elif page == "Database":
        render_db_explorer()
    else:
        render_architecture()

    # Render sidebar footer after page execution so live_ui prediction counts stay exact
    strat_runs = _load_latest_runs(domain, split_strategies=["stratified"])
    best_line = ""
    if strat_runs:
        best_run = max(strat_runs, key=lambda r: r.f1_macro)
        best_line = (
            f"<strong>Best ({DOMAINS[domain]['short_name']})</strong><br>"
            f"{best_run.model_name}<br>"
            f"Acc {best_run.accuracy*100:.1f}% · F1 {best_run.f1_macro*100:.1f}%<br><br>"
        )

    cache_status = "In RAM" if domain in _MODEL_CACHE else "Lazy-load"
    counts = get_table_counts()
    sidebar_footer.markdown(
        f"""
        <div class="sidebar-meta">
            {best_line}
            <strong>Cache:</strong> {cache_status}<br>
            <strong>DB:</strong> audio_intelligence.db<br>
            {counts['audio_samples']:,} clips<br>
            {counts['model_runs']} runs<br>
            {counts['predictions']:,} predictions
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
