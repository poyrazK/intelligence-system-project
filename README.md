# Project #24: Machine Fault & Speech Emotion Audio Intelligence System

Dual-domain audio intelligence system built with Python, SQLite (SQLAlchemy ORM), classical & ensemble machine learning, transfer-learning deep learning (ResNet18 2D-CNN), unsupervised anomaly detection, Explainable AI (SHAP + Grad-CAM), and a multi-page Streamlit dashboard with live microphone support.

## Domains & Open-Source Datasets

1. **Machine Fault Detection (`machine_fault`):**
   - **Dataset:** DCASE 2020 Task 2 — MIMII Industrial Pump (`normal` vs `anomaly`, balanced across machine IDs `id_00`, `id_02`, `id_04`, `id_06`).
2. **Speech Emotion Recognition (`speech_emotion`):**
   - **Dataset:** RAVDESS — Ryerson Audio-Visual Database of Emotional Speech and Song (English, 8 classes: `angry`, `calm`, `disgust`, `fearful`, `happy`, `neutral`, `sad`, `surprised`).

## Architecture & Key Features

- **SQLite Integration (`data/audio_intelligence.db`):** Relational schema (`audio_samples`, `audio_features`, `model_runs`, `predictions`) storing both stratified splits and speaker-independent / machine-grouped splits, **111** acoustic features per clip (MFCCs, Delta/Delta-Delta MFCCs, Chroma STFT, Spectral Contrast, Pitch F0 via YIN, ZCR, Spectral Centroid/Bandwidth/Rolloff, RMS), ROC curves, CNN learning curves, and live UI predictions.
- **3-Channel Spectrograms (`3 × 64 × 128`):** `[Log-Mel Spectrogram, Delta, Delta-Delta]`.
- **Comparative Supervised Models (Both Domains):**
  - **Calibrated SVM (RBF)** (`GridSearchCV` + `CalibratedClassifierCV`)
  - **Random Forest** (`GridSearchCV`)
  - **XGBoost** (`GridSearchCV` + balanced sample weights)
  - **2D-CNN (Transfer-Learning ResNet18)** (`SpecAugment`, circular time-shift, `CosineAnnealingLR`, label smoothing)
- **Additional Academic Evaluations:**
  - **Speaker-Independent Split (RAVDESS):** Trained on Actors 01–16, validated on 17–20, tested on unseen Actors 21–24.
  - **Unsupervised Anomaly Detection (MIMII Pump):** `One-Class SVM` and `Isolation Forest` trained strictly on `normal` pump audio.
- **Explainable AI (XAI) & Publication Figures:**
  - Global & Local **SHAP** (`TreeExplainer`) + **ResNet18 Grad-CAM** spectrogram attention heatmaps.
  - 300-DPI PNG figures exported to `docs/figures/` alongside `docs/report_artifacts.md`.
- **Report & Presentation:**
  - `docs/Project24_Report.md` & `docs/Project24_Report.pdf`: Academic project report (Markdown & printable A4 PDF).
  - `docs/Project24_Presentation.pptx`: 7-slide widescreen presentation deck focused on the best model per pipeline (`Random Forest` for pump fault, `ResNet18` for speech emotion) with an embedded UI demo video.
  - `docs/Project24_Demo.mp4`: Recorded 10-feature 1280×720 H.264 Streamlit UI walkthrough (~68 s) with dynamic bottom feature banner covering live inference, hard samples, acoustic plots, SHAP/Grad-CAM, CSV live log, upload/mic inputs, benchmarks, live SQL queries, and architecture.
- **Streamlit Dashboard (`app.py`):**
  - Live `.wav` upload, **live microphone recording** (`st.audio_input`), or SQLite test-sample analysis with cached model inference.
  - Interactive ROC curves, CNN learning curves, confusion matrices, SQL explorer with CSV downloads, and ER diagram.

## Setup, Pipeline & Tests

```bash
# 1. Create Python 3.12 virtual environment and install dependencies
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install --no-cache-dir -r requirements.txt

# 2. Run the full end-to-end pipeline
.venv/bin/python run_pipeline.py

# 3. Run automated verification tests
.venv/bin/pytest -v tests/test_suite.py

# 4. Launch the Streamlit dashboard
.venv/bin/streamlit run app.py

# 5. Regenerate the 7-slide presentation (docs/Project24_Presentation.pptx)
OMP_NUM_THREADS=1 .venv/bin/python -m src.build_presentation
```
