# Project #24: Dual-Domain Machine Fault & Speech Emotion Detection from Audio Signals

**Course:** Introduction to Intelligent Systems (*Zeki Sistemlere Giriş*) — Research Project #24  
**Repository:** https://github.com/poyrazK/intelligence-system-project  
**Deliverables:** `app.py` (Streamlit Lab) · `data/audio_intelligence.db` (SQLite) · `docs/Project24_Presentation.pptx` (15-Slide Deck) · `docs/Project24_Report.pdf`

---

## Abstract

This project presents an end-to-end, database-driven audio intelligence system addressing both tracks of Project #24: **industrial machine fault detection** and **English speech emotion recognition (SER)**. Rather than relying on static CSV files, all raw metadata, fixed train/validation/test splits, **111 extracted acoustic features**, **(3 × 64 × 128) 3-channel spectrogram paths**, hyperparameter logs, ROC/learning curves, and live inference records are stored in and queried from a relational **SQLite** database (`data/audio_intelligence.db`) via SQLAlchemy ORM. Across both domains, we benchmark **six distinct algorithm families**—Calibrated SVM (RBF), Random Forest, XGBoost, Transfer-Learning ResNet18 2D-CNN, One-Class SVM, and Isolation Forest—alongside **SHAP** and **Grad-CAM** explainability. On held-out test splits, 111-feature classical ensembles achieve **89.78% accuracy** (Random Forest) and **96.74% ROC-AUC** (Calibrated SVM) on MIMII industrial pump audio, while transfer-learning ResNet18 on 3-channel Mel-spectrograms reaches **79.63% accuracy** and **97.05% macro OvR ROC-AUC** on 8-class RAVDESS speech emotion (**+26.85 pp** over a scratch 4-layer CNN) and **69.17% accuracy** (**93.90% ROC-AUC**) on completely unseen test speakers.

---

## 1. Problem Statement & Course Requirements

Acoustic monitoring provides non-invasive diagnostics across two complementary domains that share time-frequency signal representations while posing distinct classification challenges:

1. **Track A — Industrial Machine Fault Detection (`machine_fault`):** Detecting anomalous pump operation (cavitation, bearing/seal wear, valve noise) from 10-second recordings amidst stationary factory background noise and unit-to-unit variation across 4 physical pumps.
2. **Track B — Speech Emotion Recognition (`speech_emotion`):** Classifying spoken English utterances into 8 fine-grained emotional states (`angry`, `calm`, `disgust`, `fearful`, `happy`, `neutral`, `sad`, `surprised`, where random chance is 12.5%) while testing generalization to unseen voices.

| Syllabus Requirement / Publication Criterion | Implementation in Project #24 |
| :--- | :--- |
| **1. Python ML/DL Environment** | Python 3.12, `librosa`, `scikit-learn`, `xgboost`, `torch` + `torchvision` (Apple MPS), `shap`, `streamlit` |
| **2. Mandatory Relational Database** | SQLite (`audio_samples`, `audio_features`, `model_runs`, `predictions`) with FK & WAL enforcement; zero CSV training |
| **3. Multi-Algorithm Benchmarking** | 4 supervised models (`SVM`, `RandomForest`, `XGBoost`, `ResNet18 2D-CNN`) + 2 unsupervised baselines (`OneClassSVM`, `IsolationForest`) |
| **4. Hyperparameter Tuning & XAI** | 5-fold `GridSearchCV`, `CalibratedClassifierCV`, `CosineAnnealingLR`, Global/Local SHAP (`TreeExplainer`), `layer4[-1]` Grad-CAM |
| **5. Academic Rigor & Reporting** | ER diagram, analytical SQL queries, speaker-independent & normal-only studies, 300-DPI figures, and live Streamlit UI |

---

## 2. Data Sources, Provenance & Split Methodology

All datasets are open-source benchmarks fetched programmatically by `src/download_data.py` with temporary archives deleted immediately after extraction:

- **DCASE 2020 Task 2 — MIMII Industrial Pump (`machine_fault`):** Acquired from **Zenodo Record `3678171`** (`DOI: 10.5281/zenodo.3678171`, Hitachi Ltd., `dev_data_pump.zip`). We selectively extracted a strictly balanced subset of **912 `.wav` files** (`456 normal`, `456 anomaly`) matched 1:1 across all 4 pump IDs (`id_00`: 143/143, `id_02`: 111/111, `id_04`: 100/100, `id_06`: 102/102). Clips are 10.0 s at 16 kHz mono with silence trimming disabled to preserve continuous motor hum.
- **RAVDESS English Emotional Speech (`speech_emotion`):** Acquired from **Zenodo Record `1188976`** (`DOI: 10.5281/zenodo.1188976`, Livingstone & Russo, *PLoS ONE* 2018, `Audio_Speech_Actors_01-24.zip`). Contains **1,440 `.wav` clips** spoken by 24 professional actors (12 male, 12 female) across 8 emotions (192 clips each except `neutral` with 96 clips). Clips are silence-trimmed (`top_db=25`) and standardized to 3.0 s at 16 kHz mono.

| Domain | Split Strategy | Train | Validation | Test | Purpose |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `machine_fault` | `stratified` (label + pump ID) | 638 | 137 | 137 | Standard supervised benchmark |
| `machine_fault` | `unsupervised_normal_only` | 319 (`normal` only) | 137 | 137 | Realistic zero-fault-label industrial baseline |
| `speech_emotion` | `stratified` (emotion label) | 1,008 | 216 | 216 | Standard speaker-dependent benchmark |
| `speech_emotion` | `speaker_independent` (by actor) | 960 (Actors 01–16) | 240 (Actors 17–20) | 240 (Actors 21–24) | Strict generalization to unseen speakers |

---

## 3. Tools Used, System Architecture & SQLite Database

| Tool / Library | Role in Pipeline | Architectural Rationale |
| :--- | :--- | :--- |
| **Python 3.12 (`.venv`)** | Core runtime | Full wheel compatibility for `torch`, `librosa`, `shap`, and `xgboost` on macOS arm64 |
| **`librosa` + `soundfile`** | Acoustic DSP | Consistent 16 kHz resampling, YIN pitch estimation, MFCC/Chroma/Contrast, and Log-Mel tensors |
| **SQLite + SQLAlchemy 2.x** | Relational persistence | Zero-config portable DB enforcing `PRAGMA foreign_keys=ON` & WAL mode; 1-line PostgreSQL migration |
| **`scikit-learn`** | Classical ML & metrics | Unified `Pipeline`, 5-fold `GridSearchCV`, `CalibratedClassifierCV`, RF, OC-SVM, Isolation Forest |
| **`xgboost`** | Gradient boosting | Fast histogram booster (`tree_method="hist"`) modeling non-linear interactions with balanced weights |
| **PyTorch + `torchvision`** | Deep learning (MPS) | ImageNet-pretrained `ResNet18` accelerated on Apple Silicon `mps` GPU + clean Grad-CAM hooks |
| **`shap`** | Tabular XAI | Exact `TreeExplainer` Shapley values for global and per-sample acoustic attributions |
| **Streamlit + Plotly + Matplotlib** | Dashboard & figures | Interactive 4-view UI with live mic capture (`st.audio_input`), interactive ROCs, and 300-DPI exports |
| **`pytest` + `python-pptx`** | QA & reporting | Automated integrity/SQL guardrails and live SQLite-backed slide generation |

### Relational Database Schema (`data/audio_intelligence.db`)

1. **`audio_samples` (2,352 rows):** Stores file paths, domain, label, duration, sample rate, JSON metadata, and both `split` and `group_split` partitions.
2. **`audio_features` (2,352 rows, 1:1 FK):** Stores all **111 scalar float features** per clip plus the relative path to the cached `(3, 64, 128)` `.npy` spectrogram.
3. **`model_runs` (14 rows):** Persists hyperparameters, train/val/test counts, scalar metrics, confusion matrices, per-class ROC curve coordinates, and CNN epoch histories.
4. **`predictions` (2,646+ rows, 1:N FK):** Logs every `test_eval` prediction alongside `live_ui` predictions from uploaded, recorded, or selected audio clips.

![SQLite Entity-Relationship Diagram](figures/er_diagram.png)

---

## 4. Feature Engineering, Algorithms & Optimization

### Dual Acoustic Representations (`src/features.py`)

- **111-Dimensional Tabular Vector (Classical & Ensemble ML):** 20 MFCC means + 20 MFCC stds (40), 20 Delta-MFCC means (20), 20 Delta-Delta MFCC means (20), 12 Chroma STFT bands (12), 7 Spectral Contrast bands (7), 4 YIN fundamental pitch F0 statistics in 55–495 Hz (`mean`, `std`, `min`, `max`), plus Zero-Crossing Rate (mean/std), Spectral Centroid (mean/std), Spectral Bandwidth, Spectral Rolloff, and RMS Energy (mean/std).
- **3-Channel Tensor `(3 × 64 × 128)` (Deep Learning):** Channel 0 = Log-Mel Spectrogram (`power_to_db`), Channel 1 = First Temporal Delta, Channel 2 = Second Temporal Delta, normalized strictly using training-split per-channel mean and standard deviation.

### Algorithms Used & Rationale

- **Calibrated SVM (RBF):** Maximum-margin non-linear RBF hyperplane suited to medium-dimensional (111-D) scaled acoustic spaces; wrapped in `CalibratedClassifierCV` for well-calibrated probabilities.
- **Random Forest:** Variance-reducing bagged trees invariant to feature scaling and paired directly with exact `shap.TreeExplainer`.
- **XGBoost (Histogram):** Sequential gradient boosting with balanced sample weights to capture subtle non-linear interactions across spectral bands.
- **Transfer-Learning ResNet18 (`ResNet18Audio`):** Adapts ImageNet-pretrained 2D convolutions to 3-channel spectrograms with `conv1.stride=(1,1)` (preserving 2× finer time-frequency resolution for `layer4[-1]` Grad-CAM) without overfitting small audio corpora.
- **One-Class SVM & Isolation Forest:** Normal-only unsupervised baselines fit exclusively on 319 normal pump clips to benchmark label-scarce industrial anomaly detection.

### Optimization Techniques & Measured Impact

To raise accuracy and stabilize training, we systematically upgraded from **v1** (68 features + 1-channel scratch 4-layer CNN) to **v2** (111 features + 3-channel pretrained ResNet18): adding YIN pitch/Chroma/Contrast/Delta2-MFCCs, applying training-only SpecAugment (2× frequency & time masks) + circular time-shift (±8 frames) + mild Gaussian noise (`std=0.05`), replacing `SVC(probability=True)` with `CalibratedClassifierCV`, and training ResNet18 with differential `AdamW` (`3e-4` backbone / `1e-3` head), `CosineAnnealingLR`, and `label_smoothing=0.05`. We also resolved a macOS arm64 dual-`libomp` deadlock between `xgboost` and `torch` via `OMP_NUM_THREADS=1` + `torch.set_num_threads(1)`, and cached loaded models + `TreeExplainer` in RAM for ~100–150 ms UI inference.

| Domain | Model | v1 Baseline | v2 Optimized | Net Gain |
| :--- | :--- | :--- | :--- | :--- |
| MIMII Pump | SVM (RBF) | 81.02% Acc / 91.99% AUC | **89.05% Acc / 96.74% AUC** | **+8.03 pp Acc** (+4.75 pp AUC) |
| MIMII Pump | RandomForest | 86.13% Acc / 95.16% AUC | **89.78% Acc / 95.79% AUC** | **+3.65 pp Acc** |
| RAVDESS (8-cls) | SVM (RBF) | 66.67% Acc / 95.13% AUC | **69.91% Acc / 92.18% AUC** | **+3.24 pp Acc** |
| RAVDESS (8-cls) | 2D-CNN | 52.78% Acc / 88.31% AUC (Scratch) | **79.63% Acc / 97.05% AUC (ResNet18)** | **+26.85 pp Acc** (+8.74 pp AUC) |

---

## 5. Benchmark Results, Generalization & Explainable AI

### Complete 14-Run Benchmark Leaderboard (Held-Out Test Splits)

| Domain | Split Strategy | Model | Accuracy | Precision | Recall | Macro F1 | ROC-AUC |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `machine_fault` | `stratified` | **RandomForest** | **89.78%** | 90.30% | 89.82% | **89.75%** | 95.79% |
| `machine_fault` | `stratified` | **Calibrated SVM** | 89.05% | 90.05% | 89.11% | 88.99% | **96.74%** |
| `machine_fault` | `stratified` | **XGBoost** | 86.86% | 87.13% | 86.89% | 86.84% | 94.93% |
| `machine_fault` | `stratified` | **2D-CNN (ResNet18)** | 84.67% | 84.85% | 84.70% | 84.66% | 94.39% |
| `machine_fault` | `unsupervised_normal_only` | **IsolationForest** | 58.39% | 59.54% | 58.51% | 57.29% | 60.12% |
| `machine_fault` | `unsupervised_normal_only` | **OneClassSVM** | 56.20% | 56.41% | 56.13% | 55.67% | 61.87% |
| `speech_emotion` | `stratified` | **2D-CNN (ResNet18)** | **79.63%** | 81.78% | 78.62% | **79.55%** | **97.05%** |
| `speech_emotion` | `stratified` | **Calibrated SVM** | 69.91% | 69.58% | 68.61% | 68.91% | 92.18% |
| `speech_emotion` | `stratified` | **XGBoost** | 64.35% | 63.33% | 62.53% | 62.59% | 92.10% |
| `speech_emotion` | `stratified` | **RandomForest** | 60.65% | 60.23% | 59.96% | 58.86% | 90.65% |
| `speech_emotion` | `speaker_independent` | **2D-CNN (ResNet18)** | **69.17%** | 70.99% | 69.92% | **68.30%** | **93.90%** |
| `speech_emotion` | `speaker_independent` | **Calibrated SVM** | 52.08% | 54.32% | 51.17% | 51.07% | 85.21% |
| `speech_emotion` | `speaker_independent` | **XGBoost** | 50.83% | 53.23% | 50.00% | 50.46% | 84.78% |
| `speech_emotion` | `speaker_independent` | **RandomForest** | 46.67% | 45.86% | 46.09% | 44.05% | 83.66% |

![Supervised Benchmark Comparison](figures/benchmark_comparison.png)

### Key Analytical Findings

1. **Domain-Matched Inductive Bias:** On stationary industrial pump audio, global 111-feature tree/kernel ensembles (`RandomForest` 89.78%, `SVM` 89.05%) slightly outperform ResNet18 (84.67%) because fault signatures manifest consistently across frequency statistics. Conversely, on dynamic 8-class speech emotion, ResNet18 (`79.63%`) outperforms tabular models by **+9.7 to +19.0 pp** by capturing temporal formant and pitch contours.
2. **Speaker-Independent Generalization:** When evaluated strictly on unseen speakers (Actors 21–24), tabular models drop 13.5–17.8 pp, whereas **ResNet18 retains 69.17% accuracy and 93.90% ROC-AUC**, proving stronger speaker-invariant emotion representation.
3. **Supervised vs. Normal-Only Anomaly Detection:** Fitting `IsolationForest` (58.39%) and `OneClassSVM` (56.20%) strictly on normal pump recordings quantifies the ~30 pp gap in zero-fault-label industrial settings, motivating supervised fault collection or deep reconstruction autoencoders.

| MIMII Pump ROC Curves | RAVDESS Speech Emotion ROC Curves |
| :---: | :---: |
| ![ROC Machine Fault](figures/roc_curves_machine_fault.png) | ![ROC Speech Emotion](figures/roc_curves_speech_emotion.png) |

### Explainability (SHAP + Grad-CAM) & Convergence

Global **SHAP** analysis confirms that `pitch_f0_max` (newly added in v2) is the #1 acoustic driver for pump fault classification alongside lower MFCC bands, while `mfcc_2_mean` and pitch variability dominate RAVDESS emotion separation. Meanwhile, `ResNet18` exhibits smooth `CosineAnnealingLR` convergence (best validation Macro F1 at epoch 16 on Pump and epoch 19 on RAVDESS), and `layer4[-1]` **Grad-CAM** overlays highlight salient time-frequency bands on single predictions.

| Global SHAP Top-15 Features | ResNet18 Training & Validation Curves |
| :---: | :---: |
| ![Global SHAP](figures/shap_top_features.png) | ![CNN Learning Curves](figures/cnn_learning_curves.png) |

---

## 6. Interactive Application, Verification & Conclusions

- **4-View Streamlit Lab (`app.py`):** Provides **`Analyze`** (SQLite test picker with class filter, `Random`, and `Hard Sample` buttons, `.wav` upload, live microphone recording via `st.audio_input`, deduplicated session caching, plain-English SHAP drivers, and Grad-CAM overlays), **`Benchmarks`** (strategy switchers, Macro vs. Per-Class ROC drill-down, learning curves, and canonical 2-column confusion matrices), **`Database`** (read-only SQL explorer with CSV export), and **`Architecture`** (ER diagram, 300-DPI figure gallery, and one-click report regeneration).
- **Automated & Live Verification:** The `pytest` suite (`tests/test_suite.py`) passes **4/4** tests verifying 111 feature columns, read-only SQL guardrails, zero NaN/Inf values across all 2,352 database records, and end-to-end 4-model cached inference. Full interactive browser QA verified every view and control on `http://localhost:8501`.
- **Future Work:** Integrating self-supervised speech backbones (**Wav2Vec2 / HuBERT**) to push unseen-speaker accuracy above 80%, expanding MIMII experiments to fans/valves/sliders with convolutional autoencoders for normal-only detection, and exporting quantized **ONNX** models for real-time edge deployment.

---

## References

1. Purohit, H., Tanabe, R., Ichige, T., Endo, T., Nikaido, K., Suefusa, K., & Kawaguchi, Y. (2019). *MIMII Dataset: Sound Dataset for Malfunctioning Industrial Machine Investigation and Inspection*. DCASE 2020 Task 2, Zenodo DOI: `10.5281/zenodo.3678171`.
2. Livingstone, S. R., & Russo, F. A. (2018). *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS)*. *PLoS ONE*, 13(5): e0196391. Zenodo DOI: `10.5281/zenodo.1188976`.
3. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions (SHAP)*. *NeurIPS*.
4. Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. *ICCV*.
