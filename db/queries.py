"""Reusable analytical SQL queries and safe read-only SQL executor."""

import re
from typing import Dict, TypedDict

import pandas as pd

from db.database import engine


class NamedQuery(TypedDict):
    title: str
    description: str
    sql: str


PREBUILT_QUERIES: Dict[str, NamedQuery] = {
    "split_distribution": {
        "title": "Dataset & Train/Val/Test Split Distribution",
        "description": "Lists stratified train, validation, and test sample counts and average duration for each domain and class.",
        "sql": """
SELECT
    domain,
    label,
    SUM(CASE WHEN split = 'train' THEN 1 ELSE 0 END) AS train_count,
    SUM(CASE WHEN split = 'val' THEN 1 ELSE 0 END) AS val_count,
    SUM(CASE WHEN split = 'test' THEN 1 ELSE 0 END) AS test_count,
    COUNT(*) AS total_count,
    ROUND(AVG(duration_sec), 2) AS avg_duration_sec
FROM audio_samples
GROUP BY domain, label
ORDER BY domain, label;
""".strip(),
    },
    "model_leaderboard": {
        "title": "Model Benchmark Leaderboard (Latest Runs by Strategy)",
        "description": "Returns Accuracy, F1-Score, and ROC-AUC of the most recently trained model per domain, split strategy, and algorithm.",
        "sql": """
WITH latest_runs AS (
    SELECT MAX(id) AS max_id
    FROM model_runs
    GROUP BY domain, split_strategy, model_name
)
SELECT
    mr.id AS run_id,
    mr.domain,
    mr.split_strategy,
    mr.model_name,
    mr.feature_type,
    ROUND(mr.accuracy * 100, 2) AS accuracy_pct,
    ROUND(mr.precision_macro * 100, 2) AS precision_pct,
    ROUND(mr.recall_macro * 100, 2) AS recall_pct,
    ROUND(mr.f1_macro * 100, 2) AS f1_macro_pct,
    ROUND(mr.roc_auc * 100, 2) AS roc_auc_pct,
    ROUND(mr.training_time_sec, 2) AS train_sec,
    mr.trained_at
FROM model_runs mr
JOIN latest_runs lr ON mr.id = lr.max_id
ORDER BY mr.domain, mr.split_strategy, mr.f1_macro DESC;
""".strip(),
    },
    "speaker_vs_stratified": {
        "title": "RAVDESS: Speaker-Dependent vs. Speaker-Independent Generalization",
        "description": "Compares standard stratified split accuracy against strict speaker-independent evaluation (unseen actors 21-24).",
        "sql": """
WITH latest_runs AS (
    SELECT MAX(id) AS max_id
    FROM model_runs
    WHERE domain = 'speech_emotion'
    GROUP BY split_strategy, model_name
)
SELECT
    mr.model_name,
    mr.split_strategy,
    mr.train_size,
    mr.test_size,
    ROUND(mr.accuracy * 100, 2) AS accuracy_pct,
    ROUND(mr.f1_macro * 100, 2) AS f1_macro_pct,
    ROUND(mr.roc_auc * 100, 2) AS roc_auc_pct
FROM model_runs mr
JOIN latest_runs lr ON mr.id = lr.max_id
ORDER BY mr.model_name, mr.split_strategy;
""".strip(),
    },
    "supervised_vs_unsupervised": {
        "title": "MIMII Pump: Supervised vs. Unsupervised Anomaly Detection",
        "description": "Compares supervised models against normal-only unsupervised anomaly detectors (One-Class SVM, Isolation Forest).",
        "sql": """
WITH latest_runs AS (
    SELECT MAX(id) AS max_id
    FROM model_runs
    WHERE domain = 'machine_fault'
    GROUP BY split_strategy, model_name
)
SELECT
    mr.model_name,
    mr.split_strategy,
    mr.train_size,
    mr.test_size,
    ROUND(mr.accuracy * 100, 2) AS accuracy_pct,
    ROUND(mr.f1_macro * 100, 2) AS f1_macro_pct,
    ROUND(mr.roc_auc * 100, 2) AS roc_auc_pct
FROM model_runs mr
JOIN latest_runs lr ON mr.id = lr.max_id
ORDER BY mr.split_strategy, mr.f1_macro DESC;
""".strip(),
    },
    "acoustic_profile": {
        "title": "Average Acoustic Feature Profile by Class (MFCC, Pitch F0, ZCR, RMS)",
        "description": "Summarizes mean MFCC 1-3, Pitch F0, spectral centroid, zero-crossing rate (ZCR), and RMS energy per domain and class.",
        "sql": """
SELECT
    s.domain,
    s.label,
    COUNT(*) AS sample_count,
    ROUND(AVG(f.mfcc_1_mean), 2) AS avg_mfcc_1,
    ROUND(AVG(f.mfcc_2_mean), 2) AS avg_mfcc_2,
    ROUND(AVG(f.pitch_f0_mean), 1) AS avg_pitch_hz,
    ROUND(AVG(f.spectral_centroid_mean), 1) AS avg_spec_centroid_hz,
    ROUND(AVG(f.zcr_mean), 4) AS avg_zcr,
    ROUND(AVG(f.rms_mean), 4) AS avg_rms
FROM audio_samples s
JOIN audio_features f ON s.id = f.sample_id
GROUP BY s.domain, s.label
ORDER BY s.domain, s.label;
""".strip(),
    },
    "per_class_accuracy": {
        "title": "Per-Class Test Accuracy Across Stratified Supervised Models",
        "description": "Joins predictions and model_runs to compute test accuracy and average confidence per class for stratified models.",
        "sql": """
WITH latest_runs AS (
    SELECT MAX(id) AS max_id
    FROM model_runs
    WHERE split_strategy = 'stratified'
    GROUP BY domain, model_name
)
SELECT
    p.domain,
    mr.model_name,
    p.true_label,
    COUNT(*) AS test_samples,
    SUM(CASE WHEN p.true_label = p.predicted_label THEN 1 ELSE 0 END) AS correct_count,
    ROUND(100.0 * SUM(CASE WHEN p.true_label = p.predicted_label THEN 1 ELSE 0 END) / COUNT(*), 2) AS class_accuracy_pct,
    ROUND(AVG(p.confidence) * 100, 2) AS avg_confidence_pct
FROM predictions p
JOIN model_runs mr ON p.model_run_id = mr.id
JOIN latest_runs lr ON mr.id = lr.max_id
WHERE p.inference_source = 'test_eval'
GROUP BY p.domain, mr.model_name, p.true_label
ORDER BY p.domain, mr.model_name, p.true_label;
""".strip(),
    },
    "recent_live_predictions": {
        "title": "Recent Live UI Predictions (live_ui)",
        "description": "History of predictions logged to SQLite from uploaded, recorded, or selected test audio in the UI.",
        "sql": """
SELECT
    p.id,
    p.domain,
    p.input_filename,
    mr.model_name,
    p.true_label,
    p.predicted_label,
    ROUND(p.confidence * 100, 2) AS confidence_pct,
    p.predicted_at
FROM predictions p
JOIN model_runs mr ON p.model_run_id = mr.id
WHERE p.inference_source = 'live_ui'
ORDER BY p.id DESC
LIMIT 50;
""".strip(),
    },
}

_FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|PRAGMA|ATTACH|DETACH|VACUUM)\b",
    re.IGNORECASE,
)


def run_readonly_sql(query: str) -> pd.DataFrame:
    """Execute a validated read-only SELECT or WITH SQL query and return a DataFrame."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("SQL query cannot be empty.")

    stripped = cleaned.rstrip(";").strip()
    if ";" in stripped:
        raise ValueError("For safety, only a single SELECT query can be executed.")

    upper_start = stripped.lstrip().upper()
    if not (upper_start.startswith("SELECT") or upper_start.startswith("WITH")):
        raise ValueError("Only read-only queries starting with SELECT or WITH are allowed.")

    if _FORBIDDEN_SQL_PATTERN.search(stripped):
        raise ValueError("Query is not read-only; data-modifying keywords are blocked.")

    with engine.connect() as conn:
        return pd.read_sql_query(stripped, conn)


def get_table_counts() -> Dict[str, int]:
    """Return row counts for all four core SQLite tables."""
    tables = ["audio_samples", "audio_features", "model_runs", "predictions"]
    counts: Dict[str, int] = {}
    with engine.connect() as conn:
        for table in tables:
            df = pd.read_sql_query(f"SELECT COUNT(*) AS cnt FROM {table}", conn)
            counts[table] = int(df["cnt"].iloc[0])
    return counts
