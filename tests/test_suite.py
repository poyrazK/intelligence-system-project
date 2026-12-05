"""Automated pytest verification suite for Project #24."""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import math
import pytest
import xgboost  # noqa: F401
import torch
torch.set_num_threads(1)

from db.database import get_session
from db.models import AudioFeature, AudioSample, ModelRun
from db.queries import run_readonly_sql
from src.config import FEATURE_COLUMNS, PROJECT_ROOT
from src.features import extract_audio_representations
from src.predict import predict_audio


def test_feature_columns_count():
    assert len(FEATURE_COLUMNS) == 111


def test_readonly_sql_guardrails():
    df = run_readonly_sql("SELECT COUNT(*) AS cnt FROM audio_samples")
    assert int(df["cnt"].iloc[0]) > 0

    for bad_sql in [
        "",
        "DROP TABLE audio_samples",
        "DELETE FROM predictions",
        "INSERT INTO model_runs VALUES (1)",
        "SELECT 1; SELECT 2",
        "PRAGMA table_info(audio_samples)",
    ]:
        with pytest.raises(ValueError):
            run_readonly_sql(bad_sql)


def test_database_integrity_and_splits():
    with get_session() as s:
        mf_samples = s.query(AudioSample).filter(AudioSample.domain == "machine_fault").count()
        se_samples = s.query(AudioSample).filter(AudioSample.domain == "speech_emotion").count()
        total_features = s.query(AudioFeature).count()
        assert mf_samples == 912
        assert se_samples == 1440
        assert total_features == mf_samples + se_samples

        # Ensure group_split and split are both valid and populated
        invalid_splits = (
            s.query(AudioSample)
            .filter(
                (~AudioSample.split.in_(["train", "val", "test"]))
                | (~AudioSample.group_split.in_(["train", "val", "test"]))
            )
            .count()
        )
        assert invalid_splits == 0

        # Check all expected model runs exist
        strat_mf = (
            s.query(ModelRun)
            .filter(ModelRun.domain == "machine_fault", ModelRun.split_strategy == "stratified")
            .count()
        )
        unsup_mf = (
            s.query(ModelRun)
            .filter(
                ModelRun.domain == "machine_fault",
                ModelRun.split_strategy == "unsupervised_normal_only",
            )
            .count()
        )
        strat_se = (
            s.query(ModelRun)
            .filter(ModelRun.domain == "speech_emotion", ModelRun.split_strategy == "stratified")
            .count()
        )
        spk_se = (
            s.query(ModelRun)
            .filter(
                ModelRun.domain == "speech_emotion",
                ModelRun.split_strategy == "speaker_independent",
            )
            .count()
        )
        assert strat_mf >= 4
        assert unsup_mf >= 2
        assert strat_se >= 4
        assert spk_se >= 4

        # Zero NaN/Inf across all stored feature rows
        for feat in s.query(AudioFeature).all():
            for col in FEATURE_COLUMNS:
                val = getattr(feat, col)
                assert val is not None and not math.isnan(val) and not math.isinf(val)


def test_feature_extraction_and_cached_inference():
    with get_session() as s:
        samples = {
            dom: s.query(AudioSample)
            .filter(AudioSample.domain == dom, AudioSample.split == "test")
            .first()
            for dom in ("machine_fault", "speech_emotion")
        }

    for dom, sample in samples.items():
        assert sample is not None
        wav_path = PROJECT_ROOT / sample.file_path
        feat_dict, mel_3ch, _, _, _ = extract_audio_representations(wav_path, dom)
        assert set(feat_dict.keys()) == set(FEATURE_COLUMNS)
        assert mel_3ch.shape == (3, 64, 128)
        assert all(not math.isnan(v) and not math.isinf(v) for v in feat_dict.values())

        res = predict_audio(wav_path, dom, sample.filename, sample.id, sample.label, log_to_db=False)
        assert set(res["models"].keys()) == {"SVM", "RandomForest", "XGBoost", "2D-CNN"}
        for mres in res["models"].values():
            assert abs(sum(mres["probabilities"].values()) - 1.0) < 1e-4

        assert len(res["xai"]["shap_top_features"]) == 12
        cam = res["xai"]["gradcam_map"]
        assert cam.shape == (64, 128)
        assert float(cam.min()) >= 0.0 and float(cam.max()) <= 1.0
