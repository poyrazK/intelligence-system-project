"""ORM table definitions for audio samples, features, model runs, and predictions."""

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from db.database import Base
from src.config import FEATURE_COLUMNS


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class AudioSample(Base):
    """Registry of raw audio files and their stratified and group-based splits."""

    __tablename__ = "audio_samples"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    domain: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    source_dataset: Mapped[str] = mapped_column(String(128), nullable=False)
    file_path: Mapped[str] = mapped_column(String(512), unique=True, nullable=False)
    filename: Mapped[str] = mapped_column(String(256), nullable=False)
    label: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    split: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    group_split: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    duration_sec: Mapped[float] = mapped_column(Float, nullable=False)
    sample_rate: Mapped[int] = mapped_column(Integer, nullable=False)
    metadata_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    feature: Mapped[Optional["AudioFeature"]] = relationship(
        back_populates="sample", uselist=False, cascade="all, delete-orphan"
    )
    predictions: Mapped[list["Prediction"]] = relationship(back_populates="sample")


class AudioFeature(Base):
    """Extracted 111 acoustic features and 3-channel Mel-spectrogram path."""

    __tablename__ = "audio_features"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sample_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("audio_samples.id", ondelete="CASCADE"), unique=True, index=True, nullable=False
    )
    mel_spec_path: Mapped[str] = mapped_column(String(512), nullable=False)
    extracted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    sample: Mapped["AudioSample"] = relationship(back_populates="feature")


# Dynamically attach all 111 scalar feature Float columns so schema matches FEATURE_COLUMNS exactly.
for _col_name in FEATURE_COLUMNS:
    setattr(AudioFeature, _col_name, mapped_column(Float, nullable=False))


class ModelRun(Base):
    """Trained model benchmark run with hyperparameters, ROC curves, learning curves, and test metrics."""

    __tablename__ = "model_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    domain: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    split_strategy: Mapped[str] = mapped_column(String(32), index=True, default="stratified", nullable=False)
    model_name: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    feature_type: Mapped[str] = mapped_column(String(64), nullable=False)
    hyperparams_json: Mapped[str] = mapped_column(Text, nullable=False)
    train_size: Mapped[int] = mapped_column(Integer, nullable=False)
    val_size: Mapped[int] = mapped_column(Integer, nullable=False)
    test_size: Mapped[int] = mapped_column(Integer, nullable=False)
    accuracy: Mapped[float] = mapped_column(Float, nullable=False)
    precision_macro: Mapped[float] = mapped_column(Float, nullable=False)
    recall_macro: Mapped[float] = mapped_column(Float, nullable=False)
    f1_macro: Mapped[float] = mapped_column(Float, nullable=False)
    roc_auc: Mapped[float] = mapped_column(Float, nullable=False)
    confusion_matrix_json: Mapped[str] = mapped_column(Text, nullable=False)
    class_labels_json: Mapped[str] = mapped_column(Text, nullable=False)
    classification_report_json: Mapped[str] = mapped_column(Text, nullable=False)
    roc_curves_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    history_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    training_time_sec: Mapped[float] = mapped_column(Float, nullable=False)
    artifact_path: Mapped[str] = mapped_column(String(512), nullable=False)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    predictions: Mapped[list["Prediction"]] = relationship(
        back_populates="model_run", cascade="all, delete-orphan"
    )


class Prediction(Base):
    """Individual model predictions from test evaluation and live UI inference."""

    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    domain: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    sample_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("audio_samples.id", ondelete="SET NULL"), nullable=True
    )
    input_filename: Mapped[str] = mapped_column(String(256), nullable=False)
    model_run_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("model_runs.id", ondelete="CASCADE"), index=True, nullable=False
    )
    true_label: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    predicted_label: Mapped[str] = mapped_column(String(64), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    probabilities_json: Mapped[str] = mapped_column(Text, nullable=False)
    inference_source: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    predicted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    sample: Mapped[Optional["AudioSample"]] = relationship(back_populates="predictions")
    model_run: Mapped["ModelRun"] = relationship(back_populates="predictions")
