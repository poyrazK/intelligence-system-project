"""Central configuration for Project #24: Dual-Domain Audio Intelligence System."""

from pathlib import Path
from typing import Dict, List, TypedDict


class DomainConfig(TypedDict):
    display_name: str
    short_name: str
    source_dataset: str
    sr: int
    duration: float
    trim_silence: bool
    n_fft: int
    hop_length: int
    n_mels: int
    target_frames: int
    classes: List[str]


PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
SPEC_DIR: Path = DATA_DIR / "spectrograms"
MODELS_DIR: Path = PROJECT_ROOT / "models"
DOCS_DIR: Path = PROJECT_ROOT / "docs"
FIGURES_DIR: Path = DOCS_DIR / "figures"
DB_PATH: Path = DATA_DIR / "audio_intelligence.db"
DATABASE_URL: str = f"sqlite:///{DB_PATH}"

SEED: int = 42
N_MFCC: int = 20
N_CHROMA: int = 12
N_CONTRAST: int = 7

DOMAINS: Dict[str, DomainConfig] = {
    "machine_fault": {
        "display_name": "Machine Fault Detection (MIMII Pump)",
        "short_name": "Machine Fault",
        "source_dataset": "DCASE2020_MIMII_Pump",
        "sr": 16000,
        "duration": 10.0,
        "trim_silence": False,
        "n_fft": 1024,
        "hop_length": 1251,
        "n_mels": 64,
        "target_frames": 128,
        "classes": ["normal", "anomaly"],
    },
    "speech_emotion": {
        "display_name": "Speech Emotion Recognition (RAVDESS English)",
        "short_name": "Speech Emotion",
        "source_dataset": "RAVDESS_English",
        "sr": 16000,
        "duration": 3.0,
        "trim_silence": True,
        "n_fft": 1024,
        "hop_length": 375,
        "n_mels": 64,
        "target_frames": 128,
        "classes": [
            "angry",
            "calm",
            "disgust",
            "fearful",
            "happy",
            "neutral",
            "sad",
            "surprised",
        ],
    },
}

FEATURE_COLUMNS: List[str] = (
    [f"mfcc_{i}_mean" for i in range(1, N_MFCC + 1)]
    + [f"mfcc_{i}_std" for i in range(1, N_MFCC + 1)]
    + [f"delta_mfcc_{i}_mean" for i in range(1, N_MFCC + 1)]
    + [f"delta2_mfcc_{i}_mean" for i in range(1, N_MFCC + 1)]
    + [f"chroma_{i}_mean" for i in range(1, N_CHROMA + 1)]
    + [f"spectral_contrast_{i}_mean" for i in range(1, N_CONTRAST + 1)]
    + [
        "pitch_f0_mean",
        "pitch_f0_std",
        "pitch_f0_min",
        "pitch_f0_max",
        "zcr_mean",
        "zcr_std",
        "spectral_centroid_mean",
        "spectral_centroid_std",
        "spectral_bandwidth_mean",
        "spectral_rolloff_mean",
        "rms_mean",
        "rms_std",
    ]
)


def ensure_directories() -> None:
    """Create standard workspace directories if they do not exist."""
    for d in [DATA_DIR, RAW_DIR, SPEC_DIR, MODELS_DIR, DOCS_DIR, FIGURES_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    for domain, cfg in DOMAINS.items():
        (SPEC_DIR / domain).mkdir(parents=True, exist_ok=True)
        (MODELS_DIR / domain).mkdir(parents=True, exist_ok=True)
        for cls_name in cfg["classes"]:
            (RAW_DIR / domain / cls_name).mkdir(parents=True, exist_ok=True)
