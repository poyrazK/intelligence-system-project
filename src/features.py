"""Audio signal preprocessing, 111-feature extraction, and 3-channel Mel-spectrogram caching."""

import argparse
from pathlib import Path
from typing import Dict, Tuple, Union

import librosa
import numpy as np
from tqdm import tqdm

from db.database import get_session, init_db
from db.models import AudioFeature, AudioSample
from src.config import DOMAINS, N_CHROMA, N_CONTRAST, N_MFCC, PROJECT_ROOT, SPEC_DIR


def _safe_float(val: float) -> float:
    return float(np.nan_to_num(val, nan=0.0, posinf=0.0, neginf=0.0))


def load_and_normalize_audio(audio_source: Union[str, Path], domain: str) -> Tuple[np.ndarray, int]:
    """Load audio, optionally trim silence, and pad/crop to fixed domain duration."""
    cfg = DOMAINS[domain]
    sr = cfg["sr"]
    target_len = int(sr * cfg["duration"])

    y, _ = librosa.load(str(audio_source), sr=sr, mono=True)

    if cfg["trim_silence"] and len(y) > 0:
        y_trimmed, _ = librosa.effects.trim(y, top_db=25)
        if len(y_trimmed) >= int(0.25 * sr):
            y = y_trimmed

    peak = float(np.max(np.abs(y))) if len(y) > 0 else 0.0
    if peak > 1e-6:
        y = y / peak

    if len(y) < target_len:
        pad_total = target_len - len(y)
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        y = np.pad(y, (pad_left, pad_right), mode="constant")
    elif len(y) > target_len:
        start = (len(y) - target_len) // 2
        y = y[start : start + target_len]

    return y.astype(np.float32), sr


def waveform_to_mel3ch(y: np.ndarray, domain: str) -> np.ndarray:
    """Compute a (3, 64, 128) tensor: [Log-Mel, Delta, Delta-Delta]."""
    cfg = DOMAINS[domain]
    sr = cfg["sr"]
    n_fft = cfg["n_fft"]
    hop_length = cfg["hop_length"]
    n_mels = cfg["n_mels"]
    target_frames = cfg["target_frames"]

    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, fmax=sr // 2
    )
    mel_db = librosa.power_to_db(mel, ref=np.max).astype(np.float32)

    if mel_db.shape[1] < target_frames:
        pad_w = target_frames - mel_db.shape[1]
        mel_db = np.pad(
            mel_db, ((0, 0), (0, pad_w)), mode="constant", constant_values=float(np.min(mel_db))
        )
    elif mel_db.shape[1] > target_frames:
        start = (mel_db.shape[1] - target_frames) // 2
        mel_db = mel_db[:, start : start + target_frames]

    delta_w = min(9, mel_db.shape[1] if mel_db.shape[1] % 2 == 1 else mel_db.shape[1] - 1)
    delta_w = max(3, delta_w)
    mel_delta = librosa.feature.delta(mel_db, order=1, width=delta_w).astype(np.float32)
    mel_delta2 = librosa.feature.delta(mel_db, order=2, width=delta_w).astype(np.float32)

    mel_3ch = np.stack([mel_db, mel_delta, mel_delta2], axis=0).astype(np.float32)
    return np.nan_to_num(mel_3ch, nan=0.0, posinf=0.0, neginf=0.0)


def augment_waveform(y: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Apply lightweight waveform augmentation (time roll, gain jitter, mild Gaussian noise)."""
    max_shift = max(1, int(0.10 * len(y)))
    shift = int(rng.integers(-max_shift, max_shift + 1))
    y_aug = np.roll(y, shift)
    gain = float(rng.uniform(0.85, 1.15))
    noise_level = float(rng.uniform(0.002, 0.008))
    y_aug = y_aug * gain + rng.normal(0.0, noise_level, size=len(y_aug)).astype(np.float32)
    peak = float(np.max(np.abs(y_aug))) if len(y_aug) > 0 else 0.0
    if peak > 1e-6:
        y_aug = y_aug / peak
    return y_aug.astype(np.float32)


def extract_audio_representations(
    audio_source: Union[str, Path], domain: str
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray, int]:
    """Extract 111 tabular features, (3, 64, 128) Mel-spectrogram, MFCC matrix, and waveform."""
    cfg = DOMAINS[domain]
    y, sr = load_and_normalize_audio(audio_source, domain)
    n_fft = cfg["n_fft"]

    # 1. MFCCs + Delta + Delta-Delta
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=n_fft, hop_length=512)
    if mfcc.shape[1] < 5:
        mfcc = np.pad(mfcc, ((0, 0), (0, 5 - mfcc.shape[1])), mode="edge")
    delta_width = min(9, mfcc.shape[1] if mfcc.shape[1] % 2 == 1 else mfcc.shape[1] - 1)
    delta_width = max(3, delta_width)
    delta_mfcc = librosa.feature.delta(mfcc, order=1, width=delta_width)
    delta2_mfcc = librosa.feature.delta(mfcc, order=2, width=delta_width)

    # 2. Chroma STFT (12) & Spectral Contrast (7)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=n_fft, hop_length=512)
    contrast = librosa.feature.spectral_contrast(
        y=y, sr=sr, n_fft=n_fft, hop_length=512, n_bands=N_CONTRAST - 1
    )

    # 3. Pitch / F0 via YIN (voiced frames in 55..495 Hz)
    f0 = librosa.yin(y, fmin=50, fmax=500, sr=sr, frame_length=n_fft, hop_length=512)
    voiced = f0[(f0 > 55.0) & (f0 < 495.0) & np.isfinite(f0)]
    if len(voiced) > 0:
        f0_mean = _safe_float(np.mean(voiced))
        f0_std = _safe_float(np.std(voiced))
        f0_min = _safe_float(np.min(voiced))
        f0_max = _safe_float(np.max(voiced))
    else:
        f0_mean = f0_std = f0_min = f0_max = 0.0

    # 4. Spectral & energy features
    zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=n_fft, hop_length=512)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=n_fft, hop_length=512)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=n_fft, hop_length=512)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=n_fft, hop_length=512)[0]
    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=512)[0]

    feature_dict: Dict[str, float] = {}
    for i in range(N_MFCC):
        feature_dict[f"mfcc_{i + 1}_mean"] = _safe_float(np.mean(mfcc[i]))
        feature_dict[f"mfcc_{i + 1}_std"] = _safe_float(np.std(mfcc[i]))
        feature_dict[f"delta_mfcc_{i + 1}_mean"] = _safe_float(np.mean(delta_mfcc[i]))
        feature_dict[f"delta2_mfcc_{i + 1}_mean"] = _safe_float(np.mean(delta2_mfcc[i]))

    for i in range(N_CHROMA):
        feature_dict[f"chroma_{i + 1}_mean"] = _safe_float(np.mean(chroma[i]))

    for i in range(N_CONTRAST):
        feature_dict[f"spectral_contrast_{i + 1}_mean"] = _safe_float(np.mean(contrast[i]))

    feature_dict["pitch_f0_mean"] = f0_mean
    feature_dict["pitch_f0_std"] = f0_std
    feature_dict["pitch_f0_min"] = f0_min
    feature_dict["pitch_f0_max"] = f0_max

    feature_dict["zcr_mean"] = _safe_float(np.mean(zcr))
    feature_dict["zcr_std"] = _safe_float(np.std(zcr))
    feature_dict["spectral_centroid_mean"] = _safe_float(np.mean(centroid))
    feature_dict["spectral_centroid_std"] = _safe_float(np.std(centroid))
    feature_dict["spectral_bandwidth_mean"] = _safe_float(np.mean(bandwidth))
    feature_dict["spectral_rolloff_mean"] = _safe_float(np.mean(rolloff))
    feature_dict["rms_mean"] = _safe_float(np.mean(rms))
    feature_dict["rms_std"] = _safe_float(np.std(rms))

    # 5. 3-Channel Log-Mel Spectrogram (3, 64, 128)
    mel_3ch = waveform_to_mel3ch(y, domain)
    return feature_dict, mel_3ch, mfcc.astype(np.float32), y, sr


def extract_features_for_domain(domain: str, batch_size: int = 100) -> int:
    """Extract 111 features + 3-channel Mel-spectrograms and regenerate missing .npy files."""
    spec_dir = SPEC_DIR / domain
    spec_dir.mkdir(parents=True, exist_ok=True)

    with get_session() as session:
        samples = (
            session.query(AudioSample)
            .outerjoin(AudioFeature, AudioSample.id == AudioFeature.sample_id)
            .filter(AudioSample.domain == domain, AudioFeature.id.is_(None))
            .order_by(AudioSample.id)
            .all()
        )

    total_saved = 0
    if samples:
        print(f"[Features] Extracting 111 features + 3-ch Mel-Spectrograms for {len(samples)} '{domain}' samples...")
        pending: list[AudioFeature] = []

        for sample in tqdm(samples, desc=f"features:{domain}"):
            wav_abs = PROJECT_ROOT / sample.file_path
            feat_dict, mel_3ch, _, _, _ = extract_audio_representations(wav_abs, domain)

            spec_path = spec_dir / f"{sample.id}.npy"
            np.save(spec_path, mel_3ch)
            rel_spec_path = spec_path.relative_to(PROJECT_ROOT).as_posix()

            pending.append(
                AudioFeature(
                    sample_id=sample.id,
                    mel_spec_path=rel_spec_path,
                    **feat_dict,
                )
            )

            if len(pending) >= batch_size:
                with get_session() as session:
                    session.add_all(pending)
                total_saved += len(pending)
                pending.clear()

        if pending:
            with get_session() as session:
                session.add_all(pending)
            total_saved += len(pending)

        print(f"[Features] Saved {total_saved} AudioFeature rows and 3-ch Mel-spectrograms for '{domain}'.")

    # Regenerate any missing cached .npy spectrograms (e.g., on a fresh clone using committed SQLite DB)
    with get_session() as session:
        existing_pairs = (
            session.query(AudioSample.file_path, AudioFeature.mel_spec_path)
            .join(AudioFeature, AudioSample.id == AudioFeature.sample_id)
            .filter(AudioSample.domain == domain)
            .order_by(AudioSample.id)
            .all()
        )

    missing_specs = [
        (file_path, mel_spec_path)
        for file_path, mel_spec_path in existing_pairs
        if not (PROJECT_ROOT / mel_spec_path).exists()
    ]

    regenerated = 0
    if missing_specs:
        print(f"[Features] Regenerating {len(missing_specs)} missing 3-ch Mel-spectrograms for '{domain}'...")
        for file_path, mel_spec_path in tqdm(missing_specs, desc=f"specs:{domain}"):
            wav_abs = PROJECT_ROOT / file_path
            spec_path = PROJECT_ROOT / mel_spec_path
            spec_path.parent.mkdir(parents=True, exist_ok=True)
            y, _ = load_and_normalize_audio(wav_abs, domain)
            mel_3ch = waveform_to_mel3ch(y, domain)
            np.save(spec_path, mel_3ch)
            regenerated += 1
        print(f"[Features] Regenerated {regenerated} missing 3-ch Mel-spectrograms for '{domain}'.")
    elif not samples:
        print(f"[Features] All samples and spectrograms for '{domain}' are up to date.")

    return total_saved + regenerated


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract audio features into SQLite.")
    parser.add_argument(
        "--domain",
        choices=["all", "machine_fault", "speech_emotion"],
        default="all",
    )
    args = parser.parse_args()

    init_db()
    domains = list(DOMAINS.keys()) if args.domain == "all" else [args.domain]
    for d in domains:
        extract_features_for_domain(d)


if __name__ == "__main__":
    main()
