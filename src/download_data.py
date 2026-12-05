"""Automated dataset downloader for RAVDESS (English SER) and DCASE 2020 MIMII Pump."""

import argparse
import random
import re
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import requests
from tqdm import tqdm

from src.config import RAW_DIR, SEED, ensure_directories

RAVDESS_ZIP_URL = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"
MIMII_PUMP_ZIP_URL = "https://zenodo.org/records/3678171/files/dev_data_pump.zip?download=1"

RAVDESS_EMOTION_MAP: Dict[str, str] = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}


def _count_wavs(directory: Path) -> int:
    if not directory.exists():
        return 0
    return sum(1 for _ in directory.rglob("*.wav"))


def download_ravdess(force: bool = False) -> int:
    """Download RAVDESS English Speech Audio dataset and organize into emotion subdirectories."""
    target_root = RAW_DIR / "speech_emotion"
    existing_ravdess = list(target_root.rglob("03-01-*.wav")) if target_root.exists() else []
    all_classes_present = all((target_root / cls_name).exists() for cls_name in RAVDESS_EMOTION_MAP.values())
    if len(existing_ravdess) >= 1400 and all_classes_present and not force:
        print(f"[RAVDESS] Already present ({len(existing_ravdess)} WAV files). Skipping download.")
        return len(existing_ravdess)

    tmp_zip = RAW_DIR / "_tmp_ravdess.zip"
    try:
        print("[RAVDESS] Downloading Audio_Speech_Actors_01-24.zip (~208 MB) from Zenodo...")
        with requests.get(RAVDESS_ZIP_URL, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            total_size = int(resp.headers.get("content-length", 0))
            with open(tmp_zip, "wb") as f, tqdm(
                total=total_size,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc="ravdess.zip",
            ) as pbar:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))

        print("[RAVDESS] Extracting WAV files into 8 English emotion folders...")
        extracted = 0
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            for member in zf.namelist():
                if not member.endswith(".wav"):
                    continue
                basename = Path(member).name
                parts = Path(basename).stem.split("-")
                if len(parts) < 7:
                    continue
                emotion_code = parts[2]
                emotion_label = RAVDESS_EMOTION_MAP.get(emotion_code)
                if not emotion_label:
                    continue

                dest_dir = target_root / emotion_label
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest_path = dest_dir / basename
                with zf.open(member) as src_f, open(dest_path, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                extracted += 1

        print(f"[RAVDESS] Extracted {extracted} English speech emotion WAV files into {target_root}.")
        return extracted
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()
            print(f"[RAVDESS] Cleaned up temporary archive {tmp_zip.name}.")


def _extract_machine_id(filename: str) -> str:
    match = re.search(r"(id_\d+)", filename)
    return match.group(1) if match else "id_unknown"


def download_mimii_pump(force: bool = False) -> int:
    """Download DCASE 2020 MIMII Pump zip and selectively extract a balanced normal/anomaly subset."""
    target_root = RAW_DIR / "machine_fault"
    existing = _count_wavs(target_root)
    if existing >= 800 and not force:
        print(f"[MIMII Pump] Already present ({existing} WAV files). Skipping download.")
        return existing

    tmp_zip = RAW_DIR / "_tmp_dev_data_pump.zip"
    rng = random.Random(SEED)

    try:
        print("[MIMII Pump] Downloading dev_data_pump.zip (~1.03 GB) from Zenodo...")
        with requests.get(MIMII_PUMP_ZIP_URL, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            total_size = int(resp.headers.get("content-length", 0))
            with open(tmp_zip, "wb") as f, tqdm(
                total=total_size,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc="dev_data_pump.zip",
            ) as pbar:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))

        print("[MIMII Pump] Selectively extracting balanced normal & anomaly WAV files...")
        anomaly_by_id: Dict[str, List[str]] = defaultdict(list)
        test_normal_by_id: Dict[str, List[str]] = defaultdict(list)
        train_normal_by_id: Dict[str, List[str]] = defaultdict(list)

        with zipfile.ZipFile(tmp_zip, "r") as zf:
            for member in zf.namelist():
                if not member.endswith(".wav"):
                    continue
                basename = Path(member).name
                machine_id = _extract_machine_id(basename)
                if "/test/" in member and basename.startswith("anomaly_"):
                    anomaly_by_id[machine_id].append(member)
                elif "/test/" in member and basename.startswith("normal_"):
                    test_normal_by_id[machine_id].append(member)
                elif "/train/" in member and basename.startswith("normal_"):
                    train_normal_by_id[machine_id].append(member)

            if not anomaly_by_id:
                raise RuntimeError("No anomaly_*.wav entries found inside dev_data_pump.zip")

            normal_dir = target_root / "normal"
            anomaly_dir = target_root / "anomaly"
            normal_dir.mkdir(parents=True, exist_ok=True)
            anomaly_dir.mkdir(parents=True, exist_ok=True)

            extracted_total = 0
            for machine_id in sorted(anomaly_by_id.keys()):
                anom_members = sorted(anomaly_by_id[machine_id])
                target_n = len(anom_members)

                test_norms = sorted(test_normal_by_id.get(machine_id, []))
                train_norms = sorted(train_normal_by_id.get(machine_id, []))

                selected_norms = list(test_norms[:target_n])
                needed = target_n - len(selected_norms)
                if needed > 0:
                    if len(train_norms) < needed:
                        selected_norms.extend(train_norms)
                    else:
                        selected_norms.extend(rng.sample(train_norms, needed))

                for member in anom_members:
                    dest = anomaly_dir / Path(member).name
                    with zf.open(member) as src_f, open(dest, "wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f)
                    extracted_total += 1

                for member in selected_norms:
                    src_split = "test" if "/test/" in member else "train"
                    dest = normal_dir / f"{src_split}_{Path(member).name}"
                    with zf.open(member) as src_f, open(dest, "wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f)
                    extracted_total += 1

                print(
                    f"  - {machine_id}: extracted {len(anom_members)} anomaly, {len(selected_norms)} normal"
                )

        print(f"[MIMII Pump] Extracted {extracted_total} balanced WAV files into {target_root}.")
        return extracted_total
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()
            print(f"[MIMII Pump] Cleaned up temporary archive {tmp_zip.name}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download open-source datasets for Project #24.")
    parser.add_argument(
        "--domain",
        choices=["all", "speech_emotion", "machine_fault"],
        default="all",
        help="Which domain dataset to download.",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if files exist.")
    args = parser.parse_args()

    ensure_directories()

    if args.domain in ("all", "speech_emotion"):
        download_ravdess(force=args.force)
    if args.domain in ("all", "machine_fault"):
        download_mimii_pump(force=args.force)


if __name__ == "__main__":
    main()
