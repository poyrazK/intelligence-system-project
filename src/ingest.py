"""Ingest raw WAV files into SQLite with stratified and speaker/machine group splits."""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

import soundfile as sf
from sklearn.model_selection import train_test_split

from db.database import get_session, init_db
from db.models import AudioSample
from src.config import DOMAINS, PROJECT_ROOT, RAW_DIR, SEED


def _parse_metadata(domain: str, filename: str) -> Dict[str, str]:
    if domain == "machine_fault":
        machine_match = re.search(r"(id_\d+)", filename)
        source_split = (
            "test"
            if filename.startswith("test_")
            else ("train" if filename.startswith("train_") else "test")
        )
        return {
            "machine_id": machine_match.group(1) if machine_match else "unknown",
            "original_split": source_split,
        }
    if domain == "speech_emotion":
        parts = Path(filename).stem.split("-")
        actor_str = parts[6] if len(parts) > 6 else "00"
        actor_num = int(actor_str) if actor_str.isdigit() else 0
        return {
            "actor_id": actor_str,
            "gender": "male" if actor_num % 2 == 1 else "female",
            "intensity": "normal" if (len(parts) > 3 and parts[3] == "01") else "strong",
            "statement": parts[4] if len(parts) > 4 else "unknown",
            "repetition": parts[5] if len(parts) > 5 else "unknown",
        }
    return {}


def _compute_group_split(domain: str, meta: Dict[str, str]) -> str:
    """Compute deterministic speaker-independent (RAVDESS) or machine-ID-grouped (MIMII) split."""
    if domain == "speech_emotion":
        actor_str = meta.get("actor_id", "00")
        actor_num = int(actor_str) if actor_str.isdigit() else 0
        if 1 <= actor_num <= 16:
            return "train"
        if 17 <= actor_num <= 20:
            return "val"
        return "test"

    if domain == "machine_fault":
        machine_id = meta.get("machine_id", "")
        if machine_id in ("id_00", "id_02"):
            return "train"
        if machine_id == "id_04":
            return "val"
        return "test"

    return "train"


def ingest_domain(domain: str) -> int:
    """Scan raw WAVs for a domain, assign stratified + group splits, and insert into SQLite."""
    cfg = DOMAINS[domain]
    domain_dir = RAW_DIR / domain
    if not domain_dir.exists():
        raise FileNotFoundError(f"Raw directory does not exist: {domain_dir}")

    records: List[dict] = []
    stratify_keys: List[str] = []

    for label in cfg["classes"]:
        class_dir = domain_dir / label
        if not class_dir.exists():
            continue
        for wav_path in sorted(class_dir.glob("*.wav")):
            try:
                info = sf.info(str(wav_path))
            except Exception as exc:
                print(f"[Ingest] Warning: skipping unreadable file {wav_path}: {exc}")
                continue

            rel_path = wav_path.relative_to(PROJECT_ROOT).as_posix()
            meta = _parse_metadata(domain, wav_path.name)
            strat_key = f"{label}_{meta.get('machine_id', '')}" if domain == "machine_fault" else label

            records.append(
                {
                    "domain": domain,
                    "source_dataset": cfg["source_dataset"],
                    "file_path": rel_path,
                    "filename": wav_path.name,
                    "label": label,
                    "group_split": _compute_group_split(domain, meta),
                    "duration_sec": float(info.duration),
                    "sample_rate": int(info.samplerate),
                    "metadata_json": json.dumps(meta, ensure_ascii=False),
                }
            )
            stratify_keys.append(strat_key)

    if not records:
        print(f"[Ingest] No WAV files found for domain '{domain}'.")
        return 0

    indices = list(range(len(records)))
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.30,
        random_state=SEED,
        stratify=stratify_keys,
    )
    temp_strat = [stratify_keys[i] for i in temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=SEED,
        stratify=temp_strat,
    )

    split_map: Dict[int, str] = {}
    for i in train_idx:
        split_map[i] = "train"
    for i in val_idx:
        split_map[i] = "val"
    for i in test_idx:
        split_map[i] = "test"

    inserted = 0
    with get_session() as session:
        existing_paths = {
            row[0]
            for row in session.query(AudioSample.file_path)
            .filter(AudioSample.domain == domain)
            .all()
        }

        new_samples: List[AudioSample] = []
        for idx, rec in enumerate(records):
            if rec["file_path"] in existing_paths:
                continue
            new_samples.append(
                AudioSample(
                    domain=rec["domain"],
                    source_dataset=rec["source_dataset"],
                    file_path=rec["file_path"],
                    filename=rec["filename"],
                    label=rec["label"],
                    split=split_map[idx],
                    group_split=rec["group_split"],
                    duration_sec=rec["duration_sec"],
                    sample_rate=rec["sample_rate"],
                    metadata_json=rec["metadata_json"],
                )
            )
        if new_samples:
            session.add_all(new_samples)
            inserted = len(new_samples)

    print(
        f"[Ingest] {domain}: scanned {len(records)} files "
        f"(stratified train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}), inserted {inserted} new rows."
    )
    return inserted


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest raw audio datasets into SQLite.")
    parser.add_argument(
        "--domain",
        choices=["all", "machine_fault", "speech_emotion"],
        default="all",
    )
    args = parser.parse_args()

    init_db()
    domains = list(DOMAINS.keys()) if args.domain == "all" else [args.domain]
    for d in domains:
        ingest_domain(d)


if __name__ == "__main__":
    main()
