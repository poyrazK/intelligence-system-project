"""One-command pipeline orchestrator for Project #24 (Dual-Domain Audio Intelligence)."""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
import xgboost  # noqa: F401
import torch
torch.set_num_threads(1)

from db.database import init_db
from src.config import DOMAINS, ensure_directories
from src.download_data import download_mimii_pump, download_ravdess
from src.explain import compute_global_shap
from src.features import extract_features_for_domain
from src.generate_report_docs import generate_report_artifacts
from src.ingest import ingest_domain
from src.train_classic import train_classic_for_domain
from src.train_cnn import train_cnn_for_domain
from src.train_unsupervised import train_unsupervised_for_machine_fault


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Project #24 pipeline.")
    parser.add_argument(
        "--domain",
        choices=["all", "machine_fault", "speech_emotion"],
        default="all",
        help="Target domain(s) to process and train.",
    )
    parser.add_argument("--skip-download", action="store_true", help="Skip dataset download step.")
    parser.add_argument("--epochs", type=int, default=30, help="Max epochs for ResNet18 2D-CNN training.")
    args = parser.parse_args()

    ensure_directories()
    init_db()

    domains = list(DOMAINS.keys()) if args.domain == "all" else [args.domain]

    if not args.skip_download:
        if "speech_emotion" in domains:
            download_ravdess()
        if "machine_fault" in domains:
            download_mimii_pump()

    for d in domains:
        ingest_domain(d)
        extract_features_for_domain(d)
        train_classic_for_domain(d, split_strategy="stratified")
        train_cnn_for_domain(d, split_strategy="stratified", max_epochs=args.epochs)

        if d == "speech_emotion":
            train_classic_for_domain(d, split_strategy="speaker_independent")
            train_cnn_for_domain(d, split_strategy="speaker_independent", max_epochs=args.epochs)
        elif d == "machine_fault":
            train_unsupervised_for_machine_fault()

        compute_global_shap(d)

    generate_report_artifacts()
    print("\n=== Full Pipeline Completed Successfully ===")


if __name__ == "__main__":
    main()
