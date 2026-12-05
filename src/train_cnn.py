"""Train and evaluate Transfer-Learning 2D-CNN (ResNet18) on 3-channel Mel-Spectrograms via SQLite."""

import argparse
import json
import random
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset

from db.database import get_session, init_db
from db.models import AudioFeature, AudioSample, ModelRun, Prediction
from src.cnn_model import ResNet18Audio
from src.config import DOMAINS, MODELS_DIR, PROJECT_ROOT, SEED
from src.metrics_utils import compute_classification_metrics


def _get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class MelSpectrogram3ChDataset(Dataset):
    """Dataset of normalized (3, 64, 128) Mel-Spectrograms with SpecAugment & time-shift."""

    def __init__(
        self,
        specs: np.ndarray,
        labels: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
        augment: bool = False,
    ) -> None:
        # specs shape: (N, 3, 64, 128); mean/std shape: (3, 1, 1)
        self.specs = (specs - mean[None, :, :, :]) / (std[None, :, :, :] + 1e-6)
        self.labels = labels.astype(np.int64)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.specs[idx].copy()
        if self.augment:
            _, n_mels, n_frames = x.shape
            # Random circular time shift (+/- 8 frames)
            if random.random() < 0.5:
                shift = random.randint(-8, 8)
                x = np.roll(x, shift, axis=2)
            # Mild Gaussian noise
            if random.random() < 0.5:
                x = x + np.random.normal(0.0, 0.05, size=x.shape).astype(np.float32)
            # SpecAugment: up to 2 frequency masks and 2 time masks across all 3 channels
            for _ in range(2):
                if random.random() < 0.5:
                    f_w = random.randint(2, 7)
                    f0 = random.randint(0, max(0, n_mels - f_w))
                    x[:, f0 : f0 + f_w, :] = 0.0
                if random.random() < 0.5:
                    t_w = random.randint(4, 14)
                    t0 = random.randint(0, max(0, n_frames - t_w))
                    x[:, :, t0 : t0 + t_w] = 0.0

        tensor_x = torch.from_numpy(x).float()
        tensor_y = torch.tensor(self.labels[idx], dtype=torch.long)
        return tensor_x, tensor_y


def _load_spectrogram_splits(domain: str, split_strategy: str = "stratified") -> Tuple[dict, LabelEncoder]:
    classes = DOMAINS[domain]["classes"]
    le = LabelEncoder()
    le.fit(classes)

    splits: Dict[str, Dict[str, Any]] = {
        s: {"specs": [], "labels": [], "sample_ids": [], "filenames": []}
        for s in ("train", "val", "test")
    }

    with get_session() as session:
        rows = (
            session.query(AudioSample, AudioFeature.mel_spec_path)
            .join(AudioFeature, AudioSample.id == AudioFeature.sample_id)
            .filter(AudioSample.domain == domain)
            .order_by(AudioSample.id)
            .all()
        )

    if not rows:
        raise RuntimeError(f"No spectrograms registered in SQLite for domain '{domain}'.")

    for sample, spec_rel in rows:
        split_val = sample.split if split_strategy == "stratified" else sample.group_split
        spec = np.load(PROJECT_ROOT / spec_rel).astype(np.float32)
        if spec.ndim == 2:
            spec = np.stack([spec, spec, spec], axis=0)
        bucket = splits[split_val]
        bucket["specs"].append(spec)
        bucket["labels"].append(sample.label)
        bucket["sample_ids"].append(sample.id)
        bucket["filenames"].append(sample.filename)

    for s in splits:
        splits[s]["specs"] = np.stack(splits[s]["specs"], axis=0)
        splits[s]["y_enc"] = le.transform(splits[s]["labels"])

    return splits, le


@torch.no_grad()
def _evaluate_loader(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    all_probs: List[np.ndarray] = []
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += float(loss.item()) * len(y)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        all_probs.append(probs.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_targets.append(y.cpu().numpy())

    avg_loss = total_loss / max(1, len(loader.dataset))
    return (
        avg_loss,
        np.concatenate(all_targets),
        np.concatenate(all_preds),
        np.concatenate(all_probs),
    )


def train_cnn_for_domain(
    domain: str,
    split_strategy: str = "stratified",
    max_epochs: int = 30,
    batch_size: int = 32,
) -> None:
    """Train ResNet18Audio on SQLite train/val splits and evaluate on test split."""
    print(f"\n=== Training 2D-CNN (ResNet18) for '{domain}' (strategy={split_strategy}) ===")
    _seed_everything(SEED)
    device = _get_device()
    print(f"[2D-CNN | {domain} | {split_strategy}] Using device: {device}")

    splits, le = _load_spectrogram_splits(domain, split_strategy=split_strategy)
    class_labels = list(le.classes_)

    X_train = splits["train"]["specs"]
    y_train = splits["train"]["y_enc"]
    X_val = splits["val"]["specs"]
    y_val = splits["val"]["y_enc"]
    X_test = splits["test"]["specs"]
    y_test = splits["test"]["y_enc"]

    # Per-channel normalization stats strictly from training split -> (3, 1, 1)
    mean_vec = np.mean(X_train, axis=(0, 2, 3)).astype(np.float32)
    std_vec = np.std(X_train, axis=(0, 2, 3)).astype(np.float32)
    mean_3d = mean_vec[:, None, None]
    std_3d = std_vec[:, None, None]

    train_ds = MelSpectrogram3ChDataset(X_train, y_train, mean_3d, std_3d, augment=True)
    val_ds = MelSpectrogram3ChDataset(X_val, y_val, mean_3d, std_3d, augment=False)
    test_ds = MelSpectrogram3ChDataset(X_test, y_test, mean_3d, std_3d, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    counts = np.bincount(y_train, minlength=len(class_labels)).astype(np.float32)
    weights = counts.sum() / (len(class_labels) * np.maximum(counts, 1.0))
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    model = ResNet18Audio(num_classes=len(class_labels), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    backbone_params = [p for n, p in model.backbone.named_parameters() if not n.startswith("fc.")]
    head_params = list(model.backbone.fc.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 3e-4},
            {"params": head_params, "lr": 1e-3},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=1e-5
    )

    out_dir = (
        MODELS_DIR / domain
        if split_strategy == "stratified"
        else MODELS_DIR / domain / split_strategy
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "cnn2d.pt"
    meta_path = out_dir / "cnn2d_meta.json"

    best_val_f1 = -1.0
    best_epoch = 0
    patience_counter = 0
    early_stop_patience = 10
    history: Dict[str, List[float]] = {"epoch": [], "train_loss": [], "val_loss": [], "val_f1": []}

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * len(y)
        train_loss /= max(1, len(train_ds))

        val_loss, val_targets, val_preds, _ = _evaluate_loader(model, val_loader, criterion, device)
        val_f1 = float(f1_score(val_targets, val_preds, average="macro", zero_division=0))
        scheduler.step()

        history["epoch"].append(epoch)
        history["train_loss"].append(round(train_loss, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_f1"].append(round(val_f1, 5))

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_counter += 1

        if epoch % 5 == 0 or epoch == 1 or patience_counter == 0:
            print(
                f"  Epoch {epoch:02d}/{max_epochs} | train_loss={train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | val_f1={val_f1:.4f}"
            )

        if patience_counter >= early_stop_patience:
            print(f"  Early stopping at epoch {epoch} (best epoch={best_epoch}, val_f1={best_val_f1:.4f}).")
            break

    train_time = time.perf_counter() - t0

    meta = {
        "domain": domain,
        "split_strategy": split_strategy,
        "arch": "ResNet18Audio",
        "classes": class_labels,
        "mean": mean_vec.tolist(),
        "std": std_vec.tolist(),
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "batch_size": batch_size,
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR",
        "device": str(device),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    _, test_targets, test_preds, test_probs = _evaluate_loader(model, test_loader, criterion, device)
    metrics = compute_classification_metrics(test_targets, test_preds, test_probs, class_labels)

    hyperparams = {
        "architecture": "ResNet18Audio (ImageNet Pretrained)",
        "input_channels": 3,
        "optimizer": "AdamW (backbone=3e-4, head=1e-3)",
        "scheduler": "CosineAnnealingLR",
        "label_smoothing": 0.05,
        "batch_size": batch_size,
        "best_epoch": best_epoch,
        "spec_augment": True,
    }

    with get_session() as session:
        run = ModelRun(
            domain=domain,
            split_strategy=split_strategy,
            model_name="2D-CNN",
            feature_type="mel_spectrogram_3ch",
            hyperparams_json=json.dumps(hyperparams),
            train_size=len(X_train),
            val_size=len(X_val),
            test_size=len(X_test),
            accuracy=metrics["accuracy"],
            precision_macro=metrics["precision_macro"],
            recall_macro=metrics["recall_macro"],
            f1_macro=metrics["f1_macro"],
            roc_auc=metrics["roc_auc"],
            confusion_matrix_json=json.dumps(metrics["confusion_matrix"]),
            class_labels_json=json.dumps(class_labels),
            classification_report_json=json.dumps(metrics["classification_report"]),
            roc_curves_json=json.dumps(metrics["roc_curves"]),
            history_json=json.dumps(history),
            training_time_sec=train_time,
            artifact_path=ckpt_path.relative_to(PROJECT_ROOT).as_posix(),
        )
        session.add(run)
        session.flush()
        run_id = run.id

        pred_labels = le.inverse_transform(test_preds)
        pred_rows: List[Prediction] = []
        test_bucket = splits["test"]
        for idx in range(len(pred_labels)):
            prob_dict = {
                cls_name: float(test_probs[idx, cls_idx])
                for cls_idx, cls_name in enumerate(class_labels)
            }
            pred_rows.append(
                Prediction(
                    domain=domain,
                    sample_id=int(test_bucket["sample_ids"][idx]),
                    input_filename=str(test_bucket["filenames"][idx]),
                    model_run_id=run_id,
                    true_label=str(test_bucket["labels"][idx]),
                    predicted_label=str(pred_labels[idx]),
                    confidence=float(np.max(test_probs[idx])),
                    probabilities_json=json.dumps(prob_dict),
                    inference_source="test_eval",
                )
            )
        session.add_all(pred_rows)

    print(
        f"[2D-CNN | {domain} | {split_strategy}] run_id={run_id} | Acc={metrics['accuracy']:.4f} | "
        f"F1={metrics['f1_macro']:.4f} | AUC={metrics['roc_auc']:.4f} | best_epoch={best_epoch}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PyTorch ResNet18 2D-CNN from SQLite.")
    parser.add_argument(
        "--domain",
        choices=["all", "machine_fault", "speech_emotion"],
        default="all",
    )
    parser.add_argument(
        "--strategy",
        choices=["stratified", "speaker_independent"],
        default="stratified",
    )
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    init_db()
    domains = list(DOMAINS.keys()) if args.domain == "all" else [args.domain]
    for d in domains:
        train_cnn_for_domain(d, split_strategy=args.strategy, max_epochs=args.epochs)


if __name__ == "__main__":
    main()
