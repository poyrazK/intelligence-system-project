"""Unsupervised anomaly detection baselines (One-Class SVM & Isolation Forest) trained ONLY on normal pump audio."""

import json
import time
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from db.database import get_session, init_db
from db.models import AudioFeature, AudioSample, ModelRun, Prediction
from src.config import FEATURE_COLUMNS, MODELS_DIR, PROJECT_ROOT, SEED
from src.metrics_utils import compute_classification_metrics


def _scores_to_probs(anom_scores: np.ndarray, threshold: float, scale: float) -> np.ndarray:
    """Map raw anomaly scores monotonically to [P(normal), P(anomaly)] centered around threshold."""
    z = np.clip((anom_scores - threshold) / max(scale, 1e-6), -20.0, 20.0)
    p_anom = 1.0 / (1.0 + np.exp(-z))
    return np.stack([1.0 - p_anom, p_anom], axis=1)


def _tune_threshold(val_scores: np.ndarray, y_val: np.ndarray) -> Tuple[float, float]:
    quantiles = np.linspace(0.05, 0.95, 50)
    candidates = np.quantile(val_scores, quantiles)
    best_thr = float(candidates[0])
    best_f1 = -1.0
    for thr in candidates:
        preds = (val_scores >= thr).astype(int)
        score = float(f1_score(y_val, preds, average="macro", zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return best_thr, best_f1


def train_unsupervised_for_machine_fault() -> None:
    """Fit One-Class SVM and Isolation Forest strictly on normal training samples and benchmark on test."""
    domain = "machine_fault"
    split_strategy = "unsupervised_normal_only"
    class_labels = ["normal", "anomaly"]  # index 0 = normal, 1 = anomaly
    label_to_idx = {"normal": 0, "anomaly": 1}

    print(f"\n=== Training Unsupervised Anomaly Baselines for '{domain}' (normal-only train) ===")

    with get_session() as session:
        rows = (
            session.query(AudioSample, AudioFeature)
            .join(AudioFeature, AudioSample.id == AudioFeature.sample_id)
            .filter(AudioSample.domain == domain)
            .order_by(AudioSample.id)
            .all()
        )

    X_train_norm, X_val, y_val, X_test, y_test = [], [], [], [], []
    test_ids, test_files, test_labels = [], [], []

    for sample, feat in rows:
        vec = [float(getattr(feat, col)) for col in FEATURE_COLUMNS]
        if sample.split == "train" and sample.label == "normal":
            X_train_norm.append(vec)
        elif sample.split == "val":
            X_val.append(vec)
            y_val.append(label_to_idx[sample.label])
        elif sample.split == "test":
            X_test.append(vec)
            y_test.append(label_to_idx[sample.label])
            test_ids.append(sample.id)
            test_files.append(sample.filename)
            test_labels.append(sample.label)

    X_tr = np.asarray(X_train_norm, dtype=np.float32)
    X_v = np.asarray(X_val, dtype=np.float32)
    y_v = np.asarray(y_val, dtype=np.int64)
    X_te = np.asarray(X_test, dtype=np.float32)
    y_te = np.asarray(y_test, dtype=np.int64)

    out_dir = MODELS_DIR / domain
    out_dir.mkdir(parents=True, exist_ok=True)

    configs: List[Dict[str, Any]] = []

    # 1. One-Class SVM
    t0 = time.perf_counter()
    best_ocsvm = None
    best_oc_f1 = -1.0
    best_oc_nu = 0.1
    best_oc_thr = 0.0
    best_oc_scale = 1.0

    for nu in (0.05, 0.1, 0.15, 0.2):
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", OneClassSVM(kernel="rbf", nu=nu, gamma="scale")),
            ]
        )
        pipe.fit(X_tr)
        val_anom = -pipe.decision_function(X_v)
        thr, f1 = _tune_threshold(val_anom, y_v)
        if f1 > best_oc_f1:
            best_oc_f1 = f1
            best_ocsvm = pipe
            best_oc_nu = nu
            best_oc_thr = thr
            best_oc_scale = float(np.std(val_anom) + 1e-6)

    oc_time = time.perf_counter() - t0
    oc_test_scores = -best_ocsvm.decision_function(X_te)
    oc_probs = _scores_to_probs(oc_test_scores, best_oc_thr, best_oc_scale)
    oc_preds = (oc_test_scores >= best_oc_thr).astype(int)
    oc_metrics = compute_classification_metrics(y_te, oc_preds, oc_probs, class_labels)
    oc_path = out_dir / "one_class_svm.joblib"
    joblib.dump(
        {"model": best_ocsvm, "threshold": best_oc_thr, "scale": best_oc_scale, "classes": class_labels},
        oc_path,
    )
    configs.append(
        {
            "model_name": "OneClassSVM",
            "hyperparams": {"kernel": "rbf", "nu": best_oc_nu, "threshold": round(best_oc_thr, 4)},
            "metrics": oc_metrics,
            "train_time": oc_time,
            "artifact": oc_path,
            "preds": oc_preds,
            "probs": oc_probs,
        }
    )

    # 2. Isolation Forest
    t0 = time.perf_counter()
    best_if = None
    best_if_f1 = -1.0
    best_if_cont = 0.1
    best_if_thr = 0.0
    best_if_scale = 1.0

    for cont in (0.05, 0.1, 0.2):
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    IsolationForest(
                        n_estimators=300,
                        contamination=cont,
                        random_state=SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        pipe.fit(X_tr)
        val_anom = -pipe.decision_function(X_v)
        thr, f1 = _tune_threshold(val_anom, y_v)
        if f1 > best_if_f1:
            best_if_f1 = f1
            best_if = pipe
            best_if_cont = cont
            best_if_thr = thr
            best_if_scale = float(np.std(val_anom) + 1e-6)

    if_time = time.perf_counter() - t0
    if_test_scores = -best_if.decision_function(X_te)
    if_probs = _scores_to_probs(if_test_scores, best_if_thr, best_if_scale)
    if_preds = (if_test_scores >= best_if_thr).astype(int)
    if_metrics = compute_classification_metrics(y_te, if_preds, if_probs, class_labels)
    if_path = out_dir / "isolation_forest.joblib"
    joblib.dump(
        {"model": best_if, "threshold": best_if_thr, "scale": best_if_scale, "classes": class_labels},
        if_path,
    )
    configs.append(
        {
            "model_name": "IsolationForest",
            "hyperparams": {
                "n_estimators": 300,
                "contamination": best_if_cont,
                "threshold": round(best_if_thr, 4),
            },
            "metrics": if_metrics,
            "train_time": if_time,
            "artifact": if_path,
            "preds": if_preds,
            "probs": if_probs,
        }
    )

    for item in configs:
        m = item["metrics"]
        with get_session() as session:
            run = ModelRun(
                domain=domain,
                split_strategy=split_strategy,
                model_name=item["model_name"],
                feature_type="mfcc_spectral_111",
                hyperparams_json=json.dumps(item["hyperparams"]),
                train_size=len(X_tr),
                val_size=len(X_v),
                test_size=len(X_te),
                accuracy=m["accuracy"],
                precision_macro=m["precision_macro"],
                recall_macro=m["recall_macro"],
                f1_macro=m["f1_macro"],
                roc_auc=m["roc_auc"],
                confusion_matrix_json=json.dumps(m["confusion_matrix"]),
                class_labels_json=json.dumps(class_labels),
                classification_report_json=json.dumps(m["classification_report"]),
                roc_curves_json=json.dumps(m["roc_curves"]),
                history_json=None,
                training_time_sec=item["train_time"],
                artifact_path=item["artifact"].relative_to(PROJECT_ROOT).as_posix(),
            )
            session.add(run)
            session.flush()
            run_id = run.id

            pred_rows = []
            for idx in range(len(X_te)):
                p_idx = int(item["preds"][idx])
                probs_vec = item["probs"][idx]
                pred_rows.append(
                    Prediction(
                        domain=domain,
                        sample_id=int(test_ids[idx]),
                        input_filename=str(test_files[idx]),
                        model_run_id=run_id,
                        true_label=str(test_labels[idx]),
                        predicted_label=class_labels[p_idx],
                        confidence=float(np.max(probs_vec)),
                        probabilities_json=json.dumps(
                            {class_labels[0]: float(probs_vec[0]), class_labels[1]: float(probs_vec[1])}
                        ),
                        inference_source="test_eval",
                    )
                )
            session.add_all(pred_rows)

        print(
            f"[{item['model_name']} | {domain} | {split_strategy}] run_id={run_id} | "
            f"Acc={m['accuracy']:.4f} | F1={m['f1_macro']:.4f} | AUC={m['roc_auc']:.4f}"
        )


if __name__ == "__main__":
    init_db()
    train_unsupervised_for_machine_fault()
