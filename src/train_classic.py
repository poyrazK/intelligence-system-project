"""Train and benchmark classical ML models (Calibrated SVM, Random Forest, XGBoost) from SQLite."""

import argparse
import json
import time
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from db.database import get_session, init_db
from db.models import AudioFeature, AudioSample, ModelRun, Prediction
from src.config import DOMAINS, FEATURE_COLUMNS, MODELS_DIR, PROJECT_ROOT, SEED
from src.metrics_utils import compute_classification_metrics


def _load_tabular_splits(domain: str, split_strategy: str = "stratified") -> Tuple[dict, LabelEncoder]:
    """Query SQLite AudioSample + AudioFeature directly and return train/val/test arrays."""
    classes = DOMAINS[domain]["classes"]
    le = LabelEncoder()
    le.fit(classes)

    splits: Dict[str, Dict[str, Any]] = {
        s: {"X": [], "y": [], "sample_ids": [], "filenames": [], "labels": []}
        for s in ("train", "val", "test")
    }

    with get_session() as session:
        rows = (
            session.query(AudioSample, AudioFeature)
            .join(AudioFeature, AudioSample.id == AudioFeature.sample_id)
            .filter(AudioSample.domain == domain)
            .order_by(AudioSample.id)
            .all()
        )

    if not rows:
        raise RuntimeError(f"No AudioFeature records found in SQLite for domain '{domain}'.")

    for sample, feat in rows:
        split_val = sample.split if split_strategy == "stratified" else sample.group_split
        vec = [float(getattr(feat, col)) for col in FEATURE_COLUMNS]
        bucket = splits[split_val]
        bucket["X"].append(vec)
        bucket["y"].append(sample.label)
        bucket["sample_ids"].append(sample.id)
        bucket["filenames"].append(sample.filename)
        bucket["labels"].append(sample.label)

    for s in splits:
        splits[s]["X"] = np.asarray(splits[s]["X"], dtype=np.float32)
        splits[s]["y_enc"] = le.transform(splits[s]["y"])

    return splits, le


def _save_run_and_predictions(
    domain: str,
    split_strategy: str,
    model_name: str,
    hyperparams: Dict[str, Any],
    train_size: int,
    val_size: int,
    test_size: int,
    metrics: Dict[str, Any],
    class_labels: List[str],
    train_time: float,
    artifact_rel_path: str,
    test_bucket: dict,
    y_pred: np.ndarray,
    probs: np.ndarray,
    le: LabelEncoder,
) -> int:
    with get_session() as session:
        run = ModelRun(
            domain=domain,
            split_strategy=split_strategy,
            model_name=model_name,
            feature_type="mfcc_spectral_111",
            hyperparams_json=json.dumps(hyperparams, ensure_ascii=False),
            train_size=train_size,
            val_size=val_size,
            test_size=test_size,
            accuracy=metrics["accuracy"],
            precision_macro=metrics["precision_macro"],
            recall_macro=metrics["recall_macro"],
            f1_macro=metrics["f1_macro"],
            roc_auc=metrics["roc_auc"],
            confusion_matrix_json=json.dumps(metrics["confusion_matrix"]),
            class_labels_json=json.dumps(class_labels),
            classification_report_json=json.dumps(metrics["classification_report"]),
            roc_curves_json=json.dumps(metrics["roc_curves"]),
            history_json=None,
            training_time_sec=train_time,
            artifact_path=artifact_rel_path,
        )
        session.add(run)
        session.flush()
        run_id = run.id

        pred_labels = le.inverse_transform(y_pred)
        pred_rows: List[Prediction] = []
        for idx in range(len(pred_labels)):
            prob_dict = {
                cls_name: float(probs[idx, cls_idx])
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
                    confidence=float(np.max(probs[idx])),
                    probabilities_json=json.dumps(prob_dict),
                    inference_source="test_eval",
                )
            )
        session.add_all(pred_rows)

    return run_id


def train_classic_for_domain(domain: str, split_strategy: str = "stratified") -> None:
    """Run GridSearchCV for Calibrated SVM, Random Forest, and XGBoost on SQLite splits."""
    print(f"\n=== Training Classical ML Models for '{domain}' (strategy={split_strategy}) ===")
    splits, le = _load_tabular_splits(domain, split_strategy=split_strategy)
    class_labels = list(le.classes_)

    X_train, y_train = splits["train"]["X"], splits["train"]["y_enc"]
    X_val, y_val = splits["val"]["X"], splits["val"]["y_enc"]
    X_test, y_test = splits["test"]["X"], splits["test"]["y_enc"]

    X_cv = np.vstack([X_train, X_val])
    y_cv = np.concatenate([y_train, y_val])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    out_dir = (
        MODELS_DIR / domain
        if split_strategy == "stratified"
        else MODELS_DIR / domain / split_strategy
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Calibrated SVM (RBF)
    t0 = time.perf_counter()
    svm_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", SVC(class_weight="balanced", random_state=SEED)),
        ]
    )
    svm_grid = {
        "clf__kernel": ["rbf"],
        "clf__C": [0.5, 1.0, 5.0, 10.0, 50.0],
        "clf__gamma": ["scale", 0.01, 0.001],
    }
    svm_search = GridSearchCV(
        svm_pipe,
        param_grid=svm_grid,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
        refit=False,
    )
    svm_search.fit(X_cv, y_cv)
    best_svm_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                SVC(
                    C=svm_search.best_params_["clf__C"],
                    gamma=svm_search.best_params_["clf__gamma"],
                    kernel="rbf",
                    class_weight="balanced",
                    random_state=SEED,
                ),
            ),
        ]
    )
    calibrated_svm = CalibratedClassifierCV(best_svm_pipe, cv=cv, ensemble=False)
    calibrated_svm.fit(X_cv, y_cv)
    svm_time = time.perf_counter() - t0

    svm_pred = calibrated_svm.predict(X_test)
    svm_probs = calibrated_svm.predict_proba(X_test)
    svm_metrics = compute_classification_metrics(y_test, svm_pred, svm_probs, class_labels)

    svm_path = out_dir / "svm.joblib"
    joblib.dump(
        {"model": calibrated_svm, "classes": class_labels, "feature_columns": FEATURE_COLUMNS},
        svm_path,
    )
    svm_run_id = _save_run_and_predictions(
        domain=domain,
        split_strategy=split_strategy,
        model_name="SVM",
        hyperparams={**svm_search.best_params_, "calibration": "CalibratedClassifierCV(sigmoid)"},
        train_size=len(X_train),
        val_size=len(X_val),
        test_size=len(X_test),
        metrics=svm_metrics,
        class_labels=class_labels,
        train_time=svm_time,
        artifact_rel_path=svm_path.relative_to(PROJECT_ROOT).as_posix(),
        test_bucket=splits["test"],
        y_pred=svm_pred,
        probs=svm_probs,
        le=le,
    )
    print(
        f"[SVM | {domain} | {split_strategy}] run_id={svm_run_id} | Acc={svm_metrics['accuracy']:.4f} | "
        f"F1={svm_metrics['f1_macro']:.4f} | AUC={svm_metrics['roc_auc']:.4f}"
    )

    # 2. Random Forest
    t0 = time.perf_counter()
    rf_base = RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=1)
    rf_grid = {
        "n_estimators": [200, 350],
        "max_depth": [None, 15, 25],
        "min_samples_split": [2, 5],
        "max_features": ["sqrt", "log2"],
    }
    rf_search = GridSearchCV(
        rf_base,
        param_grid=rf_grid,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
        refit=True,
    )
    rf_search.fit(X_cv, y_cv)
    rf_time = time.perf_counter() - t0

    rf_best = rf_search.best_estimator_
    rf_pred = rf_best.predict(X_test)
    rf_probs = rf_best.predict_proba(X_test)
    rf_metrics = compute_classification_metrics(y_test, rf_pred, rf_probs, class_labels)

    rf_path = out_dir / "random_forest.joblib"
    joblib.dump(
        {"model": rf_best, "classes": class_labels, "feature_columns": FEATURE_COLUMNS},
        rf_path,
    )
    rf_run_id = _save_run_and_predictions(
        domain=domain,
        split_strategy=split_strategy,
        model_name="RandomForest",
        hyperparams=rf_search.best_params_,
        train_size=len(X_train),
        val_size=len(X_val),
        test_size=len(X_test),
        metrics=rf_metrics,
        class_labels=class_labels,
        train_time=rf_time,
        artifact_rel_path=rf_path.relative_to(PROJECT_ROOT).as_posix(),
        test_bucket=splits["test"],
        y_pred=rf_pred,
        probs=rf_probs,
        le=le,
    )
    print(
        f"[RandomForest | {domain} | {split_strategy}] run_id={rf_run_id} | Acc={rf_metrics['accuracy']:.4f} | "
        f"F1={rf_metrics['f1_macro']:.4f} | AUC={rf_metrics['roc_auc']:.4f}"
    )

    # 3. XGBoost (avoid fork+OpenMP segfault on macOS by keeping GridSearchCV n_jobs=1)
    t0 = time.perf_counter()
    eval_metric = "logloss" if len(class_labels) == 2 else "mlogloss"
    xgb_base = XGBClassifier(
        random_state=SEED,
        n_jobs=1,
        eval_metric=eval_metric,
        tree_method="hist",
    )
    xgb_grid = {
        "n_estimators": [200, 350],
        "max_depth": [4, 6],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8],
        "colsample_bytree": [0.8],
    }
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_cv)
    xgb_search = GridSearchCV(
        xgb_base,
        param_grid=xgb_grid,
        cv=cv,
        scoring="f1_macro",
        n_jobs=1,
        refit=True,
    )
    xgb_search.fit(X_cv, y_cv, sample_weight=sample_weights)
    xgb_time = time.perf_counter() - t0

    xgb_best = xgb_search.best_estimator_
    xgb_pred = xgb_best.predict(X_test)
    xgb_probs = xgb_best.predict_proba(X_test)
    xgb_metrics = compute_classification_metrics(y_test, xgb_pred, xgb_probs, class_labels)

    xgb_path = out_dir / "xgboost.joblib"
    joblib.dump(
        {"model": xgb_best, "classes": class_labels, "feature_columns": FEATURE_COLUMNS},
        xgb_path,
    )
    xgb_run_id = _save_run_and_predictions(
        domain=domain,
        split_strategy=split_strategy,
        model_name="XGBoost",
        hyperparams=xgb_search.best_params_,
        train_size=len(X_train),
        val_size=len(X_val),
        test_size=len(X_test),
        metrics=xgb_metrics,
        class_labels=class_labels,
        train_time=xgb_time,
        artifact_rel_path=xgb_path.relative_to(PROJECT_ROOT).as_posix(),
        test_bucket=splits["test"],
        y_pred=xgb_pred,
        probs=xgb_probs,
        le=le,
    )
    print(
        f"[XGBoost | {domain} | {split_strategy}] run_id={xgb_run_id} | Acc={xgb_metrics['accuracy']:.4f} | "
        f"F1={xgb_metrics['f1_macro']:.4f} | AUC={xgb_metrics['roc_auc']:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SVM, Random Forest, and XGBoost from SQLite.")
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
    args = parser.parse_args()

    init_db()
    domains = list(DOMAINS.keys()) if args.domain == "all" else [args.domain]
    for d in domains:
        train_classic_for_domain(d, split_strategy=args.strategy)


if __name__ == "__main__":
    main()
