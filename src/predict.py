"""Unified cached single-audio inference across SVM, Random Forest, XGBoost, and 2D-CNN (ResNet18)."""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

import joblib
import numpy as np
import shap
import xgboost  # noqa: F401
import torch
torch.set_num_threads(1)

from db.database import get_session
from db.models import ModelRun, Prediction
from src.cnn_model import AudioCNN2D, ResNet18Audio
from src.config import FEATURE_COLUMNS, MODELS_DIR
from src.explain import compute_cnn_gradcam, explain_single_rf
from src.features import extract_audio_representations

_MODEL_CACHE: Dict[str, Dict[str, Any]] = {}


def clear_model_cache() -> None:
    """Clear in-memory loaded model artifacts."""
    _MODEL_CACHE.clear()


def _load_domain_artifacts(domain: str) -> Dict[str, Any]:
    if domain in _MODEL_CACHE:
        return _MODEL_CACHE[domain]

    domain_dir = MODELS_DIR / domain
    svm_bundle = joblib.load(domain_dir / "svm.joblib")
    rf_bundle = joblib.load(domain_dir / "random_forest.joblib")
    xgb_bundle = joblib.load(domain_dir / "xgboost.joblib")
    cnn_meta = json.loads((domain_dir / "cnn2d_meta.json").read_text(encoding="utf-8"))

    cnn_classes = cnn_meta["classes"]
    if cnn_meta.get("arch") == "ResNet18Audio":
        cnn_model = ResNet18Audio(num_classes=len(cnn_classes), pretrained=False)
    else:
        cnn_model = AudioCNN2D(num_classes=len(cnn_classes), in_channels=3)
    cnn_model.load_state_dict(torch.load(domain_dir / "cnn2d.pt", map_location="cpu"))
    cnn_model.eval()

    rf_explainer = shap.TreeExplainer(rf_bundle["model"])

    bundle = {
        "svm": svm_bundle,
        "rf": rf_bundle,
        "xgb": xgb_bundle,
        "rf_explainer": rf_explainer,
        "cnn_model": cnn_model,
        "cnn_meta": cnn_meta,
    }
    _MODEL_CACHE[domain] = bundle
    return bundle


def _get_latest_run_ids(domain: str, split_strategy: str = "stratified") -> Dict[str, int]:
    """Fetch the latest ModelRun.id per model_name for a domain and split strategy."""
    with get_session() as session:
        runs = (
            session.query(ModelRun)
            .filter(ModelRun.domain == domain, ModelRun.split_strategy == split_strategy)
            .order_by(ModelRun.id.desc())
            .all()
        )
    latest: Dict[str, int] = {}
    for r in runs:
        if r.model_name not in latest:
            latest[r.model_name] = r.id
    return latest


def predict_audio(
    audio_path: Union[str, Path],
    domain: str,
    input_filename: Optional[str] = None,
    sample_id: Optional[int] = None,
    true_label: Optional[str] = None,
    log_to_db: bool = True,
) -> Dict[str, Any]:
    """Run SVM, Random Forest, XGBoost, and 2D-CNN on one audio clip, compute XAI, and log to SQLite."""
    path_obj = Path(audio_path)
    filename = input_filename or path_obj.name

    feat_dict, mel_3ch, mfcc_matrix, y_wave, sr = extract_audio_representations(path_obj, domain)
    x_vec = np.asarray([feat_dict[col] for col in FEATURE_COLUMNS], dtype=np.float32)

    artifacts = _load_domain_artifacts(domain)

    # 1. Calibrated SVM inference
    svm_classes = artifacts["svm"]["classes"]
    svm_probs_arr = artifacts["svm"]["model"].predict_proba(x_vec.reshape(1, -1))[0]
    svm_idx = int(np.argmax(svm_probs_arr))
    svm_pred = svm_classes[svm_idx]
    svm_probs = {cls_name: float(svm_probs_arr[i]) for i, cls_name in enumerate(svm_classes)}

    # 2. Random Forest inference + cached SHAP
    rf_classes = artifacts["rf"]["classes"]
    rf_probs_arr = artifacts["rf"]["model"].predict_proba(x_vec.reshape(1, -1))[0]
    rf_idx = int(np.argmax(rf_probs_arr))
    rf_pred = rf_classes[rf_idx]
    rf_probs = {cls_name: float(rf_probs_arr[i]) for i, cls_name in enumerate(rf_classes)}
    shap_explanations = explain_single_rf(
        artifacts["rf"]["model"],
        x_vec,
        rf_idx,
        top_k=12,
        explainer=artifacts["rf_explainer"],
    )

    # 3. XGBoost inference
    xgb_classes = artifacts["xgb"]["classes"]
    xgb_probs_arr = artifacts["xgb"]["model"].predict_proba(x_vec.reshape(1, -1))[0]
    xgb_idx = int(np.argmax(xgb_probs_arr))
    xgb_pred = xgb_classes[xgb_idx]
    xgb_probs = {cls_name: float(xgb_probs_arr[i]) for i, cls_name in enumerate(xgb_classes)}

    # 4. 2D-CNN (ResNet18) inference + Grad-CAM
    cnn_meta = artifacts["cnn_meta"]
    cnn_classes = cnn_meta["classes"]
    cnn_model = artifacts["cnn_model"]

    mean_arr = np.asarray(cnn_meta["mean"], dtype=np.float32)
    std_arr = np.asarray(cnn_meta["std"], dtype=np.float32)
    if mean_arr.ndim == 0:
        norm_spec = (mel_3ch - float(mean_arr)) / (float(std_arr) + 1e-6)
    else:
        norm_spec = (mel_3ch - mean_arr[:, None, None]) / (std_arr[:, None, None] + 1e-6)

    spec_tensor = torch.from_numpy(norm_spec).unsqueeze(0).float()

    with torch.no_grad():
        logits = cnn_model(spec_tensor)
        cnn_probs_arr = torch.softmax(logits, dim=1)[0].numpy()

    cnn_idx = int(np.argmax(cnn_probs_arr))
    cnn_pred = cnn_classes[cnn_idx]
    cnn_probs = {cls_name: float(cnn_probs_arr[i]) for i, cls_name in enumerate(cnn_classes)}
    gradcam_map = compute_cnn_gradcam(cnn_model, spec_tensor, cnn_idx)

    # 4-model ensemble average probability
    avg_probs = {
        cls_name: float(
            (svm_probs[cls_name] + rf_probs[cls_name] + xgb_probs[cls_name] + cnn_probs[cls_name])
            / 4.0
        )
        for cls_name in cnn_classes
    }
    ensemble_pred = max(avg_probs, key=avg_probs.get)
    ensemble_conf = avg_probs[ensemble_pred]

    model_results = {
        "SVM": {
            "predicted_label": svm_pred,
            "confidence": float(svm_probs_arr[svm_idx]),
            "probabilities": svm_probs,
        },
        "RandomForest": {
            "predicted_label": rf_pred,
            "confidence": float(rf_probs_arr[rf_idx]),
            "probabilities": rf_probs,
        },
        "XGBoost": {
            "predicted_label": xgb_pred,
            "confidence": float(xgb_probs_arr[xgb_idx]),
            "probabilities": xgb_probs,
        },
        "2D-CNN": {
            "predicted_label": cnn_pred,
            "confidence": float(cnn_probs_arr[cnn_idx]),
            "probabilities": cnn_probs,
        },
    }

    logged_ids: Dict[str, int] = {}
    if log_to_db:
        run_ids = _get_latest_run_ids(domain, split_strategy="stratified")
        with get_session() as session:
            for model_name, res in model_results.items():
                run_id = run_ids.get(model_name)
                if run_id is None:
                    continue
                pred_row = Prediction(
                    domain=domain,
                    sample_id=sample_id,
                    input_filename=filename,
                    model_run_id=run_id,
                    true_label=true_label,
                    predicted_label=res["predicted_label"],
                    confidence=res["confidence"],
                    probabilities_json=json.dumps(res["probabilities"]),
                    inference_source="live_ui",
                )
                session.add(pred_row)
                session.flush()
                logged_ids[model_name] = pred_row.id

    return {
        "domain": domain,
        "filename": filename,
        "true_label": true_label,
        "ensemble": {
            "predicted_label": ensemble_pred,
            "confidence": ensemble_conf,
            "probabilities": avg_probs,
        },
        "models": model_results,
        "logged_prediction_ids": logged_ids,
        "xai": {
            "shap_top_features": shap_explanations,
            "gradcam_map": gradcam_map,
        },
        "signal": {
            "waveform": y_wave,
            "sr": sr,
            "mfcc_matrix": mfcc_matrix,
            "mel_spectrogram": mel_3ch[0],
            "features": feat_dict,
        },
    }
