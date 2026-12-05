"""Explainable AI (SHAP for Random Forest + Grad-CAM for 2D-CNN)."""

import argparse
import json
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import shap
import torch
import torch.nn.functional as F

from db.database import get_session, init_db
from db.models import AudioFeature, AudioSample
from src.config import DOMAINS, FEATURE_COLUMNS, MODELS_DIR


def _normalize_shap_values(raw_shap: Any, n_samples: int, n_features: int, n_classes: int) -> np.ndarray:
    """Normalize SHAP TreeExplainer outputs across shap versions to shape (C, N, F)."""
    if isinstance(raw_shap, list):
        return np.stack([np.asarray(x, dtype=np.float32) for x in raw_shap], axis=0)

    arr = np.asarray(raw_shap, dtype=np.float32)
    if arr.ndim == 2:
        return np.stack([-arr, arr], axis=0)
    if arr.ndim == 3:
        if arr.shape == (n_samples, n_features, n_classes):
            return np.transpose(arr, (2, 0, 1))
        if arr.shape == (n_classes, n_samples, n_features):
            return arr
    raise ValueError(f"Unexpected SHAP array shape: {arr.shape}")


def compute_global_shap(domain: str) -> Dict[str, Any]:
    """Compute global SHAP feature importance on the test split and save JSON summary."""
    rf_bundle = joblib.load(MODELS_DIR / domain / "random_forest.joblib")
    rf_model = rf_bundle["model"]
    classes: List[str] = rf_bundle["classes"]

    with get_session() as session:
        rows = (
            session.query(AudioSample, AudioFeature)
            .join(AudioFeature, AudioSample.id == AudioFeature.sample_id)
            .filter(AudioSample.domain == domain, AudioSample.split == "test")
            .order_by(AudioSample.id)
            .all()
        )

    if not rows:
        raise RuntimeError(f"No test samples in SQLite for domain '{domain}'.")

    X_test = np.asarray(
        [[float(getattr(feat, col)) for col in FEATURE_COLUMNS] for _, feat in rows],
        dtype=np.float32,
    )

    explainer = shap.TreeExplainer(rf_model)
    raw_shap = explainer.shap_values(X_test)
    shap_cnf = _normalize_shap_values(raw_shap, X_test.shape[0], X_test.shape[1], len(classes))

    mean_abs_overall = np.mean(np.abs(shap_cnf), axis=(0, 1))
    order = np.argsort(mean_abs_overall)[::-1]

    top_features = [
        {
            "feature": FEATURE_COLUMNS[i],
            "mean_abs_shap": float(mean_abs_overall[i]),
        }
        for i in order
    ]

    per_class = {}
    for cls_idx, cls_name in enumerate(classes):
        cls_mean = np.mean(np.abs(shap_cnf[cls_idx]), axis=0)
        cls_order = np.argsort(cls_mean)[::-1][:15]
        per_class[cls_name] = [
            {"feature": FEATURE_COLUMNS[i], "mean_abs_shap": float(cls_mean[i])}
            for i in cls_order
        ]

    summary = {
        "domain": domain,
        "n_test_samples": int(X_test.shape[0]),
        "classes": classes,
        "top_features": top_features,
        "per_class_top15": per_class,
    }

    out_path = MODELS_DIR / domain / "shap_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[SHAP | {domain}] Top feature: {top_features[0]['feature']} -> saved {out_path.name}")
    return summary


def explain_single_rf(
    rf_model: Any,
    feature_vector: np.ndarray,
    class_idx: int,
    top_k: int = 12,
    explainer: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Return top-k SHAP attributions for a single audio clip's Random Forest prediction."""
    x_2d = np.asarray(feature_vector, dtype=np.float32).reshape(1, -1)
    n_classes = len(rf_model.classes_)
    tree_explainer = explainer if explainer is not None else shap.TreeExplainer(rf_model)
    raw_shap = tree_explainer.shap_values(x_2d)
    shap_cnf = _normalize_shap_values(raw_shap, 1, x_2d.shape[1], n_classes)

    vals = shap_cnf[class_idx, 0, :]
    order = np.argsort(np.abs(vals))[::-1][:top_k]
    return [
        {
            "feature": FEATURE_COLUMNS[i],
            "feature_value": float(x_2d[0, i]),
            "shap_value": float(vals[i]),
        }
        for i in order
    ]


def compute_cnn_gradcam(
    model: torch.nn.Module, spec_tensor: torch.Tensor, target_class_idx: int
) -> np.ndarray:
    """Compute a (64, 128) Grad-CAM heatmap in [0, 1] for the 2D-CNN Mel-Spectrogram."""
    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    def fwd_hook(_module, _inp, out):
        activations.append(out.detach())

    def bwd_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    h_fwd = model.last_conv_layer.register_forward_hook(fwd_hook)
    h_bwd = model.last_conv_layer.register_full_backward_hook(bwd_hook)

    try:
        model.eval()
        model.zero_grad()
        inp = spec_tensor.clone().detach().requires_grad_(True)
        logits = model(inp)
        score = logits[0, target_class_idx]
        score.backward()

        act = activations[0][0]
        grad = gradients[0][0]
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0))

        cam_up = F.interpolate(
            cam.unsqueeze(0).unsqueeze(0),
            size=(spec_tensor.shape[2], spec_tensor.shape[3]),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

        cam_np = cam_up.cpu().numpy()
        max_val = float(np.max(cam_np))
        if max_val > 1e-8:
            cam_np = cam_np / max_val
        return np.clip(cam_np, 0.0, 1.0).astype(np.float32)
    finally:
        h_fwd.remove()
        h_bwd.remove()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute global SHAP summaries from SQLite test splits.")
    parser.add_argument(
        "--domain",
        choices=["all", "machine_fault", "speech_emotion"],
        default="all",
    )
    args = parser.parse_args()

    init_db()
    domains = list(DOMAINS.keys()) if args.domain == "all" else [args.domain]
    for d in domains:
        compute_global_shap(d)


if __name__ == "__main__":
    main()
