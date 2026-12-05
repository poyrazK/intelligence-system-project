"""Shared evaluation metrics and ROC curve builder."""

from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _downsample_curve(fpr: np.ndarray, tpr: np.ndarray, max_points: int = 100) -> tuple[list[float], list[float]]:
    if len(fpr) > max_points:
        idx = np.linspace(0, len(fpr) - 1, max_points, dtype=int)
        fpr = fpr[idx]
        tpr = tpr[idx]
    return [round(float(x), 5) for x in fpr], [round(float(y), 5) for y in tpr]


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    class_labels: List[str],
) -> Dict[str, Any]:
    """Compute scalar metrics, confusion matrix, report, and compact per-class ROC curves."""
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    roc_curves: Dict[str, Dict[str, Any]] = {}
    if len(class_labels) == 2:
        roc_auc = float(roc_auc_score(y_true, probs[:, 1]))
        fpr, tpr, _ = roc_curve(y_true, probs[:, 1])
        fpr_l, tpr_l = _downsample_curve(fpr, tpr)
        roc_curves[class_labels[1]] = {"fpr": fpr_l, "tpr": tpr_l, "auc": round(roc_auc, 5)}
    else:
        roc_auc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
        for cls_idx, cls_name in enumerate(class_labels):
            y_bin = (y_true == cls_idx).astype(int)
            cls_auc = float(roc_auc_score(y_bin, probs[:, cls_idx]))
            fpr, tpr, _ = roc_curve(y_bin, probs[:, cls_idx])
            fpr_l, tpr_l = _downsample_curve(fpr, tpr)
            roc_curves[cls_name] = {"fpr": fpr_l, "tpr": tpr_l, "auc": round(cls_auc, 5)}

    cm = confusion_matrix(y_true, y_pred).tolist()
    report = classification_report(
        y_true, y_pred, target_names=class_labels, output_dict=True, zero_division=0
    )
    return {
        "accuracy": acc,
        "precision_macro": prec,
        "recall_macro": rec,
        "f1_macro": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
        "classification_report": report,
        "roc_curves": roc_curves,
    }
