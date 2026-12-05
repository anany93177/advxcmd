"""Metrics Collector for Model & Robustness Evaluation.
Computes standard ML classification metrics and adversarial robustness statistics.
"""

from typing import Dict, Any, List
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


class MetricsCollector:
    """Aggregates and computes comparative classification and robustness metrics."""

    @staticmethod
    def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
        """Calculates standard classification performance metrics."""
        acc = float(accuracy_score(y_true, y_pred))
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        
        try:
            auc = float(roc_auc_score(y_true, y_prob[:, 1]))
        except Exception:
            auc = 0.5

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

        return {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "roc_auc": auc,
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp)
        }

    @staticmethod
    def compute_robustness_metrics(
        clean_metrics: Dict[str, float],
        adv_metrics: Dict[str, float],
        asr: float
    ) -> Dict[str, float]:
        """Computes robustness delta metrics."""
        clean_acc = clean_metrics["accuracy"]
        adv_acc = adv_metrics["accuracy"]
        drop = clean_acc - adv_acc
        
        return {
            "clean_accuracy": clean_acc,
            "accuracy_under_attack": adv_acc,
            "accuracy_drop": drop,
            "attack_success_rate": asr,
            "robustness_score": max(0.0, 1.0 - asr)
        }
