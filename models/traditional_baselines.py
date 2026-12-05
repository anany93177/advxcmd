"""Traditional Machine Learning Baselines for Malware Detection.
Provides Random Forest and Gradient Boosting / XGBoost implementations
for comparison against Deep Neural Network architectures (MLP / RobustNet)
conforming to published EMBER 2018 and CICMalDroid 2020 benchmarks.
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import joblib
import os


class TraditionalMLBaselines:
    """Trains and benchmarks Random Forest and Gradient Boosting classifiers."""

    def __init__(self, platform: str = "windows", random_state: int = 42):
        self.platform = platform
        self.random_state = random_state
        self.rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            random_state=random_state,
            n_jobs=-1
        )
        try:
            from xgboost import XGBClassifier
            self.gb_model = XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=random_state,
                n_jobs=-1,
                eval_metric="logloss"
            )
            self.gb_type = "XGBoost"
        except ImportError:
            self.gb_model = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=random_state
            )
            self.gb_type = "GradientBoosting (Scikit-Learn)"

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Trains both Random Forest and Gradient Boosting models."""
        self.rf_model.fit(X_train, y_train)
        self.gb_model.fit(X_train, y_train)

    def evaluate_model(self, model: Any, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """Computes comprehensive classification metrics."""
        preds = model.predict(X_test)
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_test)
            auc = float(roc_auc_score(y_test, probs[:, 1] if probs.shape[1] == 2 else probs, multi_class="ovr"))
        else:
            auc = 0.5

        acc = float(accuracy_score(y_test, preds))
        prec = float(precision_score(y_test, preds, average="macro", zero_division=0))
        rec = float(recall_score(y_test, preds, average="macro", zero_division=0))
        f1 = float(f1_score(y_test, preds, average="macro", zero_division=0))
        cm = confusion_matrix(y_test, preds).tolist()

        return {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(auc, 4),
            "confusion_matrix": cm
        }

    def evaluate_all(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """Evaluates both models."""
        rf_metrics = self.evaluate_model(self.rf_model, X_test, y_test)
        gb_metrics = self.evaluate_model(self.gb_model, X_test, y_test)
        return {
            "platform": self.platform,
            "random_forest": rf_metrics,
            self.gb_type.lower(): gb_metrics
        }

    def save(self, output_dir: str) -> None:
        """Saves fitted models."""
        os.makedirs(output_dir, exist_ok=True)
        joblib.dump(self.rf_model, os.path.join(output_dir, f"{self.platform}_rf.pkl"))
        joblib.dump(self.gb_model, os.path.join(output_dir, f"{self.platform}_gb.pkl"))

    def load(self, output_dir: str) -> None:
        """Loads fitted models."""
        rf_path = os.path.join(output_dir, f"{self.platform}_rf.pkl")
        gb_path = os.path.join(output_dir, f"{self.platform}_gb.pkl")
        if os.path.exists(rf_path):
            self.rf_model = joblib.load(rf_path)
        if os.path.exists(gb_path):
            self.gb_model = joblib.load(gb_path)
