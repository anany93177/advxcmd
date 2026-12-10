"""Version-independent model loaders for ADV-XCMD dashboard deployment.

Avoids scikit-learn / joblib pickle ABI incompatibilities (e.g., Tree.__cinit__
signature changes across scikit-learn releases) by storing RandomForest trees
and StandardScaler parameters as pure NumPy arrays in .npz archives, and
loading XGBoost models via native XGBoost JSON format.
"""

from __future__ import annotations

import numpy as np
import xgboost as xgb


class PortableRandomForest:
    """Pure-NumPy RandomForest inference matching scikit-learn's predict_proba."""

    def __init__(
        self,
        children_left: np.ndarray,
        children_right: np.ndarray,
        feature: np.ndarray,
        threshold: np.ndarray,
        value: np.ndarray,
        offsets: np.ndarray,
        n_classes: int,
    ) -> None:
        self.children_left = np.asarray(children_left, dtype=np.int32)
        self.children_right = np.asarray(children_right, dtype=np.int32)
        self.feature = np.asarray(feature, dtype=np.int32)
        self.threshold = np.asarray(threshold, dtype=np.float64)
        self.value = np.asarray(value, dtype=np.float64)
        self.offsets = np.asarray(offsets, dtype=np.int32)
        self.n_classes_ = int(n_classes)
        self.n_estimators = len(self.offsets) - 1

    @classmethod
    def load(cls, path: str) -> "PortableRandomForest":
        """Load a portable RandomForest archive (.npz) without pickle."""
        with np.load(path, allow_pickle=False) as data:
            return cls(
                children_left=data["children_left"],
                children_right=data["children_right"],
                feature=data["feature"],
                threshold=data["threshold"],
                value=data["value"],
                offsets=data["offsets"],
                n_classes=int(data["n_classes"][0]),
            )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return averaged class probabilities across all trees for input batch X."""
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)

        n_samples = X_arr.shape[0]
        sample_idx = np.arange(n_samples)
        proba_sum = np.zeros((n_samples, self.n_classes_), dtype=np.float64)

        for tree_idx in range(self.n_estimators):
            base = int(self.offsets[tree_idx])
            nodes = np.full(n_samples, base, dtype=np.int32)
            while True:
                left = self.children_left[nodes]
                active = left != -1
                if not np.any(active):
                    break
                act_idx = sample_idx[active]
                act_nodes = nodes[active]
                feats = self.feature[act_nodes]
                go_left = X_arr[act_idx, feats] <= self.threshold[act_nodes]
                nodes[active] = np.where(
                    go_left,
                    base + left[active],
                    base + self.children_right[act_nodes],
                )
            proba_sum += self.value[nodes]

        return proba_sum / self.n_estimators

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predicted class indices for input batch X."""
        return np.argmax(self.predict_proba(X), axis=1)


class PortableStandardScaler:
    """Pure-NumPy StandardScaler matching scikit-learn's transform."""

    def __init__(self, mean: np.ndarray, scale: np.ndarray, var: np.ndarray, n_features_in: int) -> None:
        self.mean_ = np.asarray(mean, dtype=np.float64)
        self.scale_ = np.asarray(scale, dtype=np.float64)
        self.var_ = np.asarray(var, dtype=np.float64)
        self.n_features_in_ = int(n_features_in)

    @classmethod
    def load(cls, path: str) -> "PortableStandardScaler":
        """Load a portable StandardScaler archive (.npz) without pickle."""
        with np.load(path, allow_pickle=False) as data:
            return cls(
                mean=data["mean"],
                scale=data["scale"],
                var=data["var"],
                n_features_in=int(data["n_features_in"][0]),
            )

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Standardize features using stored training mean and scale."""
        X_arr = np.asarray(X, dtype=np.float64)
        safe_scale = np.where(self.scale_ == 0.0, 1.0, self.scale_)
        return (X_arr - self.mean_) / safe_scale


def load_portable_xgb(path: str) -> xgb.XGBClassifier:
    """Load an XGBoost classifier from native version-portable JSON format."""
    model = xgb.XGBClassifier()
    model.load_model(path)
    return model
