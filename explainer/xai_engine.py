"""Explainable AI (XAI) Engine for Malware Detection.
Implements Integrated Gradients and SHAP feature attributions
to explain why an executable was classified as malware or benign.
"""

from typing import List, Optional, Tuple, Dict
import numpy as np
import torch
import torch.nn as nn
from adv_xcmd.data.pe_feature_extractor import FEATURE_NAMES


class IntegratedGradientsExplainer:
    """Axiomatic Integrated Gradients explainer for PyTorch neural networks.
    Satisfies Completeness, Implementation Invariance, and Linearity axioms.
    """

    def __init__(
        self,
        model: nn.Module,
        steps: int = 50,
        feature_names: Optional[List[str]] = None,
        device: Optional[str] = None
    ):
        self.model = model
        self.steps = steps
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.feature_names = feature_names or FEATURE_NAMES

    def attribute(
        self,
        inputs: torch.Tensor,
        target_class: int = 1, # 1 = Malware attribution
        baseline: Optional[torch.Tensor] = None
    ) -> np.ndarray:
        """Computes Integrated Gradients for batch of inputs."""
        self.model.eval()
        inputs = inputs.clone().detach().to(self.device)
        batch_size, num_features = inputs.shape
        
        if baseline is None:
            # Default baseline: zero vector (neutral representation in scaled space)
            baseline = torch.zeros_like(inputs).to(self.device)
        else:
            baseline = baseline.clone().detach().to(self.device)

        # Generate interpolated path from baseline to input
        alphas = torch.linspace(0.0, 1.0, self.steps + 1).to(self.device)
        
        total_gradients = torch.zeros_like(inputs).to(self.device)
        
        for alpha in alphas:
            interpolated = baseline + alpha * (inputs - baseline)
            interpolated.requires_grad = True
            
            logits = self.model(interpolated)
            # Focus on target class score
            score = logits[:, target_class].sum()
            
            grad = torch.autograd.grad(score, interpolated, retain_graph=False, create_graph=False)[0]
            total_gradients += grad

        # Average gradients and multiply by (input - baseline)
        avg_gradients = total_gradients / (self.steps + 1)
        attributions = (inputs - baseline) * avg_gradients
        return attributions.detach().cpu().numpy()

    def get_top_features(
        self,
        attribution_vector: np.ndarray,
        top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """Returns top-k features and their attribution scores."""
        indices = np.argsort(-np.abs(attribution_vector))[:top_k]
        return [(self.feature_names[i], float(attribution_vector[i])) for i in indices]


class SHAPExplainerWrapper:
    """Wrapper for SHAP (SHapley Additive exPlanations) on PyTorch models."""

    def __init__(self, model: nn.Module, background_data: np.ndarray, device: Optional[str] = None):
        self.model = model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.background_data = background_data
        self.feature_names = FEATURE_NAMES
        self._explainer = None

    def _get_explainer(self):
        if self._explainer is None:
            try:
                import shap
                def predict_fn(x):
                    tensor = torch.tensor(x, dtype=torch.float32).to(self.device)
                    with torch.no_grad():
                        logits = self.model(tensor)
                        probs = torch.softmax(logits, dim=-1)
                    return probs.cpu().numpy()
                # Subsample background data for speed
                bg_sample = self.background_data[:min(50, len(self.background_data))]
                self._explainer = shap.KernelExplainer(predict_fn, bg_sample)
            except Exception:
                self._explainer = None
        return self._explainer

    def attribute(self, inputs: np.ndarray, nsamples: int = 60) -> np.ndarray:
        """Generates SHAP values for malware class (index 1)."""
        explainer = self._get_explainer()
        if explainer is not None:
            try:
                shap_values = explainer.shap_values(inputs, nsamples=nsamples)
                # shap_values can be list of [class 0, class 1]
                if isinstance(shap_values, list) and len(shap_values) == 2:
                    return shap_values[1]
                return shap_values
            except Exception:
                pass
        
        # Fallback to Integrated Gradients if KernelExplainer takes too long / fails
        ig = IntegratedGradientsExplainer(self.model, steps=30, device=self.device)
        tensor_in = torch.tensor(inputs, dtype=torch.float32)
        return ig.attribute(tensor_in, target_class=1)


class TreeSHAPExplainer:
    """Exact TreeExplainer SHAP wrapper for XC-MD tree models (XGBoost, LightGBM, RF).

    Handles both binary (Windows EMBER) and multiclass (Android CICMalDroid) SHAP output
    layouts across SHAP versions cleanly.
    """

    def __init__(self, model, feature_names: Optional[List[str]] = None):
        self.model = model
        self.feature_names = feature_names or FEATURE_NAMES
        self._explainer = None

    def _get_explainer(self):
        if self._explainer is None:
            import shap
            self._explainer = shap.TreeExplainer(self.model)
        return self._explainer

    @staticmethod
    def _normalize_shap_array(sv_raw, num_classes: Optional[int] = None) -> np.ndarray:
        """Normalize SHAP values to shape (N, F) for binary or (N, F, C) for multiclass."""
        if isinstance(sv_raw, list):
            # Old SHAP returns list of C arrays each of shape (N, F)
            stacked = np.stack([np.asarray(arr) for arr in sv_raw], axis=-1)
            if stacked.shape[-1] == 2:
                return stacked[:, :, 1]
            return stacked
        arr = np.asarray(sv_raw)
        if arr.ndim == 3:
            # Either (C, N, F) or (N, F, C)
            if num_classes is not None and arr.shape[0] == num_classes and arr.shape[-1] != num_classes:
                arr = np.transpose(arr, (1, 2, 0))
            if arr.shape[-1] == 2:
                return arr[:, :, 1]
            return arr
        return arr

    def explain_batch(self, X: np.ndarray, num_classes: Optional[int] = None) -> np.ndarray:
        """Compute normalized SHAP values for batch X."""
        explainer = self._get_explainer()
        sv_raw = explainer.shap_values(X)
        return self._normalize_shap_array(sv_raw, num_classes=num_classes)

    def explain_instance(
        self,
        x_row: np.ndarray,
        target_class: int = 1,
        num_classes: Optional[int] = None
    ) -> np.ndarray:
        """Return 1D SHAP attribution vector of length num_features for target_class."""
        x_2d = np.asarray(x_row, dtype=np.float32).reshape(1, -1)
        sv = self.explain_batch(x_2d, num_classes=num_classes)
        if sv.ndim == 3:
            cls_idx = min(max(int(target_class), 0), sv.shape[2] - 1)
            return sv[0, :, cls_idx]
        if target_class == 0 and num_classes == 2:
            # Binary SHAP corresponds to positive (malware) class; negate for benign class direction
            return -sv[0]
        return sv[0]


class LIMETabularExplainerWrapper:
    """LIME Tabular Explainer wrapper for XC-MD local rule and feature-level explanations."""

    def __init__(
        self,
        training_data: np.ndarray,
        feature_names: List[str],
        class_names: List[str],
        random_state: int = 42
    ):
        self.training_data = np.asarray(training_data, dtype=np.float32)
        self.feature_names = list(feature_names)
        self.class_names = list(class_names)
        self.random_state = random_state
        self._explainer = None

    def _get_explainer(self):
        if self._explainer is None:
            from lime.lime_tabular import LimeTabularExplainer
            self._explainer = LimeTabularExplainer(
                training_data=self.training_data,
                feature_names=self.feature_names,
                class_names=self.class_names,
                mode="classification",
                discretize_continuous=True,
                random_state=self.random_state,
            )
        return self._explainer

    def explain_instance(
        self,
        x_row: np.ndarray,
        predict_fn,
        target_class: int = 1,
        num_features: int = 10,
        num_samples: int = 1000
    ) -> Dict[str, object]:
        """Generate local LIME rule list and dense feature-weight vector for target_class."""
        explainer = self._get_explainer()
        x_1d = np.asarray(x_row, dtype=np.float64).ravel()

        # In binary classification LIME uses label=1 by default unless labels=(target_class,) is requested
        exp = explainer.explain_instance(
            data_row=x_1d,
            predict_fn=predict_fn,
            labels=(int(target_class),),
            num_features=num_features,
            num_samples=num_samples,
        )

        rules = exp.as_list(label=int(target_class))
        local_map = exp.local_exp.get(int(target_class), [])

        dense_weights = np.zeros(len(self.feature_names), dtype=np.float32)
        feature_weights: List[Tuple[str, float]] = []
        for feat_idx, weight in local_map:
            if 0 <= feat_idx < len(self.feature_names):
                dense_weights[feat_idx] = float(weight)
                feature_weights.append((self.feature_names[feat_idx], float(weight)))

        return {
            "rules": rules,
            "feature_weights": feature_weights,
            "dense_weights": dense_weights,
            "intercept": float(exp.intercept.get(int(target_class), 0.0)),
            "local_pred": float(exp.local_pred[0]) if getattr(exp, "local_pred", None) is not None else None,
        }
