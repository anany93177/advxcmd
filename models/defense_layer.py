"""Defense Mechanisms and Input Validation Layers for Adv-XCMD.
Implements:
1. Feasibility Projection (PE executable validity constraints)
2. Randomized Smoothing (Inference noise injection for certified margins)
3. Defensive Feature Sanitization & Gradient Regularization
"""

from typing import List, Optional, Tuple, Dict, Any
import math
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import norm, beta
from adv_xcmd.data.pe_feature_extractor import MANIPULABLE_FEATURE_INDICES, ADDITIVE_FEATURE_INDICES


class FeasiblePerturbationProjector:
    """Enforces domain-specific PE binary feasibility constraints on adversarial vectors.
    An attacker cannot alter non-manipulable features, and additive features
    (e.g., file size, section count, imported DLLs/functions) can only be non-decreasing.
    """

    def __init__(
        self,
        manipulable_indices: Optional[List[int]] = None,
        additive_indices: Optional[List[int]] = None
    ):
        self.manipulable_indices = manipulable_indices or MANIPULABLE_FEATURE_INDICES
        self.additive_indices = additive_indices or ADDITIVE_FEATURE_INDICES

    def project_perturbation(
        self,
        x_clean: torch.Tensor,
        x_adv: torch.Tensor,
        enforce_non_decreasing: bool = True
    ) -> torch.Tensor:
        """Projects adversarial candidate x_adv back onto the feasible PE manipulation space."""
        x_projected = x_adv.clone()
        num_features = x_clean.shape[-1]
        
        # Zero out non-manipulable features
        non_manipulable = [i for i in range(num_features) if i not in self.manipulable_indices]
        if non_manipulable:
            x_projected[..., non_manipulable] = x_clean[..., non_manipulable]

        # Enforce non-decreasing constraint on additive PE features (cannot delete bytes/imports/sections)
        if enforce_non_decreasing:
            for idx in self.additive_indices:
                if idx < num_features:
                    x_projected[..., idx] = torch.maximum(x_projected[..., idx], x_clean[..., idx])

        return x_projected


class RandomizedSmoothingDefense(nn.Module):
    """Adds calibrated Gaussian noise during training and inference.
    Smooths decision boundaries, preventing sharp gradient exploitation by attackers.
    """

    def __init__(self, sigma: float = 0.05, train_with_noise: bool = True):
        super().__init__()
        self.sigma = sigma
        self.train_with_noise = train_with_noise

    def forward(self, x: torch.Tensor, apply_noise: bool = True) -> torch.Tensor:
        if apply_noise and self.sigma > 0:
            if self.training and not self.train_with_noise:
                return x
            noise = torch.randn_like(x) * self.sigma
            return x + noise
        return x


class CertifiedRandomizedSmoother:
    """Certified Adversarial Defense via Randomized Smoothing (Cohen et al., 2019).
    Certifies an l2 robustness radius R = sigma * Phi^{-1}(p_A) around prediction x.
    """

    def __init__(self, base_classifier: nn.Module, sigma: float = 0.05, num_classes: int = 2):
        self.base_classifier = base_classifier
        self.sigma = sigma
        self.num_classes = num_classes

    def certify(
        self,
        x: torch.Tensor,
        n0: int = 20,
        n: int = 100,
        alpha: float = 0.001
    ) -> Tuple[int, float]:
        """Certifies robustness radius R for input tensor x.
        Returns:
            (predicted_class, certified_radius_l2). If certification fails, radius = 0.0.
        """
        self.base_classifier.eval()
        device = x.device
        
        # Selection phase (n0 samples)
        with torch.no_grad():
            x_rep_n0 = x.repeat(n0, 1)
            noise_n0 = torch.randn_like(x_rep_n0) * self.sigma
            logits_n0 = self.base_classifier(x_rep_n0 + noise_n0)
            preds_n0 = torch.argmax(logits_n0, dim=-1).cpu().numpy()
            
        counts_n0 = np.bincount(preds_n0, minlength=self.num_classes)
        top_class = int(np.argmax(counts_n0))

        # Estimation phase (n samples)
        with torch.no_grad():
            x_rep_n = x.repeat(n, 1)
            noise_n = torch.randn_like(x_rep_n) * self.sigma
            logits_n = self.base_classifier(x_rep_n + noise_n)
            preds_n = torch.argmax(logits_n, dim=-1).cpu().numpy()

        counts_n = np.bincount(preds_n, minlength=self.num_classes)
        count_top = int(counts_n[top_class])

        # Exact Clopper-Pearson 1-sided lower confidence bound for top_class
        if count_top == 0:
            p_lower = 0.0
        else:
            p_lower = float(beta.ppf(alpha, count_top, n - count_top + 1))

        if p_lower > 0.5:
            radius = self.sigma * norm.ppf(p_lower)
            return top_class, float(radius)
        else:
            return -1, 0.0 # ABSTAIN


class FeatureSanitizationLayer(nn.Module):
    """Sanitizes input feature vectors by clipping extreme outlier values."""

    def __init__(self, clip_min: float = -5.0, clip_max: float = 5.0):
        super().__init__()
        self.clip_min = clip_min
        self.clip_max = clip_max

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x, min=self.clip_min, max=self.clip_max)
