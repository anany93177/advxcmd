"""Explanation Protection & Differential Privacy Masking Engine.
Provides formal Differential Privacy for released feature attribution vectors
via norm-bounded clipping and calibrated Laplace or Gaussian noise injection (Dwork et al., 2006, 2014).
Preserves relative rankings for security analysts while provably mitigating adversarial gradient inversion.
Includes stateful PrivacyAccountant for multi-query composition tracking.
"""

from typing import Dict, List, Tuple, Any, Optional
import math
import numpy as np
import os
import json

from adv_xcmd.data.windows_100_constraints import WINDOWS_100_FEATURE_NAMES
from adv_xcmd.android.android_100_constraints import ANDROID_100_FEATURE_NAMES

# High-Level Semantic Security Domains for Windows PE 100 Features
PE_100_SEMANTIC_DOMAINS: Dict[str, List[int]] = {
    "General File Metadata": [pos for pos, f in enumerate(WINDOWS_100_FEATURE_NAMES) if int(f.replace("F", "")) < 128],
    "Header & Machine Configuration": [pos for pos, f in enumerate(WINDOWS_100_FEATURE_NAMES) if 128 <= int(f.replace("F", "")) < 256],
    "Byte Histogram & Entropy Profiling": [pos for pos, f in enumerate(WINDOWS_100_FEATURE_NAMES) if 256 <= int(f.replace("F", "")) < 512],
    "String Properties & Statistical Density": [pos for pos, f in enumerate(WINDOWS_100_FEATURE_NAMES) if 512 <= int(f.replace("F", "")) < 616],
    "Section Properties & Slack Anomalies": [pos for pos, f in enumerate(WINDOWS_100_FEATURE_NAMES) if 616 <= int(f.replace("F", "")) < 700],
    "Imports, Exports & API Linkage": [pos for pos, f in enumerate(WINDOWS_100_FEATURE_NAMES) if int(f.replace("F", "")) >= 700]
}

# High-Level Semantic Security Domains for Android APK 100 Features
ANDROID_100_SEMANTIC_DOMAINS: Dict[str, List[int]] = {
    "Process & Memory Execution": [pos for pos, f in enumerate(ANDROID_100_FEATURE_NAMES) if any(k in f.lower() for k in ["mmap", "mprotect", "clone", "exec", "fork", "wait"])],
    "Filesystem & I/O Operations": [pos for pos, f in enumerate(ANDROID_100_FEATURE_NAMES) if any(k in f.lower() for k in ["read", "write", "open", "close", "access", "stat", "unlink", "mkdir"])],
    "Network & Socket IPC": [pos for pos, f in enumerate(ANDROID_100_FEATURE_NAMES) if any(k in f.lower() for k in ["socket", "connect", "send", "recv", "bind", "ioctl", "fcntl"])],
    "Time & Temporal Evasion": [pos for pos, f in enumerate(ANDROID_100_FEATURE_NAMES) if any(k in f.lower() for k in ["time", "sleep", "nanosleep", "clock"])],
    "Privilege & Security Enforcement": [pos for pos, f in enumerate(ANDROID_100_FEATURE_NAMES) if any(k in f.lower() for k in ["admin", "device", "priority", "chmod", "chown", "sig"])]
}


class PrivacyAccountant:
    """Stateful Differential Privacy Accountant.
    Tracks privacy budget consumption over sequential queries using Basic and Advanced Composition theorems.
    """

    def __init__(self, total_epsilon_budget: float = 10.0, target_delta: float = 1e-5):
        self.total_epsilon_budget = total_epsilon_budget
        self.target_delta = target_delta
        self.query_history: List[Dict[str, Any]] = []
        self.cumulative_basic_epsilon: float = 0.0

    def record_query(self, query_id: str, epsilon_i: float, clip_bound: float) -> Dict[str, Any]:
        """Records a new explanation query and updates privacy consumption."""
        self.query_history.append({
            "query_id": query_id,
            "epsilon": epsilon_i,
            "clip_bound": clip_bound
        })
        self.cumulative_basic_epsilon += epsilon_i
        k = len(self.query_history)

        # Advanced Composition Theorem (Dwork et al., 2010)
        # eps' = sqrt(2 * k * ln(1/delta)) * eps + k * eps * (e^eps - 1)
        if k > 1:
            mean_eps = self.cumulative_basic_epsilon / k
            term1 = math.sqrt(2.0 * k * math.log(1.0 / self.target_delta)) * mean_eps
            term2 = k * mean_eps * (math.exp(mean_eps) - 1.0)
            advanced_eps = float(term1 + term2)
        else:
            advanced_eps = self.cumulative_basic_epsilon

        budget_exhausted = (self.cumulative_basic_epsilon > self.total_epsilon_budget)

        return {
            "query_number": k,
            "query_epsilon": epsilon_i,
            "cumulative_basic_epsilon": round(self.cumulative_basic_epsilon, 4),
            "advanced_composed_epsilon": round(advanced_eps, 4),
            "total_budget": self.total_epsilon_budget,
            "target_delta": self.target_delta,
            "budget_exhausted": budget_exhausted,
            "remaining_basic_budget": max(0.0, round(self.total_epsilon_budget - self.cumulative_basic_epsilon, 4))
        }

    def reset(self) -> None:
        """Resets accountant history."""
        self.query_history.clear()
        self.cumulative_basic_epsilon = 0.0


class ExplanationMasker:
    """Masks and fortifies XAI attribution vectors using calibrated Differential Privacy.
    Satisfies formal (eps_DP, delta_DP)-Differential Privacy on released explanations.
    Note: Protects explanation outputs against attribution reconstruction attacks;
    does NOT provide differential privacy for model training weights.
    """

    def __init__(
        self,
        dp_epsilon: float = 2.0,
        dp_delta: float = 1e-5,
        clip_bound: float = 0.50,
        noise_mechanism: str = "laplace",
        platform: str = "windows"
    ):
        self.dp_epsilon = max(dp_epsilon, 1e-4)
        self.dp_delta = max(dp_delta, 1e-9)
        self.clip_bound = clip_bound
        self.noise_mechanism = noise_mechanism.lower()
        self.global_l1_sensitivity = 2.0 * self.clip_bound
        self.global_l2_sensitivity = 2.0 * self.clip_bound
        self.platform = platform.lower()

        # Calibrate noise scale
        if self.noise_mechanism == "laplace":
            self.noise_scale = self.global_l1_sensitivity / self.dp_epsilon
        else:  # Gaussian
            self.noise_scale = (self.global_l2_sensitivity * math.sqrt(2.0 * math.log(1.25 / self.dp_delta))) / self.dp_epsilon

        if self.platform == "android":
            self.feature_names = ANDROID_100_FEATURE_NAMES
            self.semantic_domains = ANDROID_100_SEMANTIC_DOMAINS
        else:
            self.feature_names = WINDOWS_100_FEATURE_NAMES
            self.semantic_domains = PE_100_SEMANTIC_DOMAINS

        self.accountant = PrivacyAccountant(total_epsilon_budget=10.0, target_delta=self.dp_delta)

    def clip_attributions(self, attributions: np.ndarray) -> np.ndarray:
        """Enforces sensitivity bound by clipping L1/L2 norm to clip_bound."""
        if self.noise_mechanism == "laplace":
            norm = np.sum(np.abs(attributions), axis=-1, keepdims=True)
        else:
            norm = np.linalg.norm(attributions, axis=-1, keepdims=True)
        clip_factor = np.minimum(1.0, self.clip_bound / (norm + 1e-12))
        return attributions * clip_factor

    def apply_noise(self, attributions: np.ndarray) -> np.ndarray:
        """Adds calibrated Laplacian or Gaussian noise satisfying Differential Privacy."""
        clipped = self.clip_attributions(attributions)
        if self.noise_mechanism == "laplace":
            noise = np.random.laplace(0.0, self.noise_scale, size=clipped.shape)
        else:
            noise = np.random.normal(0.0, self.noise_scale, size=clipped.shape)
        return clipped + noise

    def compute_privacy_accounting(
        self,
        raw_attributions: np.ndarray,
        protected_attributions: np.ndarray
    ) -> Dict[str, Any]:
        """Calculates formal privacy accounting and Signal-to-Noise Ratio (SNR)."""
        signal_power = np.mean(raw_attributions ** 2)
        noise = protected_attributions - self.clip_attributions(raw_attributions)
        noise_power = np.mean(noise ** 2) + 1e-12
        snr_db = float(10.0 * np.log10(signal_power / noise_power)) if signal_power > 0 else 0.0

        return {
            "privacy_budget_epsilon": float(self.dp_epsilon),
            "privacy_delta": float(self.dp_delta),
            "noise_mechanism": self.noise_mechanism,
            "clipping_bound": float(self.clip_bound),
            "global_sensitivity": float(self.global_l1_sensitivity),
            "calibrated_noise_scale": round(float(self.noise_scale), 4),
            "snr_db": round(snr_db, 2),
            "dp_scope": "Explanation-Vector Release Protection Only (Not Model Weights DP)"
        }

    def aggregate_semantic_domains(self, attribution_vector: np.ndarray) -> Dict[str, float]:
        """Aggregates low-level feature attributions into high-level cybersecurity concepts."""
        domain_scores = {}
        for domain_name, feature_indices in self.semantic_domains.items():
            valid_indices = [idx for idx in feature_indices if idx < len(attribution_vector)]
            if valid_indices:
                score = float(np.sum(attribution_vector[valid_indices]))
            else:
                score = 0.0
            domain_scores[domain_name] = round(score, 4)
        return domain_scores

    def get_protected_explanation(
        self,
        raw_attributions: np.ndarray,
        top_k: int = 5,
        query_id: str = "query_default"
    ) -> Dict[str, Any]:
        """Produces robust explanation containing protected feature rankings,
        semantic domain insights, and privacy accounting metrics.
        """
        protected_attr = self.apply_noise(raw_attributions)

        indices = np.argsort(-np.abs(protected_attr))[:top_k]
        top_features = [
            {
                "feature": self.feature_names[i] if i < len(self.feature_names) else f"feature_{i}",
                "attribution": float(protected_attr[i]),
                "rank": rank + 1
            }
            for rank, i in enumerate(indices)
        ]

        semantic_summary = self.aggregate_semantic_domains(protected_attr)
        accounting = self.compute_privacy_accounting(raw_attributions, protected_attr)
        composition = self.accountant.record_query(query_id, self.dp_epsilon, self.clip_bound)

        return {
            "platform": self.platform,
            "top_protected_features": top_features,
            "semantic_domains": semantic_summary,
            "protected_attributions": protected_attr,
            "privacy_accounting": accounting,
            "composition_status": composition
        }
