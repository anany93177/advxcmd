"""Stability Metrics for Explainable AI (XAI) under Adversarial Attack.
Quantifies explanation resilience against adversarial manipulation:
- Cosine Similarity
- Top-K Feature Overlap (Jaccard)
- Spearman Rank Correlation
- Attribution Change (L1, L2 norm differences)
- Explanation Lipschitz Sensitivity
"""

from typing import Dict, List, Tuple, Any
import numpy as np
from scipy.stats import spearmanr


class ExplanationStabilityEvaluator:
    """Evaluates the stability, consistency, and fidelity of XAI explanations under adversarial attacks."""

    @staticmethod
    def cosine_similarity(attr_clean: np.ndarray, attr_adv: np.ndarray) -> float:
        """Computes Cosine Similarity between clean and adversarial explanation vectors."""
        norm_clean = np.linalg.norm(attr_clean)
        norm_adv = np.linalg.norm(attr_adv)
        if norm_clean < 1e-9 or norm_adv < 1e-9:
            return 1.0 if (norm_clean < 1e-9 and norm_adv < 1e-9) else 0.0
        dot_prod = np.dot(attr_clean, attr_adv)
        cos_sim = dot_prod / (norm_clean * norm_adv)
        return float(np.clip(cos_sim, -1.0, 1.0))

    @staticmethod
    def top_k_jaccard_similarity(attr_clean: np.ndarray, attr_adv: np.ndarray, k: int = 5) -> float:
        """Computes Jaccard similarity between the top-k features of clean and adversarial explanations.
        1.0 = perfect preservation of top explanatory features.
        0.0 = total explanation inversion.
        """
        top_clean = set(np.argsort(-np.abs(attr_clean))[:k])
        top_adv = set(np.argsort(-np.abs(attr_adv))[:k])

        intersection = len(top_clean.intersection(top_adv))
        union = len(top_clean.union(top_adv))

        return float(intersection / union) if union > 0 else 1.0

    @staticmethod
    def rank_correlation(attr_clean: np.ndarray, attr_adv: np.ndarray) -> float:
        """Computes Spearman's rank correlation between clean and adversarial attributions."""
        corr, _ = spearmanr(attr_clean, attr_adv)
        return float(corr) if not np.isnan(corr) else 0.0

    @staticmethod
    def attribution_change(attr_clean: np.ndarray, attr_adv: np.ndarray) -> Dict[str, float]:
        """Computes L1 and L2 norm distance between clean and adversarial attribution vectors."""
        diff = attr_clean - attr_adv
        l1_change = float(np.sum(np.abs(diff)))
        l2_change = float(np.linalg.norm(diff))
        rel_l2 = l2_change / (float(np.linalg.norm(attr_clean)) + 1e-9)
        return {
            "l1_attribution_change": round(l1_change, 4),
            "l2_attribution_change": round(l2_change, 4),
            "relative_l2_change": round(rel_l2, 4)
        }

    @staticmethod
    def explanation_sensitivity(
        x_clean: np.ndarray,
        x_adv: np.ndarray,
        attr_clean: np.ndarray,
        attr_adv: np.ndarray
    ) -> float:
        """Measures explanation Lipschitz sensitivity (rate of explanation shift per input perturbation).
        Lower values denote superior explanation stability.
        """
        diff_x = np.linalg.norm(x_clean - x_adv)
        diff_attr = np.linalg.norm(attr_clean - attr_adv)

        if diff_x < 1e-6:
            return 0.0
        return float(diff_attr / diff_x)

    def evaluate_batch_stability(
        self,
        X_clean: np.ndarray,
        X_adv: np.ndarray,
        attrs_clean: np.ndarray,
        attrs_adv: np.ndarray,
        k: int = 5
    ) -> Dict[str, float]:
        """Computes average stability metrics across an entire evaluation batch."""
        cosines = []
        jaccards_5 = []
        jaccards_10 = []
        correlations = []
        l1_changes = []
        l2_changes = []
        sensitivities = []

        batch_size = len(X_clean)
        for i in range(batch_size):
            cos = self.cosine_similarity(attrs_clean[i], attrs_adv[i])
            j5 = self.top_k_jaccard_similarity(attrs_clean[i], attrs_adv[i], k=min(k, len(attrs_clean[i])))
            j10 = self.top_k_jaccard_similarity(attrs_clean[i], attrs_adv[i], k=min(10, len(attrs_clean[i])))
            c = self.rank_correlation(attrs_clean[i], attrs_adv[i])
            chg = self.attribution_change(attrs_clean[i], attrs_adv[i])
            s = self.explanation_sensitivity(X_clean[i], X_adv[i], attrs_clean[i], attrs_adv[i])

            cosines.append(cos)
            jaccards_5.append(j5)
            jaccards_10.append(j10)
            correlations.append(c)
            l1_changes.append(chg["l1_attribution_change"])
            l2_changes.append(chg["l2_attribution_change"])
            sensitivities.append(s)

        return {
            "mean_cosine_similarity": float(np.mean(cosines)),
            "mean_top5_jaccard": float(np.mean(jaccards_5)),
            "mean_top10_jaccard": float(np.mean(jaccards_10)),
            "mean_spearman_rank_correlation": float(np.mean(correlations)),
            "mean_l1_attribution_change": float(np.mean(l1_changes)),
            "mean_l2_attribution_change": float(np.mean(l2_changes)),
            "mean_explanation_sensitivity": float(np.mean(sensitivities))
        }
