"""Explanation-Guided Adversarial Evasion Attack.
Exploits XAI attribution scores (e.g., SHAP, Integrated Gradients) to pinpoint
and perturb the highest-impact features, bypassing malware detection.
References:
- Slack et al. (2020) 'Fooling LIME and SHAP'
- Severi et al. (2021) 'Explanation-Guided Backdoor/Evasion Attacks'
"""

from typing import List, Optional
import numpy as np
import torch
import torch.nn as nn
from adv_xcmd.models.defense_layer import FeasiblePerturbationProjector
from adv_xcmd.data.pe_feature_extractor import MANIPULABLE_FEATURE_INDICES


class ExplanationGuidedAttack:
    """Attacks the classifier by specifically altering features highlighted by the Explainer."""

    def __init__(
        self,
        model: nn.Module,
        top_k: int = 5,
        perturbation_magnitude: float = 0.35,
        benign_reference: Optional[np.ndarray] = None,
        device: Optional[str] = None
    ):
        self.model = model
        self.top_k = top_k
        self.perturbation_magnitude = perturbation_magnitude
        self.benign_reference = benign_reference
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.projector = FeasiblePerturbationProjector()

    def generate(
        self,
        X: torch.Tensor,
        feature_attributions: np.ndarray,
        manipulable_only: bool = True
    ) -> torch.Tensor:
        """Perturbs the top-k most important features identified in feature_attributions."""
        self.model.eval()
        X_adv = X.clone().detach().to(self.device)
        batch_size, num_features = X.shape
        
        # Ensure attributions match shape
        if isinstance(feature_attributions, torch.Tensor):
            attr_np = feature_attributions.detach().cpu().numpy()
        else:
            attr_np = np.array(feature_attributions)

        for i in range(batch_size):
            sample_attr = attr_np[i]
            
            # Rank features by positive attribution towards Malware (class 1)
            sorted_indices = np.argsort(-sample_attr)
            
            perturbed_count = 0
            for idx in sorted_indices:
                if manipulable_only and idx not in MANIPULABLE_FEATURE_INDICES:
                    continue
                    
                # Perturb feature towards benign reference or reduce malware indicator
                if self.benign_reference is not None:
                    target_val = float(self.benign_reference[idx])
                    current_val = X_adv[i, idx].item()
                    step = (target_val - current_val) * self.perturbation_magnitude
                    X_adv[i, idx] += step
                else:
                    # Subtract magnitude along gradient of maliciousness
                    X_adv[i, idx] -= self.perturbation_magnitude
                    
                perturbed_count += 1
                if perturbed_count >= self.top_k:
                    break

        # Project onto executable feasibility constraints
        X_adv = self.projector.project_perturbation(X.to(self.device), X_adv)
        return X_adv.detach()
