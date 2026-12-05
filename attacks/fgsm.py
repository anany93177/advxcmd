"""Fast Gradient Sign Method (FGSM) Attack for Malware Feature Vectors.
Goodfellow et al. (2014) adapted for discrete & bounded static PE features.
"""

from typing import Optional
import torch
import torch.nn as nn
from adv_xcmd.models.defense_layer import FeasiblePerturbationProjector


class FGSMAttack:
    """Computes single-step gradient sign evasion perturbation with standardized objectives."""

    def __init__(
        self,
        model: nn.Module,
        epsilon: float = 0.15,
        target_class: Optional[int] = 0, # Default: 0 (Targeted Evasion towards Benign)
        feasible: bool = True,
        device: Optional[str] = None
    ):
        self.model = model
        self.epsilon = epsilon
        self.target_class = target_class
        self.feasible = feasible
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.criterion = nn.CrossEntropyLoss()
        self.projector = FeasiblePerturbationProjector()

    def generate(self, X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Generates FGSM adversarial samples."""
        self.model.eval()
        X = X.clone().detach().to(self.device)
        y = y.clone().detach().to(self.device)
        
        X.requires_grad = True
        logits = self.model(X)
        
        if self.target_class is not None:
            # Targeted: Minimize loss towards target class (e.g. Benign = 0)
            target = torch.full_like(y, self.target_class)
            loss = self.criterion(logits, target)
            grad = torch.autograd.grad(loss, X, retain_graph=False, create_graph=False)[0]
            # Step in negative gradient direction to minimize target loss
            X_adv = X - self.epsilon * torch.sign(grad)
        else:
            # Untargeted: Maximize loss on original true label
            loss = self.criterion(logits, y)
            grad = torch.autograd.grad(loss, X, retain_graph=False, create_graph=False)[0]
            # Step in positive gradient direction to maximize true label error
            X_adv = X + self.epsilon * torch.sign(grad)
        
        # Enforce PE feasibility constraints if enabled
        if self.feasible:
            X_adv = self.projector.project_perturbation(X, X_adv)
            
        return X_adv.detach()
