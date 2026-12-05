"""Projected Gradient Descent (PGD) Evasion Attack.
Iterative gradient evasion attack with projection onto L_infinity ball
and PE binary feasibility constraints.
"""

from typing import Optional
import torch
import torch.nn as nn
from adv_xcmd.models.defense_layer import FeasiblePerturbationProjector


class PGDAttack:
    """Multi-step Projected Gradient Descent attack against malware classifiers."""

    def __init__(
        self,
        model: nn.Module,
        epsilon: float = 0.15,
        alpha: float = 0.02,
        steps: int = 20,
        random_start: bool = True,
        target_class: Optional[int] = 0, # Default target: 0 (Benign evasion)
        feasible: bool = True,
        device: Optional[str] = None
    ):
        self.model = model
        self.epsilon = epsilon
        self.alpha = alpha
        self.steps = steps
        self.random_start = random_start
        self.target_class = target_class
        self.feasible = feasible
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.criterion = nn.CrossEntropyLoss()
        self.projector = FeasiblePerturbationProjector()

    def generate(self, X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Generates PGD adversarial samples."""
        self.model.eval()
        X = X.clone().detach().to(self.device)
        y = y.clone().detach().to(self.device)
        
        # Initialize candidate
        if self.random_start:
            delta = torch.empty_like(X).uniform_(-self.epsilon, self.epsilon)
            X_adv = X + delta
            if self.feasible:
                X_adv = self.projector.project_perturbation(X, X_adv)
        else:
            X_adv = X.clone()

        for _ in range(self.steps):
            X_adv.requires_grad = True
            logits = self.model(X_adv)
            
            if self.target_class is not None:
                # Targeted attack: Force prediction towards Benign (0)
                target = torch.full_like(y, self.target_class)
                loss = self.criterion(logits, target)
                grad = torch.autograd.grad(loss, X_adv, retain_graph=False, create_graph=False)[0]
                # Step to minimize target loss
                X_adv = X_adv.detach() - self.alpha * torch.sign(grad)
            else:
                # Untargeted: Maximize loss on original label
                loss = self.criterion(logits, y)
                grad = torch.autograd.grad(loss, X_adv, retain_graph=False, create_graph=False)[0]
                # Step to maximize loss
                X_adv = X_adv.detach() + self.alpha * torch.sign(grad)
                
            # Project onto epsilon ball around X
            delta = torch.clamp(X_adv - X, min=-self.epsilon, max=self.epsilon)
            X_adv = X + delta
            
            # Enforce executable feasibility constraints
            if self.feasible:
                X_adv = self.projector.project_perturbation(X, X_adv)
            
        return X_adv.detach()
