"""Unified Adversarial Attacks Engine for 100-Feature Cross-Platform Models.
Implements:
1. Fast Gradient Sign Method (FGSM) under Feasible Constraints
2. Projected Gradient Descent (PGD) with Feasible Domain Projections
3. Adaptive White-Box PGD (Unconstrained Theoretical Evasion Bound)
4. Explanation-Guided Attacks (Targeting Top-K Influential Features from Integrated Gradients)
5. Black-Box Transfer Attacks (Surrogate-to-Target Evasion)
"""

from typing import Optional, List, Dict, Any
import torch
import torch.nn as nn
import numpy as np

from adv_xcmd.defenses.feasible_projector_100 import Windows100FeasibleProjector, Android100FeasibleProjector


class FGSM100:
    """Fast Gradient Sign Method for 100-feature cross-platform models."""

    def __init__(
        self,
        model: nn.Module,
        platform: str = "windows",
        epsilon: float = 0.15,
        feasible: bool = True,
        device: Optional[str] = None
    ):
        self.model = model
        self.platform = platform.lower()
        self.epsilon = epsilon
        self.feasible = feasible
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.projector = Windows100FeasibleProjector() if self.platform == "windows" else Android100FeasibleProjector()

    def generate(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        x_adv = x.clone().detach().to(self.device)
        x_adv.requires_grad = True
        y = y.to(self.device)

        logits = self.model(x_adv)
        loss = nn.CrossEntropyLoss()(logits, y)
        self.model.zero_grad()
        loss.backward()

        grad_sign = x_adv.grad.data.sign()
        x_candidate = x_adv + self.epsilon * grad_sign

        if self.feasible:
            x_candidate = self.projector.project_perturbation(x.to(self.device), x_candidate)

        return x_candidate.detach()


class PGD100:
    """Projected Gradient Descent with Domain Feasibility Projections for 100-feature models."""

    def __init__(
        self,
        model: nn.Module,
        platform: str = "windows",
        epsilon: float = 0.25,
        alpha: float = 0.05,
        steps: int = 15,
        feasible: bool = True,
        device: Optional[str] = None
    ):
        self.model = model
        self.platform = platform.lower()
        self.epsilon = epsilon
        self.alpha = alpha
        self.steps = steps
        self.feasible = feasible
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.projector = Windows100FeasibleProjector() if self.platform == "windows" else Android100FeasibleProjector()

    def generate(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        x_clean = x.clone().detach().to(self.device)
        y = y.to(self.device)

        # Random initialization within epsilon ball
        x_adv = x_clean + torch.FloatTensor(*x.shape).uniform_(-self.epsilon, self.epsilon).to(self.device)
        if self.feasible:
            x_adv = self.projector.project_perturbation(x_clean, x_adv)

        for _ in range(self.steps):
            x_adv.requires_grad = True
            logits = self.model(x_adv)
            loss = nn.CrossEntropyLoss()(logits, y)
            self.model.zero_grad()
            loss.backward()

            with torch.no_grad():
                grad_sign = x_adv.grad.data.sign()
                x_adv = x_adv + self.alpha * grad_sign
                # Projection to epsilon ball
                eta = torch.clamp(x_adv - x_clean, min=-self.epsilon, max=self.epsilon)
                x_adv = x_clean + eta
                if self.feasible:
                    x_adv = self.projector.project_perturbation(x_clean, x_adv)

        return x_adv.detach()


class ExplanationGuidedAttack100:
    """Targets top-k most influential features identified by Integrated Gradients."""

    def __init__(
        self,
        model: nn.Module,
        platform: str = "windows",
        top_k: int = 10,
        perturbation_magnitude: float = 1.0,
        benign_reference: Optional[np.ndarray] = None,
        device: Optional[str] = None
    ):
        self.model = model
        self.platform = platform.lower()
        self.top_k = top_k
        self.magnitude = perturbation_magnitude
        self.benign_ref = benign_reference
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.projector = Windows100FeasibleProjector() if self.platform == "windows" else Android100FeasibleProjector()

    def generate(self, x: torch.Tensor, attributions: np.ndarray) -> torch.Tensor:
        x_clean = x.clone().detach().to(self.device)
        x_adv = x_clean.clone()

        batch_size = x.shape[0]
        ref = torch.tensor(self.benign_ref, dtype=torch.float32).to(self.device) if self.benign_ref is not None else torch.zeros(100).to(self.device)

        for i in range(batch_size):
            top_indices = np.argsort(-np.abs(attributions[i]))[:self.top_k]
            # Shift towards benign reference for top-k features
            for idx in top_indices:
                direction = (ref[idx] - x_clean[i, idx]).sign()
                x_adv[i, idx] += direction * self.magnitude

        # Enforce domain feasibility
        x_adv = self.projector.project_perturbation(x_clean, x_adv)
        return x_adv.detach()


class BlackBoxTransferAttack100:
    """Crafts adversarial examples on a surrogate model and evaluates evasion transfer against a target model."""

    def __init__(
        self,
        surrogate_model: nn.Module,
        target_model: nn.Module,
        platform: str = "windows",
        epsilon: float = 0.50,
        steps: int = 15,
        feasible: bool = True,
        device: Optional[str] = None
    ):
        self.surrogate = surrogate_model
        self.target = target_model
        self.pgd = PGD100(surrogate_model, platform=platform, epsilon=epsilon, steps=steps, feasible=feasible, device=device)

    def evaluate_transfer(self, x: torch.Tensor, y: torch.Tensor) -> Dict[str, float]:
        x_adv = self.pgd.generate(x, y)
        with torch.no_grad():
            clean_logits = self.target(x)
            clean_preds = torch.argmax(clean_logits, dim=-1)
            adv_logits = self.target(x_adv)
            adv_preds = torch.argmax(adv_logits, dim=-1)

            clean_acc = float((clean_preds == y).float().mean().item())
            adv_acc = float((adv_preds == y).float().mean().item())

            malware_mask = (y == 1) if (y.max() == 1) else (y != 4)
            if malware_mask.sum() > 0:
                correct_mal = (clean_preds[malware_mask] == y[malware_mask])
                if correct_mal.sum() > 0:
                    evaded = (adv_preds[malware_mask][correct_mal] != y[malware_mask][correct_mal]).float()
                    asr = float(evaded.mean().item())
                else:
                    asr = 0.0
            else:
                asr = 0.0

        return {
            "surrogate_clean_acc": clean_acc,
            "target_adv_acc": adv_acc,
            "transfer_asr": asr
        }
