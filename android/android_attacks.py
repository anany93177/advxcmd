"""Adversarial Evasion Attacks for Android APK Classifiers.
Implements:
1. AndroidFGSMAttack (Single-step gradient evasion with APK feasibility)
2. AndroidPGDAttack (Iterative Projected Gradient Descent with APK feasibility & unconstrained)
3. AndroidExplanationGuidedAttack (XAI-exploiting evasion targeting top system calls/perms)
4. AndroidEvasionSimulator (Comprehensive evasion evaluation across attack budgets)
"""

from typing import Optional, List, Dict, Any
import torch
import torch.nn as nn
import numpy as np
from adv_xcmd.android.defense_layer import AndroidFeasibleProjector
from adv_xcmd.android.android_feature_extractor import ANDROID_MANIPULABLE_INDICES


class AndroidFGSMAttack:
    """Fast Gradient Sign Method tailored for Android APK feature representations."""

    def __init__(
        self,
        model: nn.Module,
        epsilon: float = 0.15,
        target_class: Optional[int] = 0, # Default: 0 (Targeted evasion towards Benign)
        feasible: bool = True,
        device: Optional[str] = None
    ):
        self.model = model
        self.epsilon = epsilon
        self.target_class = target_class
        self.feasible = feasible
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.criterion = nn.CrossEntropyLoss()
        self.projector = AndroidFeasibleProjector()

    def generate(self, X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        X = X.clone().detach().to(self.device)
        y = y.clone().detach().to(self.device)

        X.requires_grad = True
        logits = self.model(X)

        if self.target_class is not None:
            target = torch.full_like(y, self.target_class)
            loss = self.criterion(logits, target)
            grad = torch.autograd.grad(loss, X, retain_graph=False, create_graph=False)[0]
            X_adv = X - self.epsilon * torch.sign(grad)
        else:
            loss = self.criterion(logits, y)
            grad = torch.autograd.grad(loss, X, retain_graph=False, create_graph=False)[0]
            X_adv = X + self.epsilon * torch.sign(grad)

        if self.feasible:
            X_adv = self.projector.project_perturbation(X, X_adv)

        return X_adv.detach()


class AndroidPGDAttack:
    """Projected Gradient Descent Attack against Android Malware Classifiers."""

    def __init__(
        self,
        model: nn.Module,
        epsilon: float = 0.15,
        alpha: float = 0.02,
        steps: int = 20,
        random_start: bool = True,
        target_class: Optional[int] = 0,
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
        self.projector = AndroidFeasibleProjector()

    def generate(self, X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        X = X.clone().detach().to(self.device)
        y = y.clone().detach().to(self.device)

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
                target = torch.full_like(y, self.target_class)
                loss = self.criterion(logits, target)
                grad = torch.autograd.grad(loss, X_adv, retain_graph=False, create_graph=False)[0]
                X_adv = X_adv.detach() - self.alpha * torch.sign(grad)
            else:
                loss = self.criterion(logits, y)
                grad = torch.autograd.grad(loss, X_adv, retain_graph=False, create_graph=False)[0]
                X_adv = X_adv.detach() + self.alpha * torch.sign(grad)

            delta = torch.clamp(X_adv - X, min=-self.epsilon, max=self.epsilon)
            X_adv = X + delta

            if self.feasible:
                X_adv = self.projector.project_perturbation(X, X_adv)

        return X_adv.detach()


class AndroidExplanationGuidedAttack:
    """Attacks Android classifier by perturbing top features highlighted by XAI explainer."""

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
        self.projector = AndroidFeasibleProjector()

    def generate(
        self,
        X: torch.Tensor,
        feature_attributions: np.ndarray,
        manipulable_only: bool = True
    ) -> torch.Tensor:
        self.model.eval()
        X_adv = X.clone().detach().to(self.device)
        batch_size, num_features = X.shape

        if isinstance(feature_attributions, torch.Tensor):
            attr_np = feature_attributions.detach().cpu().numpy()
        else:
            attr_np = np.array(feature_attributions)

        for i in range(batch_size):
            sample_attr = attr_np[i]
            sorted_indices = np.argsort(-sample_attr)

            perturbed_count = 0
            for idx in sorted_indices:
                if manipulable_only and idx not in ANDROID_MANIPULABLE_INDICES:
                    continue

                if self.benign_reference is not None:
                    target_val = float(self.benign_reference[idx])
                    current_val = X_adv[i, idx].item()
                    step = (target_val - current_val) * self.perturbation_magnitude
                    X_adv[i, idx] += step
                else:
                    X_adv[i, idx] -= self.perturbation_magnitude

                perturbed_count += 1
                if perturbed_count >= self.top_k:
                    break

        X_adv = self.projector.project_perturbation(X.to(self.device), X_adv)
        return X_adv.detach()


class AndroidEvasionSimulator:
    """Simulates adversarial evasion attacks against Android malware classifiers."""

    def __init__(self, model: nn.Module, device: Optional[str] = None):
        self.model = model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def evaluate_attack(
        self,
        X_test: torch.Tensor,
        y_test: torch.Tensor,
        attack_fn: Any,
        attack_name: str = "Attack"
    ) -> Dict[str, float]:
        self.model.eval()
        X_test = X_test.to(self.device)
        y_test = y_test.to(self.device)

        with torch.no_grad():
            clean_logits = self.model(X_test)
            clean_preds = torch.argmax(clean_logits, dim=-1)
            clean_acc = (clean_preds == y_test).float().mean().item()

        X_adv = attack_fn(X_test, y_test)

        with torch.no_grad():
            adv_logits = self.model(X_adv)
            adv_preds = torch.argmax(adv_logits, dim=-1)
            adv_acc = (adv_preds == y_test).float().mean().item()

        # Evasion on malware samples (y == 1 in binary, or y != 4 in multi-class)
        # Assuming binary: 1 = Malware, 0 = Benign
        malware_mask = (y_test == 1)
        if malware_mask.sum() > 0:
            correct_malware = (clean_preds[malware_mask] == 1)
            if correct_malware.sum() > 0:
                evaded = (adv_preds[malware_mask][correct_malware] == 0).float()
                asr = evaded.mean().item()
            else:
                asr = 0.0
        else:
            asr = 0.0

        # Norms
        diff = (X_adv - X_test).cpu().numpy()
        l1 = float(np.mean(np.sum(np.abs(diff), axis=1)))
        l2 = float(np.mean(np.linalg.norm(diff, axis=1)))
        linf = float(np.mean(np.max(np.abs(diff), axis=1)))

        return {
            "attack_name": attack_name,
            "clean_accuracy": clean_acc,
            "adversarial_accuracy": adv_acc,
            "accuracy_drop": clean_acc - adv_acc,
            "attack_success_rate": asr,
            "l1_norm": l1,
            "l2_norm": l2,
            "linf_norm": linf,
            "total_samples": len(y_test)
        }
