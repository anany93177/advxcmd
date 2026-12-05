"""Evasion Simulator for Adversarial Malware Analysis.
Runs comprehensive evasion benchmarks across multiple attack algorithms
and computes empirical evasion metrics (ASR, Accuracy Under Attack).
"""

from typing import Dict, Any, List, Optional
import torch
import torch.nn as nn
import numpy as np
from adv_xcmd.attacks.fgsm import FGSMAttack
from adv_xcmd.attacks.pgd import PGDAttack
from adv_xcmd.attacks.explanation_guided_attack import ExplanationGuidedAttack


class EvasionSimulator:
    """Simulates adversarial attacks and quantifies vulnerability of target models."""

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
        """Evaluates model performance under an adversarial attack generator."""
        self.model.eval()
        X_test = X_test.to(self.device)
        y_test = y_test.to(self.device)
        
        # 1. Clean evaluation
        with torch.no_grad():
            clean_logits = self.model(X_test)
            clean_preds = torch.argmax(clean_logits, dim=-1)
            clean_acc = (clean_preds == y_test).float().mean().item()
            
        # 2. Adversarial sample generation
        X_adv = attack_fn(X_test, y_test)
        
        # 3. Adversarial evaluation
        with torch.no_grad():
            adv_logits = self.model(X_adv)
            adv_preds = torch.argmax(adv_logits, dim=-1)
            adv_acc = (adv_preds == y_test).float().mean().item()

        # 4. Attack Success Rate (ASR) on malware samples (y=1)
        malware_mask = (y_test == 1)
        if malware_mask.sum() > 0:
            # Malware originally detected correctly
            correctly_detected_malware = (clean_preds[malware_mask] == 1)
            if correctly_detected_malware.sum() > 0:
                # Evasion occurs when adv_preds is 0 (Benign)
                evaded = (adv_preds[malware_mask][correctly_detected_malware] == 0).float()
                asr = evaded.mean().item()
            else:
                asr = 0.0
        else:
            asr = 0.0

        return {
            "attack_name": attack_name,
            "clean_accuracy": clean_acc,
            "adversarial_accuracy": adv_acc,
            "accuracy_drop": clean_acc - adv_acc,
            "attack_success_rate": asr,
            "total_samples": len(y_test)
        }

    def run_full_suite(
        self,
        X_test: torch.Tensor,
        y_test: torch.Tensor,
        attributions: Optional[np.ndarray] = None,
        benign_reference: Optional[np.ndarray] = None,
        epsilons: List[float] = [0.05, 0.15, 0.25]
    ) -> List[Dict[str, float]]:
        """Runs a complete battery of FGSM, PGD, and Explanation-Guided attacks."""
        results = []
        
        # FGSM attacks across epsilons
        for eps in epsilons:
            fgsm = FGSMAttack(self.model, epsilon=eps, device=self.device)
            res = self.evaluate_attack(X_test, y_test, fgsm.generate, f"FGSM (eps={eps})")
            results.append(res)
            
        # PGD Feasible attack
        pgd_feas = PGDAttack(self.model, epsilon=0.15, alpha=0.02, steps=15, feasible=True, device=self.device)
        res_pgd = self.evaluate_attack(X_test, y_test, pgd_feas.generate, "PGD (eps=0.15, steps=15)")
        results.append(res_pgd)

        # Adaptive Unconstrained PGD attack (White-Box Worst-Case Upper Bound)
        pgd_unconstrained = PGDAttack(self.model, epsilon=0.15, alpha=0.02, steps=15, feasible=False, device=self.device)
        res_adaptive = self.evaluate_attack(X_test, y_test, pgd_unconstrained.generate, "Adaptive Unconstrained PGD (eps=0.15)")
        results.append(res_adaptive)
        
        # Explanation-Guided attack if attributions provided
        if attributions is not None:
            xai_attack = ExplanationGuidedAttack(
                self.model, top_k=5, perturbation_magnitude=0.40,
                benign_reference=benign_reference, device=self.device
            )
            def xai_gen(x, y):
                return xai_attack.generate(x, attributions)
            res_xai = self.evaluate_attack(X_test, y_test, xai_gen, "Explanation-Guided Evasion (Top-5)")
            results.append(res_xai)
            
        return results
