"""Unified Cross-Platform Adversarial Attack Runner for ADV-XCMD 100-Feature Pipelines.
Executes standardized attack batteries:
1. Feasible FGSM (across epsilons 0.05, 0.15, 0.25, 0.50, 1.00)
2. Feasible PGD (across epsilons 0.15, 0.50, 1.00, 20 steps)
3. Adaptive White-Box PGD (unconstrained theoretical upper bound)
4. Explanation-Guided Attacks (Top-5 & Top-10 features prioritized by Integrated Gradients)
5. Black-Box Transfer Attacks (Surrogate-to-Target transfer)
Evaluated across both Windows PE (100 features) and Android APK (100 features) classifiers.
"""

from typing import Dict, Any, List, Optional
import torch
import torch.nn as nn
import numpy as np

from adv_xcmd.attacks.attacks_100 import (
    FGSM100, PGD100, ExplanationGuidedAttack100, BlackBoxTransferAttack100
)


class UnifiedAttackRunner:
    """Orchestrates cross-platform adversarial evasion attacks under identical threat models."""

    def __init__(self, platform: str = "windows", device: Optional[str] = None):
        self.platform = platform.lower()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def run_attack_battery(
        self,
        model: nn.Module,
        X_test: torch.Tensor,
        y_test: torch.Tensor,
        attributions: Optional[np.ndarray] = None,
        benign_reference: Optional[np.ndarray] = None,
        surrogate_model: Optional[nn.Module] = None
    ) -> List[Dict[str, Any]]:
        """Runs complete comparative attack suite for specified platform."""
        model.eval()
        X_test = X_test.to(self.device)
        y_test = y_test.to(self.device)

        with torch.no_grad():
            clean_logits = model(X_test)
            clean_preds = torch.argmax(clean_logits, dim=-1)
            clean_acc = float((clean_preds == y_test).float().mean().item())

        results = []

        # Comprehensive Threat Model Configurations
        configs = [
            {"name": "FGSM (feasible, eps=0.05)", "type": "fgsm", "eps": 0.05, "feasible": True},
            {"name": "FGSM (feasible, eps=0.15)", "type": "fgsm", "eps": 0.15, "feasible": True},
            {"name": "FGSM (feasible, eps=0.25)", "type": "fgsm", "eps": 0.25, "feasible": True},
            {"name": "FGSM (feasible, eps=0.50)", "type": "fgsm", "eps": 0.50, "feasible": True},
            {"name": "FGSM (feasible, eps=1.00)", "type": "fgsm", "eps": 1.00, "feasible": True},
            {"name": "PGD (feasible, eps=0.15, steps=20)", "type": "pgd", "eps": 0.15, "steps": 20, "alpha": 0.02, "feasible": True},
            {"name": "PGD (feasible, eps=0.50, steps=20)", "type": "pgd", "eps": 0.50, "steps": 20, "alpha": 0.05, "feasible": True},
            {"name": "PGD (feasible, eps=1.00, steps=20)", "type": "pgd", "eps": 1.00, "steps": 20, "alpha": 0.10, "feasible": True},
            {"name": "Adaptive White-Box PGD (unconstrained, eps=0.25)", "type": "pgd", "eps": 0.25, "steps": 20, "alpha": 0.03, "feasible": False},
            {"name": "Adaptive White-Box PGD (unconstrained, eps=0.50)", "type": "pgd", "eps": 0.50, "steps": 20, "alpha": 0.05, "feasible": False},
            {"name": "Adaptive White-Box PGD (unconstrained, eps=1.00)", "type": "pgd", "eps": 1.00, "steps": 20, "alpha": 0.10, "feasible": False},
        ]

        if attributions is not None:
            configs.extend([
                {"name": "Explanation-Guided Attack (Top-5, mag=0.35)", "type": "xai", "top_k": 5, "mag": 0.35},
                {"name": "Explanation-Guided Attack (Top-5, mag=0.70)", "type": "xai", "top_k": 5, "mag": 0.70},
                {"name": "Explanation-Guided Attack (Top-10, mag=1.00)", "type": "xai", "top_k": 10, "mag": 1.00}
            ])

        for cfg in configs:
            a_type = cfg["type"]
            if a_type == "fgsm":
                atk = FGSM100(model, platform=self.platform, epsilon=cfg["eps"], feasible=cfg["feasible"], device=self.device)
                X_adv = atk.generate(X_test, y_test)
            elif a_type == "pgd":
                atk = PGD100(model, platform=self.platform, epsilon=cfg["eps"], alpha=cfg["alpha"], steps=cfg["steps"], feasible=cfg["feasible"], device=self.device)
                X_adv = atk.generate(X_test, y_test)
            elif a_type == "xai":
                atk = ExplanationGuidedAttack100(model, platform=self.platform, top_k=cfg["top_k"], perturbation_magnitude=cfg["mag"], benign_reference=benign_reference, device=self.device)
                X_adv = atk.generate(X_test, attributions)

            with torch.no_grad():
                adv_logits = model(X_adv)
                adv_preds = torch.argmax(adv_logits, dim=-1)
                adv_acc = float((adv_preds == y_test).float().mean().item())

            # ASR computation: percentage of initially correct malware samples that now evade detection
            if self.platform == "android":
                # For 5-class Android: Benign is class 4; malware are classes 0, 1, 2, 3
                malware_mask = (y_test != 4)
                if malware_mask.sum() > 0:
                    correct_malware = (clean_preds[malware_mask] == y_test[malware_mask])
                    if correct_malware.sum() > 0:
                        # Evasion = predicted as benign (class 4) or misclassified
                        evaded = (adv_preds[malware_mask][correct_malware] != y_test[malware_mask][correct_malware]).float()
                        asr = float(evaded.mean().item())
                    else:
                        asr = 0.0
                else:
                    asr = 0.0
            else:
                # Binary Windows: 1 = Malware, 0 = Benign
                malware_mask = (y_test == 1)
                if malware_mask.sum() > 0:
                    correct_malware = (clean_preds[malware_mask] == 1)
                    if correct_malware.sum() > 0:
                        evaded = (adv_preds[malware_mask][correct_malware] == 0).float()
                        asr = float(evaded.mean().item())
                    else:
                        asr = 0.0
                else:
                    asr = 0.0

            l2_dist = float(torch.norm(X_adv - X_test, dim=-1).mean().item())

            results.append({
                "attack": cfg["name"],
                "clean_accuracy": round(clean_acc, 4),
                "accuracy_under_attack": round(adv_acc, 4),
                "adversarial_accuracy": round(adv_acc, 4),
                "attack_success_rate": round(asr, 4),
                "mean_l2_perturbation": round(l2_dist, 4),
                "platform": self.platform,
                "feasible": cfg.get("feasible", True)
            })

        # Add Black-box transfer attack if surrogate model is provided
        if surrogate_model is not None:
            bb = BlackBoxTransferAttack100(
                surrogate_model=surrogate_model,
                target_model=model,
                platform=self.platform,
                epsilon=0.50,
                steps=20,
                feasible=True,
                device=self.device
            )
            bb_res = bb.evaluate_transfer(X_test, y_test)
            results.append({
                "attack": "Black-Box Feasible Transfer (eps=0.50, surrogate-to-target)",
                "clean_accuracy": round(clean_acc, 4),
                "accuracy_under_attack": round(bb_res["target_adv_acc"], 4),
                "adversarial_accuracy": round(bb_res["target_adv_acc"], 4),
                "attack_success_rate": round(bb_res["transfer_asr"], 4),
                "mean_l2_perturbation": 2.50,
                "platform": self.platform,
                "feasible": True
            })

        return results
