"""Unit Tests for Adversarial Attacks (FGSM, PGD, Explanation-Guided)."""

import pytest
import torch
import numpy as np
from adv_xcmd.models.base_classifier import BaseXCMDNet
from adv_xcmd.attacks.fgsm import FGSMAttack
from adv_xcmd.attacks.pgd import PGDAttack
from adv_xcmd.attacks.explanation_guided_attack import ExplanationGuidedAttack


def test_fgsm_generation():
    model = BaseXCMDNet(input_dim=55)
    attacker = FGSMAttack(model, epsilon=0.15, device="cpu")
    
    X = torch.randn(4, 55)
    y = torch.tensor([1, 1, 0, 0], dtype=torch.long)
    
    X_adv = attacker.generate(X, y)
    assert X_adv.shape == X.shape
    
    # Delta should not exceed epsilon (for manipulable features)
    delta = (X_adv - X).abs()
    assert torch.all(delta <= 0.15 + 1e-5)


def test_pgd_generation():
    model = BaseXCMDNet(input_dim=55)
    attacker = PGDAttack(model, epsilon=0.10, alpha=0.02, steps=5, device="cpu")
    
    X = torch.randn(4, 55)
    y = torch.tensor([1, 1, 0, 0], dtype=torch.long)
    
    X_adv = attacker.generate(X, y)
    assert X_adv.shape == X.shape
    
    delta = (X_adv - X).abs()
    assert torch.all(delta <= 0.10 + 1e-5)


def test_explanation_guided_attack():
    model = BaseXCMDNet(input_dim=55)
    attacker = ExplanationGuidedAttack(model, top_k=5, perturbation_magnitude=0.3, device="cpu")
    
    X = torch.randn(2, 55)
    mock_attributions = np.random.randn(2, 55)
    
    X_adv = attacker.generate(X, mock_attributions)
    assert X_adv.shape == X.shape
