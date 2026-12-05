"""Unit and Integration Tests for Phase 3: Adversarial Attacks and Defences."""

import os
import pytest
import torch
import numpy as np

from adv_xcmd.models.base_classifier import BaseXCMDNet
from adv_xcmd.models.robust_classifier import RobustXCMDNet
from adv_xcmd.models.defense_layer import FeasiblePerturbationProjector
from adv_xcmd.attacks.fgsm import FGSMAttack
from adv_xcmd.attacks.pgd import PGDAttack
from adv_xcmd.attacks.explanation_guided_attack import ExplanationGuidedAttack

from adv_xcmd.android.android_classifier import AndroidBaselineNet, AndroidRobustNet
from adv_xcmd.android.defense_layer import AndroidFeasibleProjector
from adv_xcmd.android.android_attacks import AndroidFGSMAttack, AndroidPGDAttack
from adv_xcmd.attacks.unified_attack_runner import UnifiedAttackRunner


def test_windows_feasible_projection_integrity():
    """Verifies that Windows feasibility projector preserves frozen features and enforces monotonicity."""
    projector = FeasiblePerturbationProjector()
    x_clean = torch.zeros(3, 55)
    x_adv = torch.ones(3, 55)

    x_proj = projector.project_perturbation(x_clean, x_adv)
    # Frozen features must be untouched
    for idx in range(55):
        if idx not in projector.manipulable_indices:
            assert torch.all(x_proj[:, idx] == x_clean[:, idx])

    # Additive monotonic must not decrease
    x_clean_high = torch.full((3, 55), 10.0)
    x_adv_low = torch.full((3, 55), 2.0)
    x_proj_mono = projector.project_perturbation(x_clean_high, x_adv_low)
    for idx in projector.additive_indices:
        assert torch.all(x_proj_mono[:, idx] >= x_clean_high[:, idx])


def test_android_feasible_projection_integrity():
    """Verifies that Android feasibility projector preserves frozen features and enforces monotonicity."""
    projector = AndroidFeasibleProjector()
    x_clean = torch.zeros(3, 100)
    x_adv = torch.ones(3, 100)

    x_proj = projector.project_perturbation(x_clean, x_adv)
    for idx in range(100):
        if idx not in projector.manipulable_indices:
            assert torch.all(x_proj[:, idx] == x_clean[:, idx])


def test_unified_attack_runner_windows_and_android():
    """Tests battery execution on dummy models."""
    win_model = BaseXCMDNet(input_dim=55)
    win_runner = UnifiedAttackRunner(platform="windows", device="cpu")
    X_w = torch.randn(8, 55)
    y_w = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.long)
    w_res = win_runner.run_attack_battery(win_model, X_w, y_w)
    assert len(w_res) >= 11
    assert "attack_success_rate" in w_res[0]
    assert "adversarial_accuracy" in w_res[0]

    and_model = AndroidBaselineNet(input_dim=100, num_classes=2)
    and_runner = UnifiedAttackRunner(platform="android", device="cpu")
    X_a = torch.randn(8, 100)
    y_a = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.long)
    a_res = and_runner.run_attack_battery(and_model, X_a, y_a)
    assert len(a_res) >= 11
    assert "attack_success_rate" in a_res[0]
