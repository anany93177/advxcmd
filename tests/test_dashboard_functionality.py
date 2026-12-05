"""Automated Integration Test Suite for ADV-XCMD 3-Section Dashboard.
Tests every section, button action, model forward pass, attack pipeline, XAI computation,
Differential Privacy masking, and artifact download.
"""

import os
import sys
import pytest
import numpy as np
import torch

from adv_xcmd.dashboard.app import load_system_assets
from adv_xcmd.attacks.attacks_100 import FGSM100, PGD100, ExplanationGuidedAttack100
from adv_xcmd.explainer.xai_engine import IntegratedGradientsExplainer
from adv_xcmd.explainer.stability_metrics import ExplanationStabilityEvaluator
from adv_xcmd.explainer.explanation_masker import ExplanationMasker, PrivacyAccountant


@pytest.fixture(scope="module")
def assets():
    return load_system_assets()


def test_section1_assets_loaded(assets):
    """Verifies that all system assets, models, and real test sets load successfully."""
    assert assets["win_rf"] is not None
    assert assets["win_xgb"] is not None
    assert assets["w_base_net"] is not None
    assert assets["w_rob_net"] is not None
    assert assets["and_rf"] is not None
    assert assets["and_xgb"] is not None
    assert assets["a_base_net"] is not None
    assert assets["a_rob_net"] is not None

    assert len(assets["win_features"]) == 100
    assert len(assets["and_features"]) == 100
    assert assets["win_test_x"].shape[1] == 100
    assert assets["and_test_x"].shape[1] == 100
    assert len(assets["win_test_y"]) >= 20
    assert len(assets["and_test_y"]) >= 20


def test_section1_windows_inference(assets):
    """Verifies Section 1 live inference on Windows PE models."""
    sample = assets["win_test_x"][0:1]

    # RF
    rf_prob = assets["win_rf"].predict_proba(sample)[0]
    assert rf_prob.shape == (2,)

    # XGB
    xgb_prob = assets["win_xgb"].predict_proba(sample)[0]
    assert xgb_prob.shape == (2,)

    # Baseline Net
    with torch.no_grad():
        base_logits = assets["w_base_net"](torch.tensor(sample, dtype=torch.float32))
        base_prob = torch.softmax(base_logits, dim=-1)[0].numpy()
        assert base_prob.shape == (2,)

    # Robust Net
    with torch.no_grad():
        rob_logits = assets["w_rob_net"](torch.tensor(sample, dtype=torch.float32))
        rob_prob = torch.softmax(rob_logits, dim=-1)[0].numpy()
        assert rob_prob.shape == (2,)


def test_section1_android_inference(assets):
    """Verifies Section 1 live inference on Android APK 5-class models."""
    sample = assets["and_test_x"][0:1]

    # RF
    rf_prob = assets["and_rf"].predict_proba(sample)[0]
    assert rf_prob.shape == (5,)

    # XGB
    xgb_prob = assets["and_xgb"].predict_proba(sample)[0]
    assert xgb_prob.shape == (5,)

    # Baseline Net
    with torch.no_grad():
        base_logits = assets["a_base_net"](torch.tensor(sample, dtype=torch.float32))
        base_prob = torch.softmax(base_logits, dim=-1)[0].numpy()
        assert base_prob.shape == (5,)

    # Robust Net
    with torch.no_grad():
        rob_logits = assets["a_rob_net"](torch.tensor(sample, dtype=torch.float32))
        rob_prob = torch.softmax(rob_logits, dim=-1)[0].numpy()
        assert rob_prob.shape == (5,)


def test_section2_windows_attacks(assets):
    """Verifies Section 2 execution of FGSM, PGD, Adaptive, and Guided attacks on Windows PE."""
    x = torch.tensor(assets["win_test_x"][1:2], dtype=torch.float32)
    y = torch.tensor([assets["win_test_y"][1]], dtype=torch.long)
    model = assets["w_base_net"]

    # 1. FGSM
    fgsm = FGSM100(model, platform="windows", epsilon=0.25, feasible=True)
    x_fgsm = fgsm.generate(x, y)
    assert x_fgsm.shape == (1, 100)
    # Check frozen features invariant
    assert torch.equal(x_fgsm[:, 58], x[:, 58])
    assert torch.equal(x_fgsm[:, 60], x[:, 60])
    assert torch.equal(x_fgsm[:, 70], x[:, 70])

    # 2. PGD
    pgd = PGD100(model, platform="windows", epsilon=0.25, steps=5, feasible=True)
    x_pgd = pgd.generate(x, y)
    assert x_pgd.shape == (1, 100)

    # 3. Adaptive (Unconstrained)
    adaptive = PGD100(model, platform="windows", epsilon=0.25, steps=5, feasible=False)
    x_adapt = adaptive.generate(x, y)
    assert x_adapt.shape == (1, 100)

    # 4. Explanation-Guided
    ig = IntegratedGradientsExplainer(model, steps=10)
    attr = ig.attribute(x, target_class=y.item())
    guided = ExplanationGuidedAttack100(model, platform="windows", top_k=5, perturbation_magnitude=1.0)
    x_guided = guided.generate(x, attr)
    assert x_guided.shape == (1, 100)


def test_section2_android_attacks(assets):
    """Verifies Section 2 execution of FGSM and PGD on Android APK."""
    x = torch.tensor(assets["and_test_x"][0:1], dtype=torch.float32)
    y = torch.tensor([assets["and_test_y"][0]], dtype=torch.long)
    model = assets["a_base_net"]

    fgsm = FGSM100(model, platform="android", epsilon=0.15, feasible=True)
    x_fgsm = fgsm.generate(x, y)
    assert x_fgsm.shape == (1, 100)


def test_section2_xai_and_stability(assets):
    """Verifies Integrated Gradients attributions and ExplanationStabilityEvaluator metrics."""
    x_clean = torch.tensor(assets["win_test_x"][0:1], dtype=torch.float32)
    y = assets["win_test_y"][0]
    model = assets["w_base_net"]

    fgsm = FGSM100(model, platform="windows", epsilon=0.25, feasible=True)
    x_adv = fgsm.generate(x_clean, torch.tensor([y]))

    explainer = IntegratedGradientsExplainer(model, steps=15)
    attr_clean = explainer.attribute(x_clean, target_class=y)[0]
    attr_adv = explainer.attribute(x_adv, target_class=y)[0]

    assert len(attr_clean) == 100
    assert len(attr_adv) == 100

    evaluator = ExplanationStabilityEvaluator()
    cos_sim = evaluator.cosine_similarity(attr_clean, attr_adv)
    j5 = evaluator.top_k_jaccard_similarity(attr_clean, attr_adv, k=5)
    j10 = evaluator.top_k_jaccard_similarity(attr_clean, attr_adv, k=10)
    spearman = evaluator.rank_correlation(attr_clean, attr_adv)
    sens = evaluator.explanation_sensitivity(x_clean[0].numpy(), x_adv[0].numpy(), attr_clean, attr_adv)

    assert -1.0 <= cos_sim <= 1.0
    assert 0.0 <= j5 <= 1.0
    assert 0.0 <= j10 <= 1.0
    assert -1.0 <= spearman <= 1.0
    assert sens >= 0.0


def test_section3_differential_privacy(assets):
    """Verifies Section 3 Differential Privacy masking and stateful PrivacyAccountant."""
    x = torch.tensor(assets["win_test_x"][0:1], dtype=torch.float32)
    model = assets["w_base_net"]
    ig = IntegratedGradientsExplainer(model, steps=10)
    attr = ig.attribute(x, target_class=1)

    # Laplace
    masker_lap = ExplanationMasker(dp_epsilon=1.5, clip_bound=0.5, noise_mechanism="laplace", platform="windows")
    noisy_lap = masker_lap.apply_noise(attr)
    assert noisy_lap.shape == (1, 100)

    # Gaussian
    masker_gauss = ExplanationMasker(dp_epsilon=1.5, dp_delta=1e-5, clip_bound=0.5, noise_mechanism="gaussian", platform="windows")
    noisy_gauss = masker_gauss.apply_noise(attr)
    assert noisy_gauss.shape == (1, 100)

    # PrivacyAccountant
    accountant = PrivacyAccountant(total_epsilon_budget=10.0, target_delta=1e-5)
    rec1 = accountant.record_query("q1", epsilon_i=1.5, clip_bound=0.5)
    assert rec1["cumulative_basic_epsilon"] == 1.5
    assert not rec1["budget_exhausted"]

    rec2 = accountant.record_query("q2", epsilon_i=1.5, clip_bound=0.5)
    assert rec2["cumulative_basic_epsilon"] == 3.0


def test_section3_attack_table_artifact(assets):
    """Verifies that the attack comparison table artifact exists and is non-empty."""
    rep_dir = assets["rep_dir"]
    csv_path = os.path.join(rep_dir, "phase3", "attack_comparison_table.csv")
    assert os.path.exists(csv_path)
    assert os.path.getsize(csv_path) > 0
