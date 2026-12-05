"""Unit Tests for Baseline and Robust Classifier Models."""

import pytest
import torch
from adv_xcmd.models.base_classifier import BaseXCMDNet
from adv_xcmd.models.robust_classifier import RobustXCMDNet
from adv_xcmd.models.defense_layer import FeasiblePerturbationProjector, FeatureSanitizationLayer


def test_base_model_forward():
    model = BaseXCMDNet(input_dim=55)
    dummy_input = torch.randn(8, 55)
    
    logits = model(dummy_input)
    assert logits.shape == (8, 2)
    
    probs = model.predict_proba(dummy_input)
    assert probs.shape == (8, 2)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(8), atol=1e-5)
    
    preds = model.predict(dummy_input)
    assert preds.shape == (8,)


def test_robust_model_forward_and_defense():
    model = RobustXCMDNet(input_dim=55, smoothing_sigma=0.05)
    dummy_input = torch.randn(8, 55)
    
    logits = model(dummy_input, apply_defense=True)
    assert logits.shape == (8, 2)
    
    # Check predictions
    preds = model.predict(dummy_input)
    assert preds.shape == (8,)


def test_feasible_projector():
    projector = FeasiblePerturbationProjector()
    x_clean = torch.zeros(2, 55)
    x_adv = torch.ones(2, 55)
    
    x_proj = projector.project_perturbation(x_clean, x_adv)
    
    # Non-manipulable indices must equal clean
    for i in range(55):
        if i not in projector.manipulable_indices:
            assert torch.all(x_proj[:, i] == x_clean[:, i])
