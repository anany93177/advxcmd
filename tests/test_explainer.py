"""Unit Tests for XAI Engine and Explanation Masking."""

import pytest
import torch
import numpy as np
from adv_xcmd.models.base_classifier import BaseXCMDNet
from adv_xcmd.explainer.xai_engine import IntegratedGradientsExplainer
from adv_xcmd.explainer.explanation_masker import ExplanationMasker
from adv_xcmd.explainer.stability_metrics import ExplanationStabilityEvaluator


def test_integrated_gradients():
    model = BaseXCMDNet(input_dim=55)
    explainer = IntegratedGradientsExplainer(model, steps=10, device="cpu")
    
    X = torch.randn(2, 55)
    attrs = explainer.attribute(X, target_class=1)
    
    assert isinstance(attrs, np.ndarray)
    assert attrs.shape == (2, 55)
    
    top_feats = explainer.get_top_features(attrs[0], top_k=5)
    assert len(top_feats) == 5
    assert isinstance(top_feats[0][0], str) # Feature name


def test_explanation_masker():
    masker = ExplanationMasker(dp_epsilon=2.0)
    raw_attr = np.random.randn(55)
    
    res = masker.get_protected_explanation(raw_attr, top_k=5)
    assert "top_protected_features" in res
    assert "semantic_domains" in res
    assert "protected_attributions" in res
    assert len(res["top_protected_features"]) == 5
    assert len(res["semantic_domains"]) == 6


def test_stability_metrics():
    evaluator = ExplanationStabilityEvaluator()
    attr_clean = np.array([1.0, 0.8, 0.6, 0.4, 0.2, 0.0])
    attr_adv = np.array([0.9, 0.7, 0.5, 0.3, 0.1, 0.0])
    
    jaccard = evaluator.top_k_jaccard_similarity(attr_clean, attr_adv, k=3)
    assert jaccard == 1.0 # Top 3 are preserved
    
    corr = evaluator.rank_correlation(attr_clean, attr_adv)
    assert corr > 0.95
