"""Unit Tests for Stateful Privacy Accountant."""

import pytest
from adv_xcmd.explainer.explanation_masker import PrivacyAccountant, ExplanationMasker
import numpy as np


def test_privacy_accountant_basic_and_advanced_composition():
    accountant = PrivacyAccountant(total_epsilon_budget=5.0, target_delta=1e-5)

    # First query
    res1 = accountant.record_query("q1", epsilon_i=1.0, clip_bound=0.50)
    assert res1["query_number"] == 1
    assert res1["cumulative_basic_epsilon"] == 1.0
    assert not res1["budget_exhausted"]

    # Second query
    res2 = accountant.record_query("q2", epsilon_i=1.0, clip_bound=0.50)
    assert res2["query_number"] == 2
    assert res2["cumulative_basic_epsilon"] == 2.0
    assert res2["advanced_composed_epsilon"] > 0.0

    # Exhaust budget
    for i in range(3, 7):
        res = accountant.record_query(f"q{i}", epsilon_i=1.0, clip_bound=0.50)
    assert res["budget_exhausted"]
    assert res["remaining_basic_budget"] == 0.0


def test_explanation_masker_android_and_windows():
    masker_win = ExplanationMasker(dp_epsilon=2.0, clip_bound=0.50, platform="windows")
    attr_win = np.random.randn(55)
    res_win = masker_win.get_protected_explanation(attr_win, top_k=5)
    assert len(res_win["top_protected_features"]) == 5
    assert res_win["platform"] == "windows"

    masker_and = ExplanationMasker(dp_epsilon=2.0, clip_bound=0.50, platform="android")
    attr_and = np.random.randn(100)
    res_and = masker_and.get_protected_explanation(attr_and, top_k=5)
    assert len(res_and["top_protected_features"]) == 5
    assert res_and["platform"] == "android"
