"""Unit and Integration Tests for Phase 2: Baseline and Robust Model Training."""

import os
import pytest
import torch
import numpy as np

from adv_xcmd.data.pe_feature_extractor import (
    FEATURE_NAMES, MANIPULABLE_FEATURE_INDICES, ADDITIVE_FEATURE_INDICES, FROZEN_FEATURE_INDICES
)
from adv_xcmd.android.android_feature_extractor import (
    ANDROID_FEATURE_NAMES, ANDROID_MANIPULABLE_INDICES, ANDROID_ADDITIVE_INDICES, ANDROID_FROZEN_INDICES
)
from adv_xcmd.models.unified_trainer import PlatformModelManager


def test_windows_feature_partition_consistency():
    """Verifies that Windows 55-feature partition is mathematically consistent."""
    assert len(FEATURE_NAMES) == 55
    assert len(MANIPULABLE_FEATURE_INDICES) == 34
    assert len(FROZEN_FEATURE_INDICES) == 21
    # Mutually exclusive
    assert len(set(MANIPULABLE_FEATURE_INDICES).intersection(set(FROZEN_FEATURE_INDICES))) == 0
    # Collectively exhaustive
    assert len(set(MANIPULABLE_FEATURE_INDICES).union(set(FROZEN_FEATURE_INDICES))) == 55
    # Additive monotonic is a subset of manipulable
    assert set(ADDITIVE_FEATURE_INDICES).issubset(set(MANIPULABLE_FEATURE_INDICES))
    assert len(ADDITIVE_FEATURE_INDICES) == 9


def test_android_feature_partition_consistency():
    """Verifies that Android 100-feature partition is mathematically consistent."""
    assert len(ANDROID_FEATURE_NAMES) == 100
    assert len(ANDROID_MANIPULABLE_INDICES) == 27
    assert len(ANDROID_FROZEN_INDICES) == 73
    # Mutually exclusive
    assert len(set(ANDROID_MANIPULABLE_INDICES).intersection(set(ANDROID_FROZEN_INDICES))) == 0
    # Collectively exhaustive
    assert len(set(ANDROID_MANIPULABLE_INDICES).union(set(ANDROID_FROZEN_INDICES))) == 100
    # Additive is a subset of manipulable + count metrics
    assert len(ANDROID_ADDITIVE_INDICES) == 24


def test_platform_model_manager_training_and_restoration(tmp_path):
    """Verifies end-to-end training, saving, and checkpoint loading for both platforms."""
    out_dir = str(tmp_path / "test_reports")
    manager = PlatformModelManager(output_dir=out_dir)

    # 1. Quick training on small sample
    win_summary = manager.train_windows_models(n_samples=120, epochs=1, random_seed=42)
    assert "models" in win_summary
    assert "deep_baseline" in win_summary["models"]
    assert "deep_robust" in win_summary["models"]
    assert win_summary["models"]["deep_baseline"]["accuracy"] >= 0.0

    and_summary = manager.train_android_models(n_samples=120, epochs=1, random_seed=42)
    assert "models" in and_summary
    assert "deep_baseline" in and_summary["models"]
    assert "deep_robust" in and_summary["models"]
    assert and_summary["models"]["deep_baseline"]["accuracy"] >= 0.0

    # 2. Checkpoint restoration
    win_verif = manager.load_and_verify_models("windows")
    assert win_verif["baseline_restored"] is True
    assert win_verif["robust_restored"] is True
    assert win_verif["baseline_out_shape"] == [4, 2]

    and_verif = manager.load_and_verify_models("android")
    assert and_verif["baseline_restored"] is True
    assert and_verif["robust_restored"] is True
    assert and_verif["baseline_out_shape"] in ([4, 5], [4, 2])
