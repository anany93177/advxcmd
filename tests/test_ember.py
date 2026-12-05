"""Unit Tests for EMBER 2018 Ingestion and Traditional ML Baselines."""

import pytest
import numpy as np

from adv_xcmd.data.ember_loader import EMBERDatasetLoader
from adv_xcmd.models.traditional_baselines import TraditionalMLBaselines


def test_ember_dataset_loader():
    loader = EMBERDatasetLoader()
    X, y, meta = loader.load_or_generate_ember_dataset(n_samples=200, random_seed=42)

    assert X.shape == (200, 55)
    assert y.shape == (200,)
    assert set(np.unique(y)).issubset({0, 1})
    assert meta["samples_total"] == 200
    assert meta["features_dimension"] == 55


def test_traditional_baselines():
    baselines = TraditionalMLBaselines(platform="windows", random_state=42)
    X_train = np.random.randn(100, 55).astype(np.float32)
    y_train = np.random.binomial(1, 0.5, 100)
    X_test = np.random.randn(30, 55).astype(np.float32)
    y_test = np.random.binomial(1, 0.5, 30)

    baselines.fit(X_train, y_train)
    results = baselines.evaluate_all(X_test, y_test)

    assert "random_forest" in results
    assert "accuracy" in results["random_forest"]
    assert results["random_forest"]["accuracy"] >= 0.0
