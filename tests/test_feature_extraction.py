"""Unit Tests for Feature Extraction and Dataset Generation."""

import pytest
import numpy as np
from adv_xcmd.data.pe_feature_extractor import PEFeatureExtractor, FEATURE_NAMES, MANIPULABLE_FEATURE_INDICES
from adv_xcmd.data.dataset_generator import MalwareDatasetGenerator
from adv_xcmd.data.preprocessor import DataPreprocessor


def test_feature_extractor_from_bytes():
    extractor = PEFeatureExtractor()
    assert extractor.num_features == 55
    assert len(FEATURE_NAMES) == 55

    # Mock PE bytes
    dummy_bytes = b"MZ\x90\x00\x03\x00\x00\x00" + b".text\x00\x00\x00VirtualAlloc" * 20
    vec = extractor.extract_from_bytes(dummy_bytes)
    
    assert isinstance(vec, np.ndarray)
    assert vec.shape == (55,)
    assert vec[0] > 0 # file_size_kb


def test_dataset_generator():
    gen = MalwareDatasetGenerator(random_seed=42)
    X, y = gen.generate_dataset(n_samples=100, malware_ratio=0.5)
    
    assert X.shape == (100, 55)
    assert y.shape == (100,)
    assert np.sum(y == 1) == 50
    assert np.sum(y == 0) == 50


def test_preprocessor_scaling_and_split():
    gen = MalwareDatasetGenerator(random_seed=42)
    X, y = gen.generate_dataset(n_samples=200, malware_ratio=0.5)
    
    prep = DataPreprocessor()
    X_train, y_train, X_val, y_val, X_test, y_test = prep.split_data(X, y, test_size=0.2, val_size=0.1)
    
    assert len(X_train) == 140
    assert len(X_val) == 20
    assert len(X_test) == 40
    
    # Check normalized statistics (mean close to 0, std close to 1)
    train_mean = np.mean(X_train, axis=0)
    assert np.all(np.abs(train_mean) < 0.2)
