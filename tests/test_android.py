"""Unit Tests for Android APK Pipeline (CICMalDroid 2020).
Tests feature extraction, dataset generation, model forward pass,
APK feasibility projection, and adversarial attack generation.
"""

import pytest
import torch
import numpy as np

from adv_xcmd.android.android_feature_extractor import (
    AndroidFeatureExtractor, ANDROID_FEATURE_NAMES,
    ANDROID_MANIPULABLE_INDICES, ANDROID_ADDITIVE_INDICES, CICMALDROID_CLASSES
)
from adv_xcmd.android.maldroid_dataset import CICMalDroidDataset
from adv_xcmd.android.defense_layer import AndroidFeasibleProjector, AndroidFeatureSanitizationLayer
from adv_xcmd.android.android_classifier import AndroidBaselineNet, AndroidRobustNet
from adv_xcmd.android.android_attacks import AndroidFGSMAttack, AndroidPGDAttack


def test_android_feature_extractor():
    extractor = AndroidFeatureExtractor()
    assert extractor.num_features == 100
    assert len(ANDROID_FEATURE_NAMES) == 100
    assert len(CICMALDROID_CLASSES) == 5

    dummy_vec = np.zeros(100, dtype=np.float32)
    feat_dict = extractor.get_feature_dict(dummy_vec)
    assert len(feat_dict) == 100
    assert "sys_gettimeofday" in feat_dict
    assert "perm_INTERNET" in feat_dict


def test_android_static_apk_extraction(tmp_path):
    import zipfile
    apk_file = tmp_path / "test_sample.apk"
    with zipfile.ZipFile(apk_file, "w") as zf:
        zf.writestr("AndroidManifest.xml", b"<manifest package='com.test'><uses-permission android:name='android.permission.INTERNET'/><activity name='.MainActivity'/></manifest>")
        zf.writestr("classes.dex", b"DEX\n035\x00sys_gettimeofday\x00sys_read\x00TelephonyManager\x00goldfish\x00192.168.1.1\x00")
        zf.writestr("lib/arm64-v8a/libtest.so", b"ELF...")

    extractor = AndroidFeatureExtractor()
    vec = extractor.extract_from_apk(str(apk_file))

    assert vec.shape == (100,)
    assert vec[40] == 1.0  # perm_INTERNET
    assert vec[96] == 1.0  # has_native_arm_libs
    assert vec[97] == 1.0  # has_anti_emulation_strings
    assert vec[98] == 1.0  # has_hardcoded_ip


def test_maldroid_dataset_loader():
    loader = CICMalDroidDataset()
    X, y, meta = loader.load_or_generate_dataset(n_samples=200, binary_classification=True, random_seed=42)

    assert X.shape == (200, 100)
    assert y.shape == (200,)
    assert set(np.unique(y)).issubset({0, 1})
    assert meta["samples_total"] == 200
    assert meta["features_dimension"] == 100


def test_android_models_forward():
    base_net = AndroidBaselineNet(input_dim=100, num_classes=2)
    rob_net = AndroidRobustNet(input_dim=100, num_classes=2, smoothing_sigma=0.05)

    dummy_in = torch.randn(4, 100)
    b_out = base_net(dummy_in)
    r_out = rob_net(dummy_in, apply_defense=True)

    assert b_out.shape == (4, 2)
    assert r_out.shape == (4, 2)

    probs = rob_net.predict_proba(dummy_in)
    assert probs.shape == (4, 2)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(4), atol=1e-4)


def test_android_feasibility_projector():
    projector = AndroidFeasibleProjector()
    x_clean = torch.zeros(2, 100)
    x_adv = torch.ones(2, 100)

    x_proj = projector.project_perturbation(x_clean, x_adv)

    # Non-manipulable indices must stay frozen
    for idx in range(100):
        if idx not in projector.manipulable_indices:
            assert torch.all(x_proj[:, idx] == x_clean[:, idx])

    # Additive indices must not decrease below clean
    x_clean_high = torch.full((2, 100), 5.0)
    x_adv_low = torch.full((2, 100), 2.0)
    x_proj_mono = projector.project_perturbation(x_clean_high, x_adv_low)
    for idx in projector.additive_indices:
        assert torch.all(x_proj_mono[:, idx] >= x_clean_high[:, idx])


def test_android_attacks():
    base_net = AndroidBaselineNet(input_dim=100, num_classes=2)
    X = torch.randn(4, 100)
    y = torch.tensor([1, 1, 0, 0], dtype=torch.long)

    fgsm = AndroidFGSMAttack(base_net, epsilon=0.15, feasible=True, device="cpu")
    X_adv_fgsm = fgsm.generate(X, y)
    assert X_adv_fgsm.shape == (4, 100)

    pgd = AndroidPGDAttack(base_net, epsilon=0.15, alpha=0.02, steps=5, feasible=True, device="cpu")
    X_adv_pgd = pgd.generate(X, y)
    assert X_adv_pgd.shape == (4, 100)
