"""Phase 2 Training Script: Real 100-Feature Baseline and Robust Model Training.
Trains and verifies:
1. Windows PE (100 features from EMBER 2018): RF, XGB, Stacking, Deep Baseline, Deep Robust
2. Android APK (100 features from CICMalDroid 2020, 5-class): RF, XGB, Stacking, Deep Baseline, Deep Robust
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from adv_xcmd.models.unified_trainer import PlatformModelManager


def main():
    manager = PlatformModelManager(output_dir="adv_xcmd/reports")

    # 1. Windows PE Models on real EMBER data
    win_summary = manager.train_windows_models(
        max_train_samples=12000,
        max_test_samples=3000,
        epochs=5,
        random_seed=42
    )
    print("\n[+] Windows 100-Feature Real Training Complete:")
    for m_name, m_val in win_summary["models"].items():
        print(f"    - {m_name}: Acc={m_val['accuracy']*100:.2f}%, F1={m_val['f1_score']:.4f}, AUC={m_val['roc_auc']:.4f}")

    # 2. Android APK Models on real CICMalDroid data (5-class)
    and_summary = manager.train_android_models(
        max_train_samples=10000,
        max_test_samples=2320,
        epochs=5,
        random_seed=42
    )
    print("\n[+] Android 100-Feature Real Training Complete:")
    for m_name, m_val in and_summary["models"].items():
        print(f"    - {m_name}: Acc={m_val['accuracy']*100:.2f}%, F1={m_val['f1_score']:.4f}, AUC={m_val['roc_auc']:.4f}")

    print("\n[+] All baseline and robust models successfully trained on real datasets!")


if __name__ == "__main__":
    main()
