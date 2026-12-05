"""Section 1 Original XC-MD Training & Verification Script.

Trains and verifies on full real XC-MD datasets:
1. Windows PE (EMBER 2018 - 48,000 train / 12,000 test, 100 features):
   - Random Forest + XGBoost + 1D-CNN -> LogisticRegression Stacking
2. Android APK (CICMalDroid 2020 - 15,615 train / 2,320 test, 100 features, 5 classes):
   - Random Forest + XGBoost + LightGBM -> LogisticRegression Stacking
3. XAI Artifacts:
   - TreeSHAP global attributions (XGBoost Windows, LightGBM Android)
   - Stratified LIME background data + live SHAP & LIME smoke verification
"""

import os
import sys
import numpy as np
import joblib
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from adv_xcmd.models.unified_trainer import PlatformModelManager
from adv_xcmd.models.xcmd_100_net import Windows100CNN
from adv_xcmd.explainer.xai_engine import TreeSHAPExplainer, LIMETabularExplainerWrapper


def main():
    manager = PlatformModelManager(output_dir="adv_xcmd/reports")
    summary = manager.train_xcmd_section1(cnn_epochs=10, shap_sample_count=500, lime_bg_count=1000, random_seed=42)

    print("\n" + "=" * 75)
    print("SECTION 1 ORIGINAL XC-MD VERIFICATION SUMMARY")
    print("=" * 75)
    for plat in ["windows", "android"]:
        p_info = summary[plat]
        print(f"\n[{plat.upper()}] {p_info['dataset']} (Train={p_info['train_samples']}, Test={p_info['test_samples']})")
        for m_name, m_val in p_info["models"].items():
            print(
                f"  - {m_name:<20}: Acc={m_val['accuracy']*100:.2f}%, "
                f"F1={m_val['f1_score']:.4f}, AUC={m_val['roc_auc']:.4f}"
            )

    # Smoke-verify SHAP + LIME end-to-end on real test samples
    print("\n[XAI VERIFICATION] Testing TreeSHAP + LIME on real samples...")
    _, _, X_te_w, y_te_w, meta_w = manager.data_loader.load_windows_100_data(load_train=False, max_test_samples=10)
    _, _, X_te_a, y_te_a, meta_a = manager.data_loader.load_android_100_data(load_train=False, max_test_samples=10)

    win_rf = joblib.load(summary["windows"]["checkpoints"]["rf"])
    win_xgb = joblib.load(summary["windows"]["checkpoints"]["xgb"])
    win_sc = joblib.load(summary["windows"]["checkpoints"]["cnn_scaler"])
    win_meta = joblib.load(summary["windows"]["checkpoints"]["meta_lr"])
    win_cnn = Windows100CNN()
    win_cnn.load_state_dict(torch.load(summary["windows"]["checkpoints"]["cnn_1d"], map_location="cpu"))
    win_cnn.eval()
    win_bg = np.load(summary["windows"]["checkpoints"]["lime_bg"])

    def win_stack_proba(X_in: np.ndarray) -> np.ndarray:
        rf_p = win_rf.predict_proba(X_in)[:, 1]
        xgb_p = win_xgb.predict_proba(X_in)[:, 1]
        with torch.no_grad():
            x_sc = win_sc.transform(X_in)
            cnn_p = torch.softmax(win_cnn(torch.tensor(x_sc, dtype=torch.float32)), dim=-1)[:, 1].numpy()
        return win_meta.predict_proba(np.column_stack([rf_p, xgb_p, cnn_p]))

    w_shap = TreeSHAPExplainer(win_xgb, meta_w["feature_names"]).explain_instance(X_te_w[0], target_class=int(y_te_w[0]), num_classes=2)
    w_lime = LIMETabularExplainerWrapper(win_bg, meta_w["feature_names"], ["Benign", "Malware"]).explain_instance(
        X_te_w[0], win_stack_proba, target_class=int(np.argmax(win_stack_proba(X_te_w[0:1])[0])), num_features=10
    )
    print(f"  - Windows SHAP shape: {w_shap.shape}, LIME top rules: {len(w_lime['rules'])}")

    and_rf = joblib.load(summary["android"]["checkpoints"]["rf"])
    and_xgb = joblib.load(summary["android"]["checkpoints"]["xgb"])
    and_lgbm = joblib.load(summary["android"]["checkpoints"]["lgbm"])
    and_meta = joblib.load(summary["android"]["checkpoints"]["meta_lr"])
    and_bg = np.load(summary["android"]["checkpoints"]["lime_bg"])

    def and_stack_proba(X_in: np.ndarray) -> np.ndarray:
        meta_x = np.hstack([and_rf.predict_proba(X_in), and_xgb.predict_proba(X_in), and_lgbm.predict_proba(X_in)])
        return and_meta.predict_proba(meta_x)

    a_pred = int(np.argmax(and_stack_proba(X_te_a[0:1])[0]))
    a_shap = TreeSHAPExplainer(and_lgbm, meta_a["feature_names"]).explain_instance(X_te_a[0], target_class=a_pred, num_classes=5)
    a_lime = LIMETabularExplainerWrapper(
        and_bg, meta_a["feature_names"], ["Adware", "Banking", "SMS", "Riskware", "Benign"]
    ).explain_instance(X_te_a[0], and_stack_proba, target_class=a_pred, num_features=10)
    print(f"  - Android SHAP shape: {a_shap.shape}, LIME top rules: {len(a_lime['rules'])}")
    print("\n[+] Section 1 training & verification finished successfully!")


if __name__ == "__main__":
    main()
