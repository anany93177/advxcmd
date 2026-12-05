"""Master Real-Data Experimental Pipeline for ADV-XCMD.
Integrates verified preprocessed datasets from XC-MD:
- Windows EMBER 2018 (60,000 samples, 100 features)
- Android CICMalDroid 2020 (17,935 samples, 100 features, 5 classes)

Executes:
1. Baseline Classification (Pretrained XC-MD RF/XGB + PyTorch Deep Baseline)
2. Robust Deep Learning via Feasible Adversarial Training
3. Multi-Threat Evasion Battery (FGSM, PGD, Adaptive White-Box, XAI-Guided, Black-Box Transfer)
4. Certified Robustness via Randomized Smoothing (Cohen et al., 2019)
5. Explainable AI & Explanation Stability under Attack
6. Differential Privacy Attribution Masking with Stateful Multi-Query Accounting
"""

import os
import sys
import json
import time
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from adv_xcmd.data.windows_100_constraints import WINDOWS_100_FEATURE_NAMES
from adv_xcmd.android.android_100_constraints import ANDROID_100_FEATURE_NAMES
from adv_xcmd.models.xcmd_100_net import (
    Windows100BaselineNet, Windows100RobustNet,
    Android100BaselineNet, Android100RobustNet
)
from adv_xcmd.attacks.attacks_100 import (
    FGSM100, PGD100, ExplanationGuidedAttack100, BlackBoxTransferAttack100
)
from adv_xcmd.explainer.xai_engine import IntegratedGradientsExplainer
from adv_xcmd.explainer.stability_metrics import ExplanationStabilityEvaluator
from adv_xcmd.explainer.explanation_masker import ExplanationMasker, PrivacyAccountant
from adv_xcmd.models.defense_layer import CertifiedRandomizedSmoother


class MasterRealDataPipeline:
    """End-to-end research benchmark runner on real EMBER and CICMalDroid datasets."""

    def __init__(
        self,
        ember_data_dir: str = "adv_xcmd/data/ember",
        maldroid_data_dir: str = "adv_xcmd/data/maldroid",
        models_dir: str = "adv_xcmd/models/pretrained",
        output_dir: str = "adv_xcmd/reports/real_data",
        device: str = "cpu"
    ):
        self.ember_dir = ember_data_dir
        self.maldroid_dir = maldroid_data_dir
        self.models_dir = models_dir
        self.output_dir = output_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "figures"), exist_ok=True)

    @staticmethod
    def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: Optional[np.ndarray] = None) -> Dict[str, Any]:
        acc = float(accuracy_score(y_true, y_pred))
        prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
        rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
        f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

        auc = 0.5
        if y_prob is not None:
            try:
                if y_prob.ndim == 2 and y_prob.shape[1] == 2:
                    auc = float(roc_auc_score(y_true, y_prob[:, 1]))
                else:
                    auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr"))
            except Exception:
                auc = 0.5

        cm = confusion_matrix(y_true, y_pred).tolist()
        return {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(auc, 4),
            "confusion_matrix": cm
        }

    # =========================================================================
    # 1. WINDOWS PE BENCHMARK ON REAL EMBER DATA (60,000 SAMPLES)
    # =========================================================================
    def run_windows_benchmark(self, train_subset_size: int = 5000, epochs: int = 5) -> Dict[str, Any]:
        print("\n" + "="*75)
        print("[*] EXECUTING REAL WINDOWS PE BENCHMARK (EMBER 2018 - 100 FEATURES)")
        print("="*75)

        # 1. Load real data
        print("[+] Loading real EMBER test set (12,000 samples)...")
        X_test = pd.read_csv(os.path.join(self.ember_dir, "X_test_selected_new.csv")).values.astype(np.float32)
        y_test = pd.read_csv(os.path.join(self.ember_dir, "y_test_new.csv")).values.ravel().astype(int)

        print(f"[+] Loading real EMBER train subset ({train_subset_size} samples)...")
        # Load subset for fast training
        df_tr_x = pd.read_csv(os.path.join(self.ember_dir, "X_train_selected_new.csv"), nrows=train_subset_size)
        df_tr_y = pd.read_csv(os.path.join(self.ember_dir, "y_train_new.csv"), nrows=train_subset_size)
        X_train = df_tr_x.values.astype(np.float32)
        y_train = df_tr_y.values.ravel().astype(int)

        # 2. Evaluate Pretrained XC-MD Baseline Models on full 12,000 test samples
        print("[*] Evaluating Pretrained XC-MD Baselines on 12,000 real test samples...")
        rf_path = os.path.join(self.models_dir, "rf_model.pkl")
        xgb_path = os.path.join(self.models_dir, "xgb_model.pkl")
        rf_model = joblib.load(rf_path)
        xgb_model = joblib.load(xgb_path)

        rf_preds = rf_model.predict(X_test)
        rf_probs = rf_model.predict_proba(X_test)
        rf_metrics = self.compute_metrics(y_test, rf_preds, rf_probs)

        xgb_preds = xgb_model.predict(X_test)
        xgb_probs = xgb_model.predict_proba(X_test)
        xgb_metrics = self.compute_metrics(y_test, xgb_preds, xgb_probs)

        print(f"    - Pretrained RF Accuracy: {rf_metrics['accuracy']*100:.2f}%, F1: {rf_metrics['f1_score']:.4f}")
        print(f"    - Pretrained XGB Accuracy: {xgb_metrics['accuracy']*100:.2f}%, F1: {xgb_metrics['f1_score']:.4f}")

        # 3. Train PyTorch Deep Baseline Net
        print(f"[*] Training PyTorch Deep Baseline (Windows100BaselineNet, {epochs} epochs)...")
        base_net = Windows100BaselineNet(input_dim=100, num_classes=2).to(self.device)
        tr_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
        tr_loader = DataLoader(tr_ds, batch_size=64, shuffle=True)

        optimizer = torch.optim.Adam(base_net.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()
        base_net.train()
        for ep in range(epochs):
            for bx, by in tr_loader:
                bx, by = bx.to(self.device), by.to(self.device)
                optimizer.zero_grad()
                out = base_net(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()

        # 4. Train PyTorch Deep Robust Net with PGD Adversarial Training under Windows Feasibility
        print(f"[*] Training PyTorch Deep Robust (Windows100RobustNet with Feasible Adv Training, {epochs} epochs)...")
        rob_net = Windows100RobustNet(input_dim=100, num_classes=2, smoothing_sigma=0.05).to(self.device)
        rob_opt = torch.optim.Adam(rob_net.parameters(), lr=0.001)
        rob_net.train()

        pgd_adv = PGD100(rob_net, platform="windows", epsilon=0.15, alpha=0.03, steps=5, feasible=True, device=self.device)
        for ep in range(epochs):
            for bx, by in tr_loader:
                bx, by = bx.to(self.device), by.to(self.device)
                rob_net.eval()
                bx_adv = pgd_adv.generate(bx, by)
                rob_net.train()

                rob_opt.zero_grad()
                out_clean = rob_net(bx, apply_defense=True)
                out_adv = rob_net(bx_adv, apply_defense=True)
                loss = 0.5 * criterion(out_clean, by) + 0.5 * criterion(out_adv, by)
                loss.backward()
                rob_opt.step()

        # Save trained weights
        torch.save(base_net.state_dict(), os.path.join(self.output_dir, "weights_windows_100_base.pt"))
        torch.save(rob_net.state_dict(), os.path.join(self.output_dir, "weights_windows_100_robust.pt"))

        # 5. Evaluate Deep Models on held-out test set
        base_net.eval()
        rob_net.eval()
        X_te_sub = X_test[:1000]
        y_te_sub = y_test[:1000]
        X_te_t = torch.tensor(X_te_sub, dtype=torch.float32).to(self.device)
        y_te_t = torch.tensor(y_te_sub, dtype=torch.long).to(self.device)

        with torch.no_grad():
            b_logits = base_net(X_te_t)
            b_preds = torch.argmax(b_logits, dim=-1).cpu().numpy()
            b_probs = torch.softmax(b_logits, dim=-1).cpu().numpy()

            r_logits = rob_net(X_te_t, apply_defense=False)
            r_preds = torch.argmax(r_logits, dim=-1).cpu().numpy()
            r_probs = torch.softmax(r_logits, dim=-1).cpu().numpy()

        deep_base_metrics = self.compute_metrics(y_te_sub, b_preds, b_probs)
        deep_rob_metrics = self.compute_metrics(y_te_sub, r_preds, r_probs)
        print(f"    - Deep Baseline Accuracy: {deep_base_metrics['accuracy']*100:.2f}%, F1: {deep_base_metrics['f1_score']:.4f}")
        print(f"    - Deep Robust Accuracy:   {deep_rob_metrics['accuracy']*100:.2f}%, F1: {deep_rob_metrics['f1_score']:.4f}")

        # 6. Integrated Gradients Attributions for XAI-Guided Attacks & Explanations
        print("[*] Generating Integrated Gradients Explanations...")
        ig = IntegratedGradientsExplainer(base_net, steps=20, feature_names=WINDOWS_100_FEATURE_NAMES, device=self.device)
        eval_slice = 200
        attributions = ig.attribute(X_te_t[:eval_slice], target_class=1)
        benign_ref = np.mean(X_train[y_train == 0], axis=0)

        # 7. Execute Adversarial Attack Battery
        print("[*] Running Adversarial Attack Battery on Windows...")
        attacks_report = []
        attack_configs = [
            ("Feasible FGSM (eps=0.05)", "fgsm", 0.05, True),
            ("Feasible FGSM (eps=0.15)", "fgsm", 0.15, True),
            ("Feasible FGSM (eps=0.25)", "fgsm", 0.25, True),
            ("Feasible FGSM (eps=0.50)", "fgsm", 0.50, True),
            ("Feasible FGSM (eps=1.00)", "fgsm", 1.00, True),
            ("Feasible PGD (eps=0.15, steps=15)", "pgd", 0.15, True),
            ("Feasible PGD (eps=0.50, steps=15)", "pgd", 0.50, True),
            ("Feasible PGD (eps=1.00, steps=15)", "pgd", 1.00, True),
            ("Adaptive Unconstrained PGD (eps=0.25)", "pgd", 0.25, False),
            ("Adaptive Unconstrained PGD (eps=0.50)", "pgd", 0.50, False),
            ("Adaptive Unconstrained PGD (eps=1.00)", "pgd", 1.00, False),
        ]

        sub_x = X_te_t[:eval_slice]
        sub_y = y_te_t[:eval_slice]

        for name, atype, eps, feas in attack_configs:
            if atype == "fgsm":
                atk_b = FGSM100(base_net, platform="windows", epsilon=eps, feasible=feas, device=self.device)
                atk_r = FGSM100(rob_net, platform="windows", epsilon=eps, feasible=feas, device=self.device)
            else:
                atk_b = PGD100(base_net, platform="windows", epsilon=eps, alpha=eps/5.0, steps=15, feasible=feas, device=self.device)
                atk_r = PGD100(rob_net, platform="windows", epsilon=eps, alpha=eps/5.0, steps=15, feasible=feas, device=self.device)

            x_adv_b = atk_b.generate(sub_x, sub_y)
            x_adv_r = atk_r.generate(sub_x, sub_y)

            with torch.no_grad():
                out_adv_b = torch.argmax(base_net(x_adv_b), dim=-1).cpu().numpy()
                out_adv_r = torch.argmax(rob_net(x_adv_r, apply_defense=False), dim=-1).cpu().numpy()

            y_sub_np = sub_y.cpu().numpy()
            mal_mask = (y_sub_np == 1)
            b_clean_preds = b_preds[:eval_slice]
            r_clean_preds = r_preds[:eval_slice]

            # ASR
            b_asr = float(np.mean(out_adv_b[mal_mask] == 0)) if mal_mask.sum() > 0 else 0.0
            r_asr = float(np.mean(out_adv_r[mal_mask] == 0)) if mal_mask.sum() > 0 else 0.0
            b_aua = float(accuracy_score(y_sub_np, out_adv_b))
            r_aua = float(accuracy_score(y_sub_np, out_adv_r))

            diff_b = (x_adv_b - sub_x).cpu().numpy()
            l2_mean = float(np.mean(np.linalg.norm(diff_b, axis=1)))

            attacks_report.append({
                "attack": name,
                "type": atype,
                "epsilon": eps,
                "feasible": feas,
                "baseline_aua": round(b_aua, 4),
                "baseline_asr": round(b_asr, 4),
                "robust_aua": round(r_aua, 4),
                "robust_asr": round(r_asr, 4),
                "robustness_gain": round(b_asr - r_asr, 4),
                "mean_l2_norm": round(l2_mean, 4)
            })

        # 8. Explanation-Guided Attack
        xai_atk_b = ExplanationGuidedAttack100(base_net, platform="windows", top_k=10, perturbation_magnitude=1.0, benign_reference=benign_ref, device=self.device)
        xai_atk_r = ExplanationGuidedAttack100(rob_net, platform="windows", top_k=10, perturbation_magnitude=1.0, benign_reference=benign_ref, device=self.device)
        x_adv_xai_b = xai_atk_b.generate(sub_x, attributions)
        x_adv_xai_r = xai_atk_r.generate(sub_x, attributions)

        with torch.no_grad():
            out_xai_b = torch.argmax(base_net(x_adv_xai_b), dim=-1).cpu().numpy()
            out_xai_r = torch.argmax(rob_net(x_adv_xai_r, apply_defense=False), dim=-1).cpu().numpy()

        b_xai_asr = float(np.mean(out_xai_b[mal_mask] == 0)) if mal_mask.sum() > 0 else 0.0
        r_xai_asr = float(np.mean(out_xai_r[mal_mask] == 0)) if mal_mask.sum() > 0 else 0.0
        attacks_report.append({
            "attack": "Explanation-Guided Attack (Top-10, mag=1.00)",
            "type": "xai",
            "epsilon": 1.0,
            "feasible": True,
            "baseline_aua": round(float(accuracy_score(y_sub_np, out_xai_b)), 4),
            "baseline_asr": round(b_xai_asr, 4),
            "robust_aua": round(float(accuracy_score(y_sub_np, out_xai_r)), 4),
            "robust_asr": round(r_xai_asr, 4),
            "robustness_gain": round(b_xai_asr - r_xai_asr, 4),
            "mean_l2_norm": round(float(np.mean(np.linalg.norm((x_adv_xai_b - sub_x).cpu().numpy(), axis=1))), 4)
        })

        # 9. Black-Box Transfer Attack (Surrogate: Baseline -> Target: Robust)
        bb_atk = BlackBoxTransferAttack100(base_net, rob_net, platform="windows", epsilon=0.50, steps=15, feasible=True, device=self.device)
        bb_res = bb_atk.evaluate_transfer(sub_x, sub_y)

        # 10. Explanation Stability Evaluation
        stab_eval = ExplanationStabilityEvaluator()
        ig_rob = IntegratedGradientsExplainer(rob_net, steps=20, feature_names=WINDOWS_100_FEATURE_NAMES, device=self.device)
        r_clean_attr = ig_rob.attribute(sub_x[:50], target_class=1)
        r_adv_attr = ig_rob.attribute(x_adv_r[:50], target_class=1)
        b_clean_attr = attributions[:50]
        b_adv_attr = ig.attribute(x_adv_b[:50], target_class=1)

        b_stab = stab_eval.evaluate_batch_stability(sub_x[:50].cpu().numpy(), x_adv_b[:50].cpu().numpy(), b_clean_attr, b_adv_attr)
        r_stab = stab_eval.evaluate_batch_stability(sub_x[:50].cpu().numpy(), x_adv_r[:50].cpu().numpy(), r_clean_attr, r_adv_attr)

        # 11. Certified Robustness (Randomized Smoothing)
        smoother = CertifiedRandomizedSmoother(rob_net, sigma=0.05)
        radii = []
        cert_correct = 0
        cert_samples = min(50, len(sub_x))
        for i in range(cert_samples):
            pred, rad = smoother.certify(sub_x[i:i+1], n0=20, n=100, alpha=0.001)
            radii.append(rad)
            if pred == y_sub_np[i]:
                cert_correct += 1

        # 12. Differential Privacy Explanation Protection
        masker = ExplanationMasker(dp_epsilon=2.0, clip_bound=0.50, platform="windows")
        dp_result = masker.get_protected_explanation(attributions[0], top_k=5)

        summary = {
            "platform": "Windows PE",
            "dataset_source": "Real EMBER 2018 (XC-MD Ingestion, 100 features)",
            "total_samples": 60000,
            "test_samples": len(X_test),
            "pretrained_xc_md_baselines": {
                "random_forest": rf_metrics,
                "xgboost": xgb_metrics
            },
            "deep_models": {
                "baseline": deep_base_metrics,
                "robust": deep_rob_metrics
            },
            "attacks_battery": attacks_report,
            "black_box_transfer": bb_res,
            "explanation_stability": {
                "baseline": b_stab,
                "robust": r_stab
            },
            "certified_randomized_smoothing": {
                "certified_accuracy": round(cert_correct / cert_samples, 4),
                "mean_certified_l2_radius": round(float(np.mean(radii)), 4),
                "sigma": 0.05
            },
            "differential_privacy": dp_result["privacy_accounting"]
        }

        with open(os.path.join(self.output_dir, "windows_real_benchmark_report.json"), "w") as f:
            json.dump(summary, f, indent=4)

        return summary

    # =========================================================================
    # 2. ANDROID APK BENCHMARK ON REAL CICMALDROID DATA (17,935 SAMPLES)
    # =========================================================================
    def run_android_benchmark(self, train_subset_size: int = 5000, epochs: int = 5) -> Dict[str, Any]:
        print("\n" + "="*75)
        print("[*] EXECUTING REAL ANDROID APK BENCHMARK (CICMALDROID 2020 - 100 FEATURES)")
        print("="*75)

        # 1. Load real data
        print("[+] Loading real CICMalDroid test set (2,320 samples)...")
        X_test = np.load(os.path.join(self.maldroid_dir, "X_test_final.npy")).astype(np.float32)
        y_test = np.load(os.path.join(self.maldroid_dir, "y_test_final.npy")).astype(int)

        print(f"[+] Loading real CICMalDroid train subset ({train_subset_size} samples)...")
        X_train_full = np.load(os.path.join(self.maldroid_dir, "X_train_final.npy")).astype(np.float32)
        y_train_full = np.load(os.path.join(self.maldroid_dir, "y_train_final.npy")).astype(int)
        X_train = X_train_full[:train_subset_size]
        y_train = y_train_full[:train_subset_size]

        # 2. Evaluate Pretrained XC-MD Baseline Models on full 2,320 test samples
        print("[*] Evaluating Pretrained XC-MD Baselines on 2,320 real test samples...")
        rf_path = os.path.join(self.models_dir, "rf_base.pkl")
        xgb_path = os.path.join(self.models_dir, "xgb_base.pkl")
        rf_model = joblib.load(rf_path)
        xgb_model = joblib.load(xgb_path)

        rf_preds = rf_model.predict(X_test)
        rf_probs = rf_model.predict_proba(X_test)
        rf_metrics = self.compute_metrics(y_test, rf_preds, rf_probs)

        xgb_preds = xgb_model.predict(X_test)
        xgb_probs = xgb_model.predict_proba(X_test)
        xgb_metrics = self.compute_metrics(y_test, xgb_preds, xgb_probs)

        print(f"    - Pretrained Android RF Accuracy:  {rf_metrics['accuracy']*100:.2f}%, F1: {rf_metrics['f1_score']:.4f}")
        print(f"    - Pretrained Android XGB Accuracy: {xgb_metrics['accuracy']*100:.2f}%, F1: {xgb_metrics['f1_score']:.4f}")

        # 3. Train PyTorch Deep Baseline Net (5-class malware family)
        print(f"[*] Training PyTorch Deep Baseline (Android100BaselineNet, {epochs} epochs)...")
        base_net = Android100BaselineNet(input_dim=100, num_classes=5).to(self.device)
        tr_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
        tr_loader = DataLoader(tr_ds, batch_size=64, shuffle=True)

        optimizer = torch.optim.Adam(base_net.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()
        base_net.train()
        for ep in range(epochs):
            for bx, by in tr_loader:
                bx, by = bx.to(self.device), by.to(self.device)
                optimizer.zero_grad()
                out = base_net(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()

        # 4. Train PyTorch Deep Robust Net with PGD Adversarial Training under Android Feasibility
        print(f"[*] Training PyTorch Deep Robust (Android100RobustNet with Feasible Adv Training, {epochs} epochs)...")
        rob_net = Android100RobustNet(input_dim=100, num_classes=5, smoothing_sigma=0.05).to(self.device)
        rob_opt = torch.optim.Adam(rob_net.parameters(), lr=0.001)
        rob_net.train()

        pgd_adv = PGD100(rob_net, platform="android", epsilon=0.15, alpha=0.03, steps=5, feasible=True, device=self.device)
        for ep in range(epochs):
            for bx, by in tr_loader:
                bx, by = bx.to(self.device), by.to(self.device)
                rob_net.eval()
                bx_adv = pgd_adv.generate(bx, by)
                rob_net.train()

                rob_opt.zero_grad()
                out_clean = rob_net(bx, apply_defense=True)
                out_adv = rob_net(bx_adv, apply_defense=True)
                loss = 0.5 * criterion(out_clean, by) + 0.5 * criterion(out_adv, by)
                loss.backward()
                rob_opt.step()

        # Save weights
        torch.save(base_net.state_dict(), os.path.join(self.output_dir, "weights_android_100_base.pt"))
        torch.save(rob_net.state_dict(), os.path.join(self.output_dir, "weights_android_100_robust.pt"))

        # 5. Evaluate Deep Models on held-out test set
        base_net.eval()
        rob_net.eval()
        X_te_sub = X_test[:1000]
        y_te_sub = y_test[:1000]
        X_te_t = torch.tensor(X_te_sub, dtype=torch.float32).to(self.device)
        y_te_t = torch.tensor(y_te_sub, dtype=torch.long).to(self.device)

        with torch.no_grad():
            b_logits = base_net(X_te_t)
            b_preds = torch.argmax(b_logits, dim=-1).cpu().numpy()
            b_probs = torch.softmax(b_logits, dim=-1).cpu().numpy()

            r_logits = rob_net(X_te_t, apply_defense=False)
            r_preds = torch.argmax(r_logits, dim=-1).cpu().numpy()
            r_probs = torch.softmax(r_logits, dim=-1).cpu().numpy()

        deep_base_metrics = self.compute_metrics(y_te_sub, b_preds, b_probs)
        deep_rob_metrics = self.compute_metrics(y_te_sub, r_preds, r_probs)
        print(f"    - Android Deep Baseline Accuracy: {deep_base_metrics['accuracy']*100:.2f}%, F1: {deep_base_metrics['f1_score']:.4f}")
        print(f"    - Android Deep Robust Accuracy:   {deep_rob_metrics['accuracy']*100:.2f}%, F1: {deep_rob_metrics['f1_score']:.4f}")

        # 6. Integrated Gradients Attributions for XAI
        print("[*] Generating Integrated Gradients Explanations for Android...")
        ig = IntegratedGradientsExplainer(base_net, steps=20, feature_names=ANDROID_100_FEATURE_NAMES, device=self.device)
        eval_slice = 200
        # Target class: Malware (Family 1 = Banking)
        attributions = ig.attribute(X_te_t[:eval_slice], target_class=1)
        benign_ref = np.mean(X_train[y_train == 4], axis=0) if np.sum(y_train == 4) > 0 else np.zeros(100)

        # 7. Execute Adversarial Attack Battery
        print("[*] Running Adversarial Attack Battery on Android...")
        attacks_report = []
        attack_configs = [
            ("Feasible FGSM (eps=0.05)", "fgsm", 0.05, True),
            ("Feasible FGSM (eps=0.15)", "fgsm", 0.15, True),
            ("Feasible FGSM (eps=0.25)", "fgsm", 0.25, True),
            ("Feasible FGSM (eps=0.50)", "fgsm", 0.50, True),
            ("Feasible FGSM (eps=1.00)", "fgsm", 1.00, True),
            ("Feasible PGD (eps=0.15, steps=15)", "pgd", 0.15, True),
            ("Feasible PGD (eps=0.50, steps=15)", "pgd", 0.50, True),
            ("Feasible PGD (eps=1.00, steps=15)", "pgd", 1.00, True),
            ("Adaptive Unconstrained PGD (eps=0.25)", "pgd", 0.25, False),
            ("Adaptive Unconstrained PGD (eps=0.50)", "pgd", 0.50, False),
            ("Adaptive Unconstrained PGD (eps=1.00)", "pgd", 1.00, False),
        ]

        sub_x = X_te_t[:eval_slice]
        sub_y = y_te_t[:eval_slice]

        for name, atype, eps, feas in attack_configs:
            if atype == "fgsm":
                atk_b = FGSM100(base_net, platform="android", epsilon=eps, feasible=feas, device=self.device)
                atk_r = FGSM100(rob_net, platform="android", epsilon=eps, feasible=feas, device=self.device)
            else:
                atk_b = PGD100(base_net, platform="android", epsilon=eps, alpha=eps/5.0, steps=15, feasible=feas, device=self.device)
                atk_r = PGD100(rob_net, platform="android", epsilon=eps, alpha=eps/5.0, steps=15, feasible=feas, device=self.device)

            x_adv_b = atk_b.generate(sub_x, sub_y)
            x_adv_r = atk_r.generate(sub_x, sub_y)

            with torch.no_grad():
                out_adv_b = torch.argmax(base_net(x_adv_b), dim=-1).cpu().numpy()
                out_adv_r = torch.argmax(rob_net(x_adv_r, apply_defense=False), dim=-1).cpu().numpy()

            y_sub_np = sub_y.cpu().numpy()
            mal_mask = (y_sub_np != 4) # Malware families are 0, 1, 2, 3 (4 is Benign)

            b_asr = float(np.mean(out_adv_b[mal_mask] == 4)) if mal_mask.sum() > 0 else 0.0
            r_asr = float(np.mean(out_adv_r[mal_mask] == 4)) if mal_mask.sum() > 0 else 0.0
            b_aua = float(accuracy_score(y_sub_np, out_adv_b))
            r_aua = float(accuracy_score(y_sub_np, out_adv_r))

            diff_b = (x_adv_b - sub_x).cpu().numpy()
            l2_mean = float(np.mean(np.linalg.norm(diff_b, axis=1)))

            attacks_report.append({
                "attack": name,
                "type": atype,
                "epsilon": eps,
                "feasible": feas,
                "baseline_aua": round(b_aua, 4),
                "baseline_asr": round(b_asr, 4),
                "robust_aua": round(r_aua, 4),
                "robust_asr": round(r_asr, 4),
                "robustness_gain": round(b_asr - r_asr, 4),
                "mean_l2_norm": round(l2_mean, 4)
            })

        # 8. Explanation-Guided Attack
        xai_atk_b = ExplanationGuidedAttack100(base_net, platform="android", top_k=10, perturbation_magnitude=1.0, benign_reference=benign_ref, device=self.device)
        xai_atk_r = ExplanationGuidedAttack100(rob_net, platform="android", top_k=10, perturbation_magnitude=1.0, benign_reference=benign_ref, device=self.device)
        x_adv_xai_b = xai_atk_b.generate(sub_x, attributions)
        x_adv_xai_r = xai_atk_r.generate(sub_x, attributions)

        with torch.no_grad():
            out_xai_b = torch.argmax(base_net(x_adv_xai_b), dim=-1).cpu().numpy()
            out_xai_r = torch.argmax(rob_net(x_adv_xai_r, apply_defense=False), dim=-1).cpu().numpy()

        b_xai_asr = float(np.mean(out_xai_b[mal_mask] == 4)) if mal_mask.sum() > 0 else 0.0
        r_xai_asr = float(np.mean(out_xai_r[mal_mask] == 4)) if mal_mask.sum() > 0 else 0.0
        attacks_report.append({
            "attack": "Explanation-Guided Attack (Top-10, mag=1.00)",
            "type": "xai",
            "epsilon": 1.0,
            "feasible": True,
            "baseline_aua": round(float(accuracy_score(y_sub_np, out_xai_b)), 4),
            "baseline_asr": round(b_xai_asr, 4),
            "robust_aua": round(float(accuracy_score(y_sub_np, out_xai_r)), 4),
            "robust_asr": round(r_xai_asr, 4),
            "robustness_gain": round(b_xai_asr - r_xai_asr, 4),
            "mean_l2_norm": round(float(np.mean(np.linalg.norm((x_adv_xai_b - sub_x).cpu().numpy(), axis=1))), 4)
        })

        # 9. Black-Box Transfer
        bb_atk = BlackBoxTransferAttack100(base_net, rob_net, platform="android", epsilon=0.50, steps=15, feasible=True, device=self.device)
        bb_res = bb_atk.evaluate_transfer(sub_x, sub_y)

        # 10. Explanation Stability
        stab_eval = ExplanationStabilityEvaluator()
        ig_rob = IntegratedGradientsExplainer(rob_net, steps=20, feature_names=ANDROID_100_FEATURE_NAMES, device=self.device)
        r_clean_attr = ig_rob.attribute(sub_x[:50], target_class=1)
        r_adv_attr = ig_rob.attribute(x_adv_r[:50], target_class=1)
        b_clean_attr = attributions[:50]
        b_adv_attr = ig.attribute(x_adv_b[:50], target_class=1)

        b_stab = stab_eval.evaluate_batch_stability(sub_x[:50].cpu().numpy(), x_adv_b[:50].cpu().numpy(), b_clean_attr, b_adv_attr)
        r_stab = stab_eval.evaluate_batch_stability(sub_x[:50].cpu().numpy(), x_adv_r[:50].cpu().numpy(), r_clean_attr, r_adv_attr)

        # 11. Certified Robustness (Randomized Smoothing)
        smoother = CertifiedRandomizedSmoother(rob_net, sigma=0.05, num_classes=5)
        radii = []
        cert_correct = 0
        cert_samples = min(50, len(sub_x))
        for i in range(cert_samples):
            pred, rad = smoother.certify(sub_x[i:i+1], n0=20, n=100, alpha=0.001)
            radii.append(rad)
            if pred == y_sub_np[i]:
                cert_correct += 1

        # 12. Differential Privacy Explanation Protection
        masker = ExplanationMasker(dp_epsilon=2.0, clip_bound=0.50, platform="android")
        dp_result = masker.get_protected_explanation(attributions[0], top_k=5)

        summary = {
            "platform": "Android APK",
            "dataset_source": "Real CICMalDroid 2020 (XC-MD Ingestion, 100 features, 5 families)",
            "total_samples": 17935,
            "test_samples": len(X_test),
            "pretrained_xc_md_baselines": {
                "random_forest": rf_metrics,
                "xgboost": xgb_metrics
            },
            "deep_models": {
                "baseline": deep_base_metrics,
                "robust": deep_rob_metrics
            },
            "attacks_battery": attacks_report,
            "black_box_transfer": bb_res,
            "explanation_stability": {
                "baseline": b_stab,
                "robust": r_stab
            },
            "certified_randomized_smoothing": {
                "certified_accuracy": round(cert_correct / cert_samples, 4),
                "mean_certified_l2_radius": round(float(np.mean(radii)), 4),
                "sigma": 0.05
            },
            "differential_privacy": dp_result["privacy_accounting"]
        }

        with open(os.path.join(self.output_dir, "android_real_benchmark_report.json"), "w") as f:
            json.dump(summary, f, indent=4)

        return summary

    def run_full_evaluation(self, train_samples: int = 5000, epochs: int = 4) -> Dict[str, Any]:
        """Runs complete cross-platform pipeline on real datasets and saves unified report."""
        win_report = self.run_windows_benchmark(train_subset_size=train_samples, epochs=epochs)
        and_report = self.run_android_benchmark(train_subset_size=train_samples, epochs=epochs)

        unified = {
            "title": "ADV-XCMD Real-Data Cross-Platform Empirical Robustness Benchmark",
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "windows_ember": win_report,
            "android_cicmaldroid": and_report,
            "cross_platform_synthesis": {
                "clean_accuracy": {
                    "windows_rf_pretrained": win_report["pretrained_xc_md_baselines"]["random_forest"]["accuracy"],
                    "windows_xgb_pretrained": win_report["pretrained_xc_md_baselines"]["xgboost"]["accuracy"],
                    "windows_deep_baseline": win_report["deep_models"]["baseline"]["accuracy"],
                    "windows_deep_robust": win_report["deep_models"]["robust"]["accuracy"],
                    "android_rf_pretrained": and_report["pretrained_xc_md_baselines"]["random_forest"]["accuracy"],
                    "android_xgb_pretrained": and_report["pretrained_xc_md_baselines"]["xgboost"]["accuracy"],
                    "android_deep_baseline": and_report["deep_models"]["baseline"]["accuracy"],
                    "android_deep_robust": and_report["deep_models"]["robust"]["accuracy"]
                },
                "feasible_pgd_asr_eps_1_0": {
                    "windows_baseline_asr": [a["baseline_asr"] for a in win_report["attacks_battery"] if "Feasible PGD (eps=1.00" in a["attack"]][0],
                    "windows_robust_asr": [a["robust_asr"] for a in win_report["attacks_battery"] if "Feasible PGD (eps=1.00" in a["attack"]][0],
                    "android_baseline_asr": [a["baseline_asr"] for a in and_report["attacks_battery"] if "Feasible PGD (eps=1.00" in a["attack"]][0],
                    "android_robust_asr": [a["robust_asr"] for a in and_report["attacks_battery"] if "Feasible PGD (eps=1.00" in a["attack"]][0],
                },
                "explanation_stability_jaccard": {
                    "windows_baseline": win_report["explanation_stability"]["baseline"]["mean_top_k_jaccard"],
                    "windows_robust": win_report["explanation_stability"]["robust"]["mean_top_k_jaccard"],
                    "android_baseline": and_report["explanation_stability"]["baseline"]["mean_top_k_jaccard"],
                    "android_robust": and_report["explanation_stability"]["robust"]["mean_top_k_jaccard"]
                },
                "mean_certified_l2_radius": {
                    "windows": win_report["certified_randomized_smoothing"]["mean_certified_l2_radius"],
                    "android": and_report["certified_randomized_smoothing"]["mean_certified_l2_radius"]
                }
            }
        }

        save_path = os.path.join(self.output_dir, "unified_real_data_benchmark_report.json")
        with open(save_path, "w") as f:
            json.dump(unified, f, indent=4)

        print(f"\n[+] Master Real-Data Benchmark Complete! Unified report saved to: {save_path}")
        return unified


if __name__ == "__main__":
    pipeline = MasterRealDataPipeline()
    pipeline.run_full_evaluation(train_samples=4000, epochs=3)
