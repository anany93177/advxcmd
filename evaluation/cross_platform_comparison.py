"""Cross-Platform Comparative Security & Robustness Evaluator.
Performs rigorous empirical comparisons between:
1. Windows Portable Executables (EMBER 2018 benchmark, 55 features)
2. Android APK Binaries (CICMalDroid 2020 benchmark, 100 features)
Compares clean accuracy, adversarial resilience under physical constraints,
explanation stability, differential privacy guarantees, and certified radii.
"""

from typing import Dict, Any, List, Optional, Tuple
import os
import json
import time
import numpy as np
import torch
import torch.nn as nn

from adv_xcmd.data.ember_loader import EMBERDatasetLoader
from adv_xcmd.data.preprocessor import DataPreprocessor
from adv_xcmd.models.base_classifier import BaseXCMDNet, BaseTrainer
from adv_xcmd.models.robust_classifier import RobustXCMDNet, RobustAdversarialTrainer
from adv_xcmd.models.defense_layer import CertifiedRandomizedSmoother

from adv_xcmd.android.maldroid_dataset import CICMalDroidDataset
from adv_xcmd.android.android_classifier import (
    AndroidBaselineNet, AndroidRobustNet,
    AndroidBaselineTrainer, AndroidAdversarialTrainer
)
from adv_xcmd.android.android_feature_extractor import ANDROID_FEATURE_NAMES
from adv_xcmd.attacks.unified_attack_runner import UnifiedAttackRunner
from adv_xcmd.explainer.xai_engine import IntegratedGradientsExplainer
from adv_xcmd.explainer.explanation_masker import ExplanationMasker
from adv_xcmd.explainer.stability_metrics import ExplanationStabilityEvaluator
from adv_xcmd.evaluation.metrics_collector import MetricsCollector


class CrossPlatformEvaluator:
    """Orchestrates comprehensive multi-platform malware robustness evaluation."""

    def __init__(self, output_dir: str = "adv_xcmd/reports", device: Optional[str] = None):
        self.output_dir = output_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "figures"), exist_ok=True)

    def run_windows_evaluation(self, n_samples: int = 2000, epochs: int = 10) -> Dict[str, Any]:
        """Trains and benchmarks Windows PE pipeline (EMBER 2018)."""
        print("\n" + "="*70)
        print("[*] EXECUTING WINDOWS PE PIPELINE (EMBER 2018 BENCHMARK)")
        print("="*70)

        loader = EMBERDatasetLoader()
        X, y, meta = loader.load_or_generate_ember_dataset(n_samples=n_samples, random_seed=42)

        prep = DataPreprocessor()
        X_tr, y_tr, X_val, y_val, X_te, y_te = prep.split_data(X, y, test_size=0.2, val_size=0.1)
        tr_loader, val_loader, te_loader = prep.create_loaders(X_tr, y_tr, X_val, y_val, X_te, y_te, batch_size=64)

        # Baseline
        t0_base = time.time()
        base_net = BaseXCMDNet(input_dim=55)
        base_trainer = BaseTrainer(base_net, device=self.device)
        base_trainer.fit(tr_loader, val_loader, epochs=epochs)
        train_time_base = time.time() - t0_base

        # Robust
        t0_rob = time.time()
        rob_net = RobustXCMDNet(input_dim=55, smoothing_sigma=0.05)
        rob_trainer = RobustAdversarialTrainer(rob_net, epsilon=0.15, pgd_steps=7, device=self.device)
        rob_trainer.fit(tr_loader, val_loader, epochs=epochs)
        train_time_rob = time.time() - t0_rob

        # Save weights
        base_trainer.save_weights(os.path.join(self.output_dir, "weights_windows_base.pt"))
        rob_trainer.save_weights(os.path.join(self.output_dir, "weights_windows_robust.pt"))

        # Clean Evaluation
        X_te_t = torch.tensor(X_te, dtype=torch.float32).to(self.device)
        y_te_t = torch.tensor(y_te, dtype=torch.long).to(self.device)

        t_inf_start = time.time()
        with torch.no_grad():
            b_clean_logits = base_net(X_te_t)
            b_clean_preds = torch.argmax(b_clean_logits, dim=-1).cpu().numpy()
            b_clean_probs = torch.softmax(b_clean_logits, dim=-1).cpu().numpy()
            inference_time_per_sample_ms = ((time.time() - t_inf_start) / len(X_te)) * 1000.0

            r_clean_logits = rob_net(X_te_t)
            r_clean_preds = torch.argmax(r_clean_logits, dim=-1).cpu().numpy()
            r_clean_probs = torch.softmax(r_clean_logits, dim=-1).cpu().numpy()

        b_clean = MetricsCollector.compute_classification_metrics(y_te, b_clean_preds, b_clean_probs)
        r_clean = MetricsCollector.compute_classification_metrics(y_te, r_clean_preds, r_clean_probs)

        # XAI Attributions
        ig = IntegratedGradientsExplainer(base_net, steps=20, device=self.device)
        b_attributions = ig.attribute(X_te_t, target_class=1)
        train_benign = np.mean(X_tr[y_tr == 0], axis=0)

        # Attacks
        runner = UnifiedAttackRunner(platform="windows", device=self.device)
        b_attacks = runner.run_attack_battery(base_net, X_te_t, y_te_t, b_attributions, train_benign)
        r_attacks = runner.run_attack_battery(rob_net, X_te_t, y_te_t, b_attributions, train_benign)

        # Randomized Smoothing Certification
        smoother = CertifiedRandomizedSmoother(rob_net, sigma=0.05)
        cert_radii = []
        cert_correct = 0
        cert_n = min(100, len(X_te_t))
        for i in range(cert_n):
            pred, rad = smoother.certify(X_te_t[i:i+1], n0=20, n=100, alpha=0.001)
            cert_radii.append(rad)
            if pred == y_te[i]:
                cert_correct += 1

        # XAI Stability under PGD
        from adv_xcmd.attacks.pgd import PGDAttack
        pgd = PGDAttack(base_net, epsilon=0.25, steps=10, feasible=False, device=self.device)
        X_adv_pgd = pgd.generate(X_te_t[:50], y_te_t[:50])
        ig_rob = IntegratedGradientsExplainer(rob_net, steps=20, device=self.device)
        r_attr_c = ig_rob.attribute(X_te_t[:50], target_class=1)
        r_attr_a = ig_rob.attribute(X_adv_pgd, target_class=1)
        b_attr_a = ig.attribute(X_adv_pgd, target_class=1)

        stab = ExplanationStabilityEvaluator()
        b_stab = stab.evaluate_batch_stability(X_te[:50], X_adv_pgd.cpu().numpy(), b_attributions[:50], b_attr_a)
        r_stab = stab.evaluate_batch_stability(X_te[:50], X_adv_pgd.cpu().numpy(), r_attr_c, r_attr_a)

        # DP Masking
        masker = ExplanationMasker(dp_epsilon=2.0, clip_bound=0.50, platform="windows")
        dp_res = masker.get_protected_explanation(b_attributions[0], top_k=5)

        return {
            "platform": "Windows PE",
            "dataset_meta": meta,
            "train_time_baseline_sec": round(train_time_base, 2),
            "train_time_robust_sec": round(train_time_rob, 2),
            "inference_time_ms": round(inference_time_per_sample_ms, 3),
            "baseline_clean": b_clean,
            "robust_clean": r_clean,
            "baseline_attacks": b_attacks,
            "robust_attacks": r_attacks,
            "xai_stability_baseline": b_stab,
            "xai_stability_robust": r_stab,
            "randomized_smoothing": {
                "samples_certified": cert_n,
                "certified_accuracy": round(cert_correct / cert_n, 4),
                "mean_radius": round(float(np.mean(cert_radii)), 4)
            },
            "differential_privacy": dp_res["privacy_accounting"]
        }

    def run_android_evaluation(self, n_samples: int = 2000, epochs: int = 10) -> Dict[str, Any]:
        """Trains and benchmarks Android APK pipeline (CICMalDroid 2020)."""
        print("\n" + "="*70)
        print("[*] EXECUTING ANDROID APK PIPELINE (CICMALDROID 2020 BENCHMARK)")
        print("="*70)

        loader = CICMalDroidDataset()
        X, y, meta = loader.load_or_generate_dataset(n_samples=n_samples, binary_classification=True, random_seed=42)

        prep = DataPreprocessor()
        X_tr, y_tr, X_val, y_val, X_te, y_te = prep.split_data(X, y, test_size=0.2, val_size=0.1)
        tr_loader, val_loader, te_loader = prep.create_loaders(X_tr, y_tr, X_val, y_val, X_te, y_te, batch_size=64)

        # Baseline Android
        t0_base = time.time()
        base_net = AndroidBaselineNet(input_dim=100, num_classes=2)
        base_trainer = AndroidBaselineTrainer(base_net, device=self.device)
        base_trainer.fit(tr_loader, val_loader, epochs=epochs)
        train_time_base = time.time() - t0_base

        # Robust Android
        t0_rob = time.time()
        rob_net = AndroidRobustNet(input_dim=100, num_classes=2, smoothing_sigma=0.05)
        rob_trainer = AndroidAdversarialTrainer(rob_net, epsilon=0.15, pgd_steps=7, device=self.device)
        rob_trainer.fit(tr_loader, val_loader, epochs=epochs)
        train_time_rob = time.time() - t0_rob

        # Save weights
        base_trainer.save_weights(os.path.join(self.output_dir, "weights_android_base.pt"))
        rob_trainer.save_weights(os.path.join(self.output_dir, "weights_android_robust.pt"))

        # Clean Evaluation
        X_te_t = torch.tensor(X_te, dtype=torch.float32).to(self.device)
        y_te_t = torch.tensor(y_te, dtype=torch.long).to(self.device)

        t_inf_start = time.time()
        with torch.no_grad():
            b_clean_logits = base_net(X_te_t)
            b_clean_preds = torch.argmax(b_clean_logits, dim=-1).cpu().numpy()
            b_clean_probs = torch.softmax(b_clean_logits, dim=-1).cpu().numpy()
            inference_time_per_sample_ms = ((time.time() - t_inf_start) / len(X_te)) * 1000.0

            r_clean_logits = rob_net(X_te_t)
            r_clean_preds = torch.argmax(r_clean_logits, dim=-1).cpu().numpy()
            r_clean_probs = torch.softmax(r_clean_logits, dim=-1).cpu().numpy()

        b_clean = MetricsCollector.compute_classification_metrics(y_te, b_clean_preds, b_clean_probs)
        r_clean = MetricsCollector.compute_classification_metrics(y_te, r_clean_preds, r_clean_probs)

        # XAI Attributions
        ig = IntegratedGradientsExplainer(base_net, steps=20, feature_names=ANDROID_FEATURE_NAMES, device=self.device)
        b_attributions = ig.attribute(X_te_t, target_class=1)
        train_benign = np.mean(X_tr[y_tr == 0], axis=0)

        # Attacks
        runner = UnifiedAttackRunner(platform="android", device=self.device)
        b_attacks = runner.run_attack_battery(base_net, X_te_t, y_te_t, b_attributions, train_benign)
        r_attacks = runner.run_attack_battery(rob_net, X_te_t, y_te_t, b_attributions, train_benign)

        # Randomized Smoothing Certification
        smoother = CertifiedRandomizedSmoother(rob_net, sigma=0.05)
        cert_radii = []
        cert_correct = 0
        cert_n = min(100, len(X_te_t))
        for i in range(cert_n):
            pred, rad = smoother.certify(X_te_t[i:i+1], n0=20, n=100, alpha=0.001)
            cert_radii.append(rad)
            if pred == y_te[i]:
                cert_correct += 1

        # XAI Stability under PGD
        from adv_xcmd.android.android_attacks import AndroidPGDAttack
        pgd = AndroidPGDAttack(base_net, epsilon=0.25, steps=10, feasible=False, device=self.device)
        X_adv_pgd = pgd.generate(X_te_t[:50], y_te_t[:50])
        ig_rob = IntegratedGradientsExplainer(rob_net, steps=20, feature_names=ANDROID_FEATURE_NAMES, device=self.device)
        r_attr_c = ig_rob.attribute(X_te_t[:50], target_class=1)
        r_attr_a = ig_rob.attribute(X_adv_pgd, target_class=1)
        b_attr_a = ig.attribute(X_adv_pgd, target_class=1)

        stab = ExplanationStabilityEvaluator()
        b_stab = stab.evaluate_batch_stability(X_te[:50], X_adv_pgd.cpu().numpy(), b_attributions[:50], b_attr_a)
        r_stab = stab.evaluate_batch_stability(X_te[:50], X_adv_pgd.cpu().numpy(), r_attr_c, r_attr_a)

        # DP Masking
        masker = ExplanationMasker(dp_epsilon=2.0, clip_bound=0.50, platform="android")
        dp_res = masker.get_protected_explanation(b_attributions[0], top_k=5)

        return {
            "platform": "Android APK",
            "dataset_meta": meta,
            "train_time_baseline_sec": round(train_time_base, 2),
            "train_time_robust_sec": round(train_time_rob, 2),
            "inference_time_ms": round(inference_time_per_sample_ms, 3),
            "baseline_clean": b_clean,
            "robust_clean": r_clean,
            "baseline_attacks": b_attacks,
            "robust_attacks": r_attacks,
            "xai_stability_baseline": b_stab,
            "xai_stability_robust": r_stab,
            "randomized_smoothing": {
                "samples_certified": cert_n,
                "certified_accuracy": round(cert_correct / cert_n, 4),
                "mean_radius": round(float(np.mean(cert_radii)), 4)
            },
            "differential_privacy": dp_res["privacy_accounting"]
        }

    def run_full_cross_platform_benchmark(
        self,
        n_samples: int = 2000,
        epochs: int = 8
    ) -> Dict[str, Any]:
        """Runs both Windows and Android evaluations and aggregates comparative synthesis."""
        win_report = self.run_windows_evaluation(n_samples=n_samples, epochs=epochs)
        and_report = self.run_android_evaluation(n_samples=n_samples, epochs=epochs)

        comparison = {
            "evaluation_title": "ADV-XCMD Cross-Platform Comparative Security Benchmark",
            "date": "2026-11-27",
            "windows_pe": win_report,
            "android_apk": and_report,
            "synthesis": {
                "clean_accuracy": {
                    "windows_baseline": win_report["baseline_clean"]["accuracy"],
                    "windows_robust": win_report["robust_clean"]["accuracy"],
                    "android_baseline": and_report["baseline_clean"]["accuracy"],
                    "android_robust": and_report["robust_clean"]["accuracy"]
                },
                "feasible_pgd_asr_eps_1_0": {
                    "windows_baseline_asr": [a["attack_success_rate"] for a in win_report["baseline_attacks"] if "PGD (feasible, eps=1.00" in a["attack_name"]][0],
                    "windows_robust_asr": [a["attack_success_rate"] for a in win_report["robust_attacks"] if "PGD (feasible, eps=1.00" in a["attack_name"]][0],
                    "android_baseline_asr": [a["attack_success_rate"] for a in and_report["baseline_attacks"] if "PGD (feasible, eps=1.00" in a["attack_name"]][0],
                    "android_robust_asr": [a["attack_success_rate"] for a in and_report["robust_attacks"] if "PGD (feasible, eps=1.00" in a["attack_name"]][0],
                },
                "explanation_stability_jaccard": {
                    "windows_robust": win_report["xai_stability_robust"]["mean_top_k_jaccard"],
                    "android_robust": and_report["xai_stability_robust"]["mean_top_k_jaccard"]
                },
                "mean_certified_l2_radius": {
                    "windows": win_report["randomized_smoothing"]["mean_radius"],
                    "android": and_report["randomized_smoothing"]["mean_radius"]
                }
            }
        }

        # Save to JSON
        save_path = os.path.join(self.output_dir, "cross_platform_benchmark_report.json")
        with open(save_path, "w") as f:
            json.dump(comparison, f, indent=4)
        print(f"\n[+] Cross-Platform benchmark report saved to: {save_path}")

        return comparison
