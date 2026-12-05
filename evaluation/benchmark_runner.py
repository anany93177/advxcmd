"""Comprehensive Benchmark Runner for Adv-XCMD.
Executes end-to-end evaluation comparing Baseline XC-MD vs. Robust Adv-XCMD
under clean conditions, gradient-based attacks (FGSM, PGD), and explanation-guided evasion.
"""

import os
import json
from typing import Dict, Any, List
import numpy as np
import torch

from adv_xcmd.data.dataset_generator import MalwareDatasetGenerator
from adv_xcmd.data.preprocessor import DataPreprocessor
from adv_xcmd.models.base_classifier import BaseXCMDNet, BaseTrainer
from adv_xcmd.models.robust_classifier import RobustXCMDNet, RobustAdversarialTrainer
from adv_xcmd.models.defense_layer import CertifiedRandomizedSmoother
from adv_xcmd.attacks.evasion_simulator import EvasionSimulator
from adv_xcmd.explainer.xai_engine import IntegratedGradientsExplainer
from adv_xcmd.explainer.explanation_masker import ExplanationMasker
from adv_xcmd.explainer.stability_metrics import ExplanationStabilityEvaluator
from adv_xcmd.evaluation.metrics_collector import MetricsCollector
from adv_xcmd.evaluation.visualization import BenchmarkVisualizer


class BenchmarkRunner:
    """Orchestrates comprehensive model training, attack evaluation, and reporting."""

    def __init__(self, output_dir: str = "adv_xcmd/reports", device: str = None):
        self.output_dir = output_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            os.makedirs(output_dir, exist_ok=True)
        except OSError:
            pass
        self.visualizer = BenchmarkVisualizer(output_dir=os.path.join(output_dir, "figures"))

    def run_benchmark(self, n_samples: int = 2000, epochs: int = 15) -> Dict[str, Any]:
        """Runs the complete benchmark suite."""
        print("[*] Generating benchmark malware feature dataset (EMBER/BODMAS distribution)...")
        generator = MalwareDatasetGenerator(random_seed=42)
        X, y = generator.generate_dataset(n_samples=n_samples, malware_ratio=0.5)

        preprocessor = DataPreprocessor()
        X_train, y_train, X_val, y_val, X_test, y_test = preprocessor.split_data(X, y)
        train_loader, val_loader, test_loader = preprocessor.create_loaders(
            X_train, y_train, X_val, y_val, X_test, y_test, batch_size=64
        )

        # 1. Train Baseline XC-MD Model
        print("[*] Training Baseline XC-MD Model...")
        baseline_net = BaseXCMDNet(input_dim=55)
        base_trainer = BaseTrainer(baseline_net, device=self.device)
        base_trainer.fit(train_loader, val_loader, epochs=epochs)
        base_weights_path = os.path.join(self.output_dir, "weights_baseline.pt")
        base_trainer.save_weights(base_weights_path)

        # 2. Train Robust Adv-XCMD Model
        print("[*] Training Robust Adv-XCMD Model with Adversarial Training...")
        robust_net = RobustXCMDNet(input_dim=55, smoothing_sigma=0.04)
        robust_trainer = RobustAdversarialTrainer(
            robust_net, epsilon=0.15, pgd_steps=7, adv_weight=0.6, device=self.device
        )
        robust_trainer.fit(train_loader, val_loader, epochs=epochs)
        robust_weights_path = os.path.join(self.output_dir, "weights_robust.pt")
        robust_trainer.save_weights(robust_weights_path)

        # Convert test data to tensors
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(self.device)
        y_test_tensor = torch.tensor(y_test, dtype=torch.long).to(self.device)

        # 3. Clean Evaluation
        print("[*] Evaluating Clean Metrics...")
        with torch.no_grad():
            b_clean_logits = baseline_net(X_test_tensor)
            b_clean_preds = torch.argmax(b_clean_logits, dim=-1).cpu().numpy()
            b_clean_probs = torch.softmax(b_clean_logits, dim=-1).cpu().numpy()

            r_clean_logits = robust_net(X_test_tensor)
            r_clean_preds = torch.argmax(r_clean_logits, dim=-1).cpu().numpy()
            r_clean_probs = torch.softmax(r_clean_logits, dim=-1).cpu().numpy()

        baseline_clean = MetricsCollector.compute_classification_metrics(y_test, b_clean_preds, b_clean_probs)
        robust_clean = MetricsCollector.compute_classification_metrics(y_test, r_clean_preds, r_clean_probs)

        # 4. Generate Explanations for Explanation-Guided Attacks
        print("[*] Computing Integrated Gradients attributions for evasion tests...")
        ig_explainer = IntegratedGradientsExplainer(baseline_net, steps=20, device=self.device)
        b_attributions = ig_explainer.attribute(X_test_tensor, target_class=1)

        # Benign reference for targeted feature drift (strictly computed on TRAINING data to prevent leakage)
        train_benign_mask = (y_train == 0)
        benign_ref = np.mean(X_train[train_benign_mask], axis=0) if train_benign_mask.sum() > 0 else None

        # 5. Adversarial Attacks on Baseline
        print("[*] Running Evasion Attacks on Baseline XC-MD...")
        sim_baseline = EvasionSimulator(baseline_net, device=self.device)
        baseline_attack_results = sim_baseline.run_full_suite(
            X_test_tensor, y_test_tensor, attributions=b_attributions, benign_reference=benign_ref
        )

        # 6. Adversarial Attacks on Robust Adv-XCMD
        print("[*] Running Evasion Attacks on Robust Adv-XCMD...")
        sim_robust = EvasionSimulator(robust_net, device=self.device)
        robust_attack_results = sim_robust.run_full_suite(
            X_test_tensor, y_test_tensor, attributions=b_attributions, benign_reference=benign_ref
        )

        # 7. Certified Randomized Smoothing Evaluation (Cohen et al., 2019)
        print("[*] Evaluating Certified Randomized Smoothing (Cohen et al., 2019)...")
        smoother = CertifiedRandomizedSmoother(robust_net, sigma=0.04)
        cert_radii = []
        cert_correct = 0
        cert_sample_size = min(50, len(X_test_tensor))
        for i in range(cert_sample_size):
            c_pred, radius = smoother.certify(X_test_tensor[i:i+1], n0=15, n=60, alpha=0.005)
            cert_radii.append(radius)
            if c_pred == y_test[i]:
                cert_correct += 1
        certified_metrics = {
            "certified_accuracy": float(cert_correct / cert_sample_size),
            "mean_certified_l2_radius": float(np.mean(cert_radii)),
            "max_certified_l2_radius": float(np.max(cert_radii)),
            "samples_evaluated": cert_sample_size
        }

        # 8. Explanation Stability Evaluation
        print("[*] Evaluating XAI Stability under Adversarial Perturbation...")
        # Perturb with PGD
        from adv_xcmd.attacks.pgd import PGDAttack
        pgd = PGDAttack(baseline_net, epsilon=0.15, steps=10, device=self.device)
        X_adv_pgd = pgd.generate(X_test_tensor, y_test_tensor)

        eval_subset_size = min(100, len(X_test_tensor))
        X_sub = X_test_tensor[:eval_subset_size]
        X_adv_sub = X_adv_pgd[:eval_subset_size]

        ig_robust = IntegratedGradientsExplainer(robust_net, steps=25, device=self.device)
        r_attributions_clean = ig_robust.attribute(X_sub, target_class=1)
        r_attributions_adv = ig_robust.attribute(X_adv_sub, target_class=1)
        b_attributions_adv = ig_explainer.attribute(X_adv_sub, target_class=1)

        stability_eval = ExplanationStabilityEvaluator()
        b_stability = stability_eval.evaluate_batch_stability(
            X_test[:eval_subset_size], X_adv_sub.cpu().numpy(), b_attributions[:eval_subset_size], b_attributions_adv
        )
        r_stability = stability_eval.evaluate_batch_stability(
            X_test[:eval_subset_size], X_adv_sub.cpu().numpy(), r_attributions_clean, r_attributions_adv
        )

        # 9. Visualizations
        print("[*] Generating Benchmark Visualizations...")
        eps_list = [0.05, 0.15, 0.25]
        b_accs = [res["adversarial_accuracy"] for res in baseline_attack_results if "FGSM" in res["attack_name"]]
        r_accs = [res["adversarial_accuracy"] for res in robust_attack_results if "FGSM" in res["attack_name"]]
        
        fig_curve = self.visualizer.plot_robustness_curves(eps_list, b_accs, r_accs)
        
        attack_names = [res["attack_name"] for res in baseline_attack_results]
        b_asrs = [res["attack_success_rate"] for res in baseline_attack_results]
        r_asrs = [res["attack_success_rate"] for res in robust_attack_results]
        fig_asr = self.visualizer.plot_attack_comparison_bar(attack_names, b_asrs, r_asrs)

        # Explanation Masking Demo & DP Accounting
        masker = ExplanationMasker(dp_epsilon=2.0, clip_bound=0.50)
        sample_raw = b_attributions[0]
        prot_res = masker.get_protected_explanation(sample_raw)
        sample_prot = prot_res["protected_attributions"]
        privacy_accounting = prot_res["privacy_accounting"]
        top_indices = np.argsort(-np.abs(sample_raw))[:8]
        
        from adv_xcmd.data.pe_feature_extractor import FEATURE_NAMES
        top_feat_names = [FEATURE_NAMES[i] for i in top_indices]
        fig_xai = self.visualizer.plot_explanation_comparison(
            top_feat_names, [float(sample_raw[i]) for i in top_indices], [float(sample_prot[i]) for i in top_indices]
        )

        # Save preprocessor scaler
        preprocessor.save(os.path.join(self.output_dir, "scaler.pkl"))

        # Consolidate Report
        report = {
            "dataset_metadata": {
                "name": "Statistical EMBER/BODMAS-Calibrated Benchmark Distribution v2",
                "overlap_profile": "Continuous realistic bimodal distributions across 55 static PE dimensions",
                "samples_total": n_samples,
                "test_samples": len(X_test)
            },
            "baseline": {
                "clean_metrics": baseline_clean,
                "attacks": baseline_attack_results,
                "explanation_stability": b_stability
            },
            "robust": {
                "clean_metrics": robust_clean,
                "attacks": robust_attack_results,
                "explanation_stability": r_stability,
                "certified_robustness": certified_metrics
            },
            "differential_privacy": privacy_accounting,
            "figures": {
                "robustness_curve": fig_curve,
                "attack_comparison": fig_asr,
                "explanation_protection": fig_xai
            }
        }

        report_json_path = os.path.join(self.output_dir, "benchmark_report.json")
        with open(report_json_path, "w") as f:
            json.dump(report, f, indent=4)

        print(f"[+] Benchmark completed successfully! Report saved to {report_json_path}")
        return report
