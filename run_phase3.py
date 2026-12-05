"""Phase 3 Adversarial Attack and Defence Evaluation Runner on Real 100-Feature Datasets.
Executes complete attack batteries against Windows PE and Android APK classifiers:
1. FGSM (Fast Gradient Sign Method) at multiple epsilons (0.05, 0.15, 0.25, 0.50, 1.00) under feasible domain projection
2. PGD (Projected Gradient Descent) with feasible perturbation projection
3. Adaptive White-Box PGD (unconstrained threat model / theoretical upper bound)
4. Explanation-Guided Attacks (targeting top influential features from Integrated Gradients)
5. Black-Box Transfer Attacks (surrogate-to-target evasion)
6. XAI Explanation Stability Evaluation (Cosine similarity, Top-k Jaccard, Spearman correlation, Attribution change)
7. Differential Privacy explanation protection and budget accounting
"""

import os
import sys
import json
import time
import joblib
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from adv_xcmd.data.real_data_loader import RealDataIntegrationLayer
from adv_xcmd.models.xcmd_100_net import (
    Windows100BaselineNet, Windows100RobustNet,
    Android100BaselineNet, Android100RobustNet
)
from adv_xcmd.explainer.xai_engine import IntegratedGradientsExplainer
from adv_xcmd.explainer.stability_metrics import ExplanationStabilityEvaluator
from adv_xcmd.explainer.explanation_masker import ExplanationMasker, PrivacyAccountant
from adv_xcmd.attacks.unified_attack_runner import UnifiedAttackRunner


def run_phase3_evaluation(
    reports_dir: str = "adv_xcmd/reports",
    output_dir: str = "adv_xcmd/reports/phase3",
    max_eval_samples: int = 500,
    random_seed: int = 42
):
    os.makedirs(output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Starting Phase 3 Adversarial Attacks Evaluation on {device.upper()}...")

    loader = RealDataIntegrationLayer()
    stability_evaluator = ExplanationStabilityEvaluator()

    # ---------------------------------------------------------
    # 1. WINDOWS PE EVALUATION (REAL EMBER 100 FEATURES)
    # ---------------------------------------------------------
    print("\n" + "="*70)
    print("[*] EXECUTING WINDOWS PE ATTACK BATTERY (REAL EMBER 2018)")
    print("="*70)

    _, _, X_win_te, y_win_te, meta_win = loader.load_windows_100_data(max_test_samples=max_eval_samples)
    print(f"[+] Loaded {len(X_win_te)} held-out real Windows test samples.")

    scaler_win = joblib.load(os.path.join(reports_dir, "windows_scaler.pkl"))
    X_win_te_scaled = scaler_win.transform(X_win_te)

    win_base = Windows100BaselineNet(input_dim=100, num_classes=2).to(device)
    win_rob = Windows100RobustNet(input_dim=100, num_classes=2, smoothing_sigma=0.03).to(device)
    win_base.load_state_dict(torch.load(os.path.join(reports_dir, "weights_windows_base.pt"), map_location=device))
    win_rob.load_state_dict(torch.load(os.path.join(reports_dir, "weights_windows_robust.pt"), map_location=device))

    X_win_t = torch.tensor(X_win_te_scaled, dtype=torch.float32).to(device)
    y_win_t = torch.tensor(y_win_te, dtype=torch.long).to(device)

    # Compute explanations on test samples
    ig_win = IntegratedGradientsExplainer(win_base, steps=25, device=device)
    win_clean_attr = ig_win.attribute(X_win_t, target_class=1)
    win_benign_ref = np.mean(X_win_te_scaled[y_win_te == 0], axis=0) if np.sum(y_win_te == 0) > 0 else np.zeros(100)

    win_runner = UnifiedAttackRunner(platform="windows", device=device)
    win_base_attacks = win_runner.run_attack_battery(win_base, X_win_t, y_win_t, win_clean_attr, win_benign_ref, surrogate_model=win_rob)
    win_rob_attacks = win_runner.run_attack_battery(win_rob, X_win_t, y_win_t, win_clean_attr, win_benign_ref, surrogate_model=win_base)

    # ---------------------------------------------------------
    # 2. ANDROID APK EVALUATION (REAL CICMALDROID 100 FEATURES)
    # ---------------------------------------------------------
    print("\n" + "="*70)
    print("[*] EXECUTING ANDROID APK ATTACK BATTERY (REAL CICMALDROID 2020, 5-CLASS)")
    print("="*70)

    _, _, X_and_te, y_and_te, meta_and = loader.load_android_100_data(max_test_samples=max_eval_samples)
    print(f"[+] Loaded {len(X_and_te)} held-out real Android test samples.")

    scaler_and = joblib.load(os.path.join(reports_dir, "android_scaler.pkl"))
    X_and_te_scaled = scaler_and.transform(X_and_te)

    and_base = Android100BaselineNet(input_dim=100, num_classes=5).to(device)
    and_rob = Android100RobustNet(input_dim=100, num_classes=5, smoothing_sigma=0.03).to(device)
    and_base.load_state_dict(torch.load(os.path.join(reports_dir, "weights_android_base.pt"), map_location=device))
    and_rob.load_state_dict(torch.load(os.path.join(reports_dir, "weights_android_robust.pt"), map_location=device))

    X_and_t = torch.tensor(X_and_te_scaled, dtype=torch.float32).to(device)
    y_and_t = torch.tensor(y_and_te, dtype=torch.long).to(device)

    # For Android: attribute towards malware (target_class=0: Adware or respective label)
    ig_and = IntegratedGradientsExplainer(and_base, steps=25, feature_names=meta_and["feature_names"], device=device)
    and_clean_attr = ig_and.attribute(X_and_t, target_class=0)
    and_benign_ref = np.mean(X_and_te_scaled[y_and_te == 4], axis=0) if np.sum(y_and_te == 4) > 0 else np.zeros(100)

    and_runner = UnifiedAttackRunner(platform="android", device=device)
    and_base_attacks = and_runner.run_attack_battery(and_base, X_and_t, y_and_t, and_clean_attr, and_benign_ref, surrogate_model=and_rob)
    and_rob_attacks = and_runner.run_attack_battery(and_rob, X_and_t, y_and_t, and_clean_attr, and_benign_ref, surrogate_model=and_base)

    # ---------------------------------------------------------
    # 3. EXPLANATION STABILITY EVALUATION (XAI UNDER ATTACK)
    # ---------------------------------------------------------
    print("\n[*] Evaluating Explanation Stability under PGD and FGSM...")
    from adv_xcmd.attacks.attacks_100 import PGD100
    pgd_win = PGD100(win_base, platform="windows", epsilon=0.50, steps=15, feasible=True, device=device)
    X_win_adv_t = pgd_win.generate(X_win_t, y_win_t)
    win_adv_attr = ig_win.attribute(X_win_adv_t, target_class=1)

    win_stability = stability_evaluator.evaluate_batch_stability(
        X_win_te_scaled, X_win_adv_t.cpu().numpy(), win_clean_attr, win_adv_attr, k=5
    )

    pgd_and = PGD100(and_base, platform="android", epsilon=0.50, steps=15, feasible=True, device=device)
    X_and_adv_t = pgd_and.generate(X_and_t, y_and_t)
    and_adv_attr = ig_and.attribute(X_and_adv_t, target_class=0)

    and_stability = stability_evaluator.evaluate_batch_stability(
        X_and_te_scaled, X_and_adv_t.cpu().numpy(), and_clean_attr, and_adv_attr, k=5
    )

    # ---------------------------------------------------------
    # 4. DIFFERENTIAL PRIVACY PRIVACY-UTILITY TRADE-OFF
    # ---------------------------------------------------------
    print("\n[*] Computing Differential Privacy Privacy-Utility Trade-off Curves...")
    dp_tradeoffs = []
    epsilons = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
    for eps in epsilons:
        masker = ExplanationMasker(dp_epsilon=eps, clip_bound=0.50, platform="windows")
        protected = masker.apply_noise(win_clean_attr[:50])
        stab = stability_evaluator.evaluate_batch_stability(
            X_win_te_scaled[:50], X_win_te_scaled[:50], win_clean_attr[:50], protected, k=5
        )
        dp_tradeoffs.append({
            "epsilon": eps,
            "cosine_similarity": round(stab["mean_cosine_similarity"], 4),
            "top5_jaccard": round(stab.get("mean_top5_jaccard", 0.0), 4),
            "top10_jaccard": round(stab.get("mean_top10_jaccard", 0.0), 4),
            "spearman_correlation": round(stab["mean_spearman_rank_correlation"], 4),
            "laplace_scale": round(masker.noise_scale, 4)
        })

    # ---------------------------------------------------------
    # 5. CONSOLIDATE RESULTS & EXPORT
    # ---------------------------------------------------------
    consolidated = {
        "metadata": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "windows_dataset": meta_win,
            "android_dataset": meta_and,
            "num_evaluated_samples": max_eval_samples,
            "is_real_dataset": True
        },
        "windows": {
            "baseline_attacks": win_base_attacks,
            "robust_attacks": win_rob_attacks,
            "explanation_stability": win_stability
        },
        "android": {
            "baseline_attacks": and_base_attacks,
            "robust_attacks": and_rob_attacks,
            "explanation_stability": and_stability
        },
        "differential_privacy_tradeoff": dp_tradeoffs
    }

    # Save JSON report
    json_path = os.path.join(output_dir, "phase3_attack_evaluation.json")
    with open(json_path, "w") as f:
        json.dump(consolidated, f, indent=4)

    # Save Comparative CSV Table
    rows = []
    for b_atk, r_atk in zip(win_base_attacks, win_rob_attacks):
        asr_red = round((b_atk["attack_success_rate"] - r_atk["attack_success_rate"]) * 100, 2)
        rows.append({
            "Platform": "Windows PE",
            "Attack": b_atk["attack"],
            "Feasible": b_atk["feasible"],
            "Baseline_AuA_%": round(b_atk["accuracy_under_attack"] * 100, 2),
            "Baseline_ASR_%": round(b_atk["attack_success_rate"] * 100, 2),
            "Robust_AuA_%": round(r_atk["accuracy_under_attack"] * 100, 2),
            "Robust_ASR_%": round(r_atk["attack_success_rate"] * 100, 2),
            "ASR_Reduction_%": asr_red,
            "Mean_L2": b_atk["mean_l2_perturbation"]
        })

    for b_atk, r_atk in zip(and_base_attacks, and_rob_attacks):
        asr_red = round((b_atk["attack_success_rate"] - r_atk["attack_success_rate"]) * 100, 2)
        rows.append({
            "Platform": "Android APK",
            "Attack": b_atk["attack"],
            "Feasible": b_atk["feasible"],
            "Baseline_AuA_%": round(b_atk["accuracy_under_attack"] * 100, 2),
            "Baseline_ASR_%": round(b_atk["attack_success_rate"] * 100, 2),
            "Robust_AuA_%": round(r_atk["accuracy_under_attack"] * 100, 2),
            "Robust_ASR_%": round(r_atk["attack_success_rate"] * 100, 2),
            "ASR_Reduction_%": asr_red,
            "Mean_L2": b_atk["mean_l2_perturbation"]
        })

    csv_path = os.path.join(output_dir, "attack_comparison_table.csv")
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    print("\n" + "="*70)
    print(f"[+] PHASE 3 EVALUATION COMPLETE! Saved to:")
    print(f"    - {json_path}")
    print(f"    - {csv_path}")
    print("="*70)

    return consolidated


if __name__ == "__main__":
    run_phase3_evaluation()
