"""Visualization Module for Adv-XCMD.
Generates publication-quality charts:
1. Robustness Curves (Epsilon vs Accuracy)
2. Attack Success Rate Comparison (Baseline vs Robust)
3. Explanation Attribution Comparison (Raw vs Protected XAI)
4. Confusion Matrices
"""

import os
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import numpy as np


class BenchmarkVisualizer:
    """Renders and saves benchmark evaluation plots."""

    def __init__(self, output_dir: str = "adv_xcmd/reports/figures"):
        self.output_dir = output_dir
        try:
            os.makedirs(output_dir, exist_ok=True)
        except OSError:
            pass
        # Clean modern style
        plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

    def plot_robustness_curves(
        self,
        epsilons: List[float],
        baseline_accs: List[float],
        robust_accs: List[float],
        save_name: str = "robustness_curve.png"
    ) -> str:
        """Plots Detection Accuracy vs. Perturbation Epsilon."""
        plt.figure(figsize=(8, 5))
        plt.plot(epsilons, [a * 100 for a in baseline_accs], 'o--', color='#e53935', label='Baseline XC-MD', linewidth=2.5, markersize=7)
        plt.plot(epsilons, [a * 100 for a in robust_accs], 's-', color='#1e88e5', label='Robust Adv-XCMD (Ours)', linewidth=2.5, markersize=7)
        
        plt.title("Adversarial Evasion Robustness Curve", fontsize=14, fontweight='bold', pad=12)
        plt.xlabel("Adversarial Perturbation Budget (ε)", fontsize=12)
        plt.ylabel("Malware Detection Accuracy (%)", fontsize=12)
        plt.ylim(0, 105)
        plt.legend(fontsize=11, loc='lower left')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        
        path = os.path.join(self.output_dir, save_name)
        plt.savefig(path, dpi=300)
        plt.close()
        return path

    def plot_attack_comparison_bar(
        self,
        attack_names: List[str],
        baseline_asrs: List[float],
        robust_asrs: List[float],
        save_name: str = "attack_success_rate.png"
    ) -> str:
        """Plots Attack Success Rate (ASR) comparison bar chart."""
        x = np.arange(len(attack_names))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(9, 5.5))
        rects1 = ax.bar(x - width/2, [asr * 100 for asr in baseline_asrs], width, label='Baseline XC-MD', color='#ef5350')
        rects2 = ax.bar(x + width/2, [asr * 100 for asr in robust_asrs], width, label='Robust Adv-XCMD (Ours)', color='#42a5f5')
        
        ax.set_ylabel('Attack Success Rate (%) [Lower is Better]', fontsize=12)
        ax.set_title('Adversarial Evasion Success Rate Across Attack Vectors', fontsize=14, fontweight='bold', pad=12)
        ax.set_xticks(x)
        ax.set_xticklabels(attack_names, fontsize=10, rotation=15, ha='right')
        ax.legend(fontsize=11)
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        
        # Label values
        for rect in rects1:
            h = rect.get_height()
            ax.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)
        for rect in rects2:
            h = rect.get_height()
            ax.annotate(f'{h:.1f}%', xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')
                        
        plt.tight_layout()
        path = os.path.join(self.output_dir, save_name)
        plt.savefig(path, dpi=300)
        plt.close()
        return path

    def plot_explanation_comparison(
        self,
        features: List[str],
        raw_attributions: List[float],
        protected_attributions: List[float],
        save_name: str = "explanation_protection.png"
    ) -> str:
        """Plots Raw Attributions vs Protected / Masked Attributions."""
        y_pos = np.arange(len(features))
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
        
        ax1.barh(y_pos, raw_attributions, color='#e57373', alpha=0.85)
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(features, fontsize=10)
        ax1.invert_yaxis()
        ax1.set_xlabel('Raw Feature Importance (Leaked)', fontsize=11)
        ax1.set_title('Naive XAI (Vulnerable to Gradient Evasion)', fontsize=12, fontweight='bold')
        ax1.grid(axis='x', linestyle='--', alpha=0.6)
        
        ax2.barh(y_pos, protected_attributions, color='#64b5f6', alpha=0.85)
        ax2.set_xlabel('Protected Importance (Laplace Masked)', fontsize=11)
        ax2.set_title('Adv-XCMD Protected Explanations', fontsize=12, fontweight='bold')
        ax2.grid(axis='x', linestyle='--', alpha=0.6)
        
        plt.suptitle("Explainability Defense: Raw vs. Protected Attributions", fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        path = os.path.join(self.output_dir, save_name)
        plt.savefig(path, dpi=300)
        plt.close()
        return path
