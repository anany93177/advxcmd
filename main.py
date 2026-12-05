"""ADV-XCMD: Adversarial Robustness in Explainable Cross-Platform Malware Detection.
Main CLI Entrypoint for training, adversarial benchmarking, and dashboard deployment.
"""

import argparse
import subprocess
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from adv_xcmd.train_phase2 import main as run_training
from adv_xcmd.run_phase3 import run_phase3_evaluation


def run_dashboard():
    dashboard_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "dashboard", "app.py"))
    print(f"[*] Launching Streamlit Threat Intelligence Dashboard from {dashboard_path}...")
    subprocess.run(["streamlit", "run", dashboard_path])


def main():
    parser = argparse.ArgumentParser(description="ADV-XCMD: Cross-Platform Adversarial Robustness Engine")
    parser.add_argument(
        "--mode",
        choices=["train", "attack", "dashboard", "all"],
        default="all",
        help="Execution mode: train, attack, dashboard, or all"
    )
    args = parser.parse_args()

    if args.mode == "train":
        print("[*] Running Phase 2 Training on Real EMBER and CICMalDroid 100-Feature Datasets...")
        run_training()
    elif args.mode == "attack":
        print("[*] Running Phase 3 Adversarial Attack Battery & Robustness Evaluation...")
        run_phase3_evaluation()
    elif args.mode == "dashboard":
        run_dashboard()
    elif args.mode == "all":
        print("[*] Running Full ADV-XCMD Research Pipeline...")
        run_training()
        run_phase3_evaluation()
        print("\n[+] Full pipeline completed successfully! Use --mode dashboard to launch GUI.")


if __name__ == "__main__":
    main()
