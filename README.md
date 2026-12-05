# ADV-XCMD: Adversarial Robustness in Explainable Cross-Platform Malware Detection

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/pytest-29%20passed%20(100%25)-success.svg)]()
[![Platform](https://img.shields.io/badge/Cross--Platform-Windows%20PE%20%2B%20Android%20APK-purple.svg)]()
[![Privacy](https://img.shields.io/badge/Differential%20Privacy-(ε,%20δ)--DP-brightgreen.svg)]()

ADV-XCMD is an adversarially hardened, explainable cross-platform malware detection framework extending the original XC-MD research architecture. It integrates verified real preprocessed datasets (Windows EMBER 2018 and Android CICMalDroid 2020), enforces physical domain feasibility constraints, benchmarks 5 adversarial attack models, hardens classifiers via min-max adversarial training, quantifies XAI explanation stability, and guarantees formal differential privacy for released attributions.

---

## 🚀 Key Highlights & Research Contributions

1. **Dual-Platform Architecture:**
   - **Windows PE (EMBER 2018):** 60,000 verified samples (48,000 train / 12,000 test), 100 selected static PE features.
   - **Android APK (CICMalDroid 2020):** 17,935 verified samples (15,615 train / 2,320 test across 5 classes: Adware, Banking, SMS, Riskware, Benign), 100 system call frequency features.
2. **Strict Physical Domain Feasibility Projectors:**
   - **Windows PE:** Freezes 3 critical header/machine flags (`F680`, `F682`, `F692`) to prevent PE loader parse errors; enforces non-decreasing monotonicity on 28 additive sizing metrics.
   - **Android APK:** Freezes 20 core kernel system calls (`execve`, `mprotect`, `clone`, `isAdminActive`, etc.) to prevent app termination; enforces monotonic padding on 23 filesystem/network APIs.
3. **Robust Adversarial Defenses:**
   - Mitigates evasion attacks via min-max robust optimization and randomized smoothing.
   - Reduces Attack Success Rate (ASR) by up to **+60.56%** on Windows (FGSM $\epsilon=0.25$) and **+66.61%** on Android (FGSM $\epsilon=0.15$).
4. **Explainable AI (XAI) & Attribution Stability:**
   - Axiomatic Integrated Gradients and TreeExplainer SHAP.
   - Quantified explanation stability under attack (Mean Cosine Similarity: 0.7959 Windows, 0.6469 Android).
5. **Differential Privacy (XAI DP):**
   - Norm-bounded attribution vector clipping ($C=0.50$) with calibrated Laplace/Gaussian noise.
   - Stateful multi-query composition tracking via Dwork's Advanced Composition Theorem.
   - **Scientific Scope:** Strictly protects released explanation vectors against reconstruction and gradient inversion; does not claim training-dataset-level DP.
6. **Full-Featured Dashboard & Test Suite:**
   - Interactive Streamlit threat intelligence console with real-time attack simulation.
   - 29/29 automated unit and integration tests passing (100% pass rate).
   - Formatted DBUU academic project report (`.docx` and `.md`).

---

## 📊 Real Benchmark Performance

### Clean Baseline Models (Held-Out Test Sets):
| Platform | Model | Accuracy | Macro-F1 | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: |
| **Windows PE** | Random Forest | 94.20% | 0.9420 | 0.9883 |
| **Windows PE** | XGBoost | 95.53% | 0.9553 | 0.9913 |
| **Windows PE** | Stacking Ensemble | 95.27% | 0.9527 | 0.9903 |
| **Windows PE** | Deep Neural Net Baseline | 90.47% | 0.9046 | 0.9710 |
| **Windows PE** | Deep Neural Net Robust | 90.87% | 0.9086 | 0.9696 |
| **Android APK** | Random Forest (5-Class) | 94.05% | 0.9280 | 0.9947 |
| **Android APK** | XGBoost (5-Class) | 94.22% | 0.9310 | 0.9945 |
| **Android APK** | Stacking Ensemble (5-Class) | 94.09% | 0.9303 | 0.9925 |
| **Android APK** | Deep Neural Net Baseline | 80.69% | 0.7867 | 0.9425 |
| **Android APK** | Deep Neural Net Robust | 75.86% | 0.7364 | 0.9181 |

### Adversarial Evasion & Defense Summary:
| Platform | Threat Model | Baseline AuA | Baseline ASR | Robust AuA | Robust ASR | ASR Reduction |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Windows PE** | FGSM (feasible, $\epsilon=0.15$) | 66.00% | 33.80% | 81.80% | 11.30% | **+22.50%** |
| **Windows PE** | FGSM (feasible, $\epsilon=0.25$) | 39.40% | 80.56% | 76.00% | 20.00% | **+60.56%** |
| **Windows PE** | PGD (feasible, $\epsilon=0.50$) | 6.00% | 92.59% | 54.00% | 43.04% | **+49.55%** |
| **Windows PE** | Black-Box Transfer ($\epsilon=0.50$) | 36.60% | 76.85% | 70.60% | 25.22% | **+51.63%** |
| **Android APK** | FGSM (feasible, $\epsilon=0.05$) | 45.40% | 50.60% | 71.20% | 5.84% | **+44.76%** |
| **Android APK** | FGSM (feasible, $\epsilon=0.15$) | 21.00% | 81.55% | 64.40% | 14.94% | **+66.61%** |
| **Android APK** | PGD (feasible, $\epsilon=0.15$) | 19.20% | 83.63% | 60.80% | 20.13% | **+63.50%** |
| **Android APK** | XAI-Guided (Top-10, mag=1.00) | 63.60% | 27.68% | 70.60% | 8.44% | **+19.24%** |
| **Android APK** | Black-Box Transfer ($\epsilon=0.50$) | 14.80% | 86.01% | 39.00% | 55.84% | **+30.17%** |

---

## 📁 Repository Directory Structure

```text
ADV-XCMD/
├── data/
│   ├── ember/                # EMBER 2018 (60,000 samples, 100 features)
│   ├── maldroid/             # CICMalDroid 2020 (17,935 samples, 100 features)
│   ├── metadata/             # Top feature names & schemas
│   ├── real_data_loader.py   # Isolated real dataset loader
│   └── windows_100_constraints.py
├── preprocessing/            # Feature standardization & isolation
├── models/
│   ├── xcmd_100_net.py       # Baseline and robust PyTorch architectures
│   └── unified_trainer.py    # Training & evaluation coordinator
├── attacks/
│   ├── attacks_100.py        # FGSM, PGD, Adaptive PGD, XAI, Black-Box Transfer
│   └── unified_attack_runner.py
├── defenses/
│   └── feasible_projector_100.py # Tensor domain feasibility projectors
├── explainability/
│   ├── xai_engine.py         # Axiomatic Integrated Gradients
│   └── stability_metrics.py  # Cosine similarity, Top-k Jaccard, Spearman
├── privacy/
│   └── explanation_masker.py # Differential privacy & stateful accountant
├── dashboard/
│   └── app.py                # Streamlit Threat Intelligence Dashboard
├── tests/                    # 29 PyTest automated unit & integration tests
├── reports/
│   ├── phase3/               # Experimental CSV & JSON evaluations
│   ├── tables/               # Formatted comparison tables
│   ├── figures/              # Generated plots and diagrams
│   ├── ADV_XCMD_Academic_Report.docx  # Formatted DBUU Academic Report
│   └── ADV_XCMD_Final_Research_Report.md
├── checkpoints/              # Serialized *.pt and *.pkl weights
├── main.py                   # Unified CLI entrypoint
├── requirements.txt
└── IMPLEMENTATION_PROGRESS.md
```

---

## 🛠️ Installation & Execution

### 1. Requirements Setup
```bash
pip install -r adv_xcmd/requirements.txt
```

### 2. Run Complete Pipeline (Training & Attacks)
```bash
python -m adv_xcmd.main --mode all
```

### 3. Run Automated Tests
```bash
pytest adv_xcmd/tests -v -p no:cacheprovider
```

### 4. Launch Interactive Streamlit Dashboard
```bash
streamlit run adv_xcmd/dashboard/app.py
```
Or execute the shortcut script:
```bash
adv_xcmd/run_dashboard.bat
```

---

## 📜 Academic Attribution & Reference
If referencing this research, please cite:
> A. Aggarwal, *"ADV-XCMD: Adversarial Robustness in Explainable Cross-Platform Malware Detection,"* Dissertation Report, Department of Computer Science & Engineering, Dev Bhoomi Uttarakhand University (DBUU), Dehradun, 2026.
