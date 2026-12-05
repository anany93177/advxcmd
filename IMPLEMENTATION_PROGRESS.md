# ADV-XCMD: Implementation Progress Log & Technical Evidence

**Project Title:** Adversarial Robustness in Explainable Cross-Platform Malware Detection (ADV-XCMD)  
**Parent Implementation:** Original XC-MD Framework (`XAI/` preserved verbatim, read-only)  
**Dataset Provenance:** 100% Real Preprocessed Datasets (Windows EMBER 2018: 60,000 samples, 100 features; Android CICMalDroid 2020: 17,935 samples, 100 features, 5 classes)  
**Status:** Phases 1 to 5 Complete (Models Trained, Attacks & Defenses Evaluated, XAI Stability & Differential Privacy Verified, Interactive Dashboard Built, Automated Test Suite Passed)

---

## 1. Verified Dataset Dimensions & Provenance

### Windows PE (EMBER 2018 — XC-MD 100 Selected Representation)
- **Source Location:** `XAI/datasets/ember/XC_MD_Project/preprocessing/`
- **Total Samples:** 60,000 (Train: 48,000, Held-Out Test: 12,000)
- **Feature Dimension:** 100 selected PE features
- **Class Balance:** Exactly 50.0% Benign (0.0), 50.0% Malware (1.0)
- **Adversarial Constraint Partition:**
  - Manipulable: 97 features (byte entropy, byte histograms, benign import padding, slack spaces)
  - Frozen (Non-Manipulable): 3 features (`F680`, `F682`, `F692` — COFF characteristics and machine types that break PE loader if altered)
  - Additive Monotonic: 28 features (sizing metrics, string statistics, and export padding that adversaries can only append)

### Android APK (CICMalDroid 2020 — XC-MD 100 Selected Representation)
- **Source Location:** `XAI/datasets/preprocessed/`
- **Total Samples:** 17,935 (Train: 15,615 balanced across 5 classes; Held-Out Test: 2,320)
- **Feature Dimension:** 100 normalized system call frequency features
- **Classes:** 5-Class Multiclass (0: Adware, 1: Banking Malware, 2: SMS Malware, 3: Riskware, 4: Benign)
- **Adversarial Constraint Partition:**
  - Manipulable: 80 features (benign syscall padding, ambient clock queries)
  - Frozen: 20 features (critical kernel execution syscalls and permissions: `execve`, `mprotect`, `clone`, `isAdminActive`, `getDeviceId`, etc.)
  - Additive Monotonic: 23 features (filesystem and network query padding)

---

## 2. Baseline & Robust Model Performance on Real Held-Out Test Sets

| Platform | Model Architecture | Accuracy | Macro-F1 | ROC-AUC | Status |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Windows PE** | Random Forest (XC-MD Pretrained) | 94.20% | 0.9420 | 0.9883 | Verified Real Test |
| **Windows PE** | XGBoost (XC-MD Pretrained) | 95.53% | 0.9553 | 0.9913 | Verified Real Test |
| **Windows PE** | Stacking Ensemble (RF + XGB + Deep) | 95.27% | 0.9527 | 0.9903 | Verified Real Test |
| **Windows PE** | Deep Neural Net Baseline (`Windows100BaselineNet`) | 90.47% | 0.9046 | 0.9710 | Verified Real Test |
| **Windows PE** | Deep Neural Net Robust (`Windows100RobustNet`) | 90.87% | 0.9086 | 0.9696 | Adv Trained (PGD-5) |
| **Android APK** | Random Forest (XC-MD Pretrained, 5-class) | 94.05% | 0.9280 | 0.9947 | Verified Real Test |
| **Android APK** | XGBoost (XC-MD Pretrained, 5-class) | 94.22% | 0.9310 | 0.9945 | Verified Real Test |
| **Android APK** | Stacking Ensemble (RF + XGB + Deep, 5-class) | 94.09% | 0.9303 | 0.9925 | Verified Real Test |
| **Android APK** | Deep Neural Net Baseline (`Android100BaselineNet`) | 80.69% | 0.7867 | 0.9425 | Verified Real Test |
| **Android APK** | Deep Neural Net Robust (`Android100RobustNet`) | 75.86% | 0.7364 | 0.9181 | Adv Trained (PGD-5) |

---

## 3. Adversarial Attack Battery & Defense Evaluation (Real Test Set)

### Windows PE Attacks (100 Features):
| Attack Vector | Baseline AuA | Baseline ASR | Robust AuA | Robust ASR | ASR Reduction | Mean $L_2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Clean Reference | 90.47% | 0.00% | 90.87% | 0.00% | — | 0.0000 |
| Feasible FGSM ($\epsilon=0.05$) | 83.60% | 8.80% | 89.00% | 2.17% | **+6.63%** | 0.4579 |
| Feasible FGSM ($\epsilon=0.15$) | 66.00% | 33.80% | 81.80% | 11.30% | **+22.50%** | 1.3737 |
| Feasible FGSM ($\epsilon=0.25$) | 39.40% | 80.56% | 76.00% | 20.00% | **+60.56%** | 2.2895 |
| Feasible FGSM ($\epsilon=0.50$) | 13.80% | 89.81% | 63.20% | 31.74% | **+58.07%** | 4.5791 |
| Feasible FGSM ($\epsilon=1.00$) | 0.00% | 100.00% | 27.80% | 60.00% | **+40.00%** | 9.1581 |
| Feasible PGD ($\epsilon=0.15$, 20 steps) | 64.00% | 36.11% | 80.80% | 12.61% | **+23.50%** | 1.3445 |
| Feasible PGD ($\epsilon=0.50$, 20 steps) | 6.00% | 92.59% | 54.00% | 43.04% | **+49.55%** | 4.2106 |
| Feasible PGD ($\epsilon=1.00$, 20 steps) | 0.00% | 100.00% | 9.80% | 85.22% | **+14.78%** | 8.2782 |
| Adaptive PGD (Unconstrained, $\epsilon=0.25$) | 24.20% | 86.57% | 64.60% | 37.39% | **+49.18%** | 2.3790 |
| Adaptive PGD (Unconstrained, $\epsilon=0.50$) | 0.20% | 100.00% | 25.20% | 83.48% | **+16.52%** | 4.5871 |
| Adaptive PGD (Unconstrained, $\epsilon=1.00$) | 0.00% | 100.00% | 0.00% | 100.00% | 0.00% | 9.1657 |
| XAI-Guided Attack (Top-5, mag=0.35) | 91.20% | 0.00% | 91.80% | 0.00% | 0.00% | 0.5777 |
| XAI-Guided Attack (Top-10, mag=1.00) | 89.00% | 3.24% | 90.20% | 1.30% | **+1.94%** | 2.5492 |
| Black-Box Feasible Transfer ($\epsilon=0.50$) | 36.60% | 76.85% | 70.60% | 25.22% | **+51.63%** | 2.5000 |

### Android APK Attacks (100 Features, 5-Class):
| Attack Vector | Baseline AuA | Baseline ASR | Robust AuA | Robust ASR | ASR Reduction | Mean $L_2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Clean Reference | 80.69% | 0.00% | 75.86% | 0.00% | — | 0.0000 |
| Feasible FGSM ($\epsilon=0.05$) | 45.40% | 50.60% | 71.20% | 5.84% | **+44.76%** | 0.4141 |
| Feasible FGSM ($\epsilon=0.15$) | 21.00% | 81.55% | 64.40% | 14.94% | **+66.61%** | 1.2422 |
| Feasible FGSM ($\epsilon=0.25$) | 13.40% | 88.39% | 50.40% | 36.04% | **+52.35%** | 2.0704 |
| Feasible FGSM ($\epsilon=0.50$) | 6.00% | 94.05% | 26.40% | 67.53% | **+26.52%** | 4.1408 |
| Feasible PGD ($\epsilon=0.15$, 20 steps) | 19.20% | 83.63% | 60.80% | 20.13% | **+63.50%** | 1.2020 |
| Feasible PGD ($\epsilon=0.50$, 20 steps) | 3.80% | 96.73% | 16.20% | 82.14% | **+14.59%** | 3.8589 |
| Adaptive PGD (Unconstrained, $\epsilon=0.25$) | 7.40% | 93.15% | 10.80% | 87.66% | **+5.49%** | 2.3634 |
| Adaptive PGD (Unconstrained, $\epsilon=0.50$) | 1.20% | 99.11% | 3.60% | 95.13% | **+3.98%** | 4.6563 |
| XAI-Guided Attack (Top-5, mag=0.70) | 72.60% | 16.37% | 73.40% | 4.87% | **+11.50%** | 1.1676 |
| XAI-Guided Attack (Top-10, mag=1.00) | 63.60% | 27.68% | 70.60% | 8.44% | **+19.24%** | 2.4791 |
| Black-Box Feasible Transfer ($\epsilon=0.50$) | 14.80% | 86.01% | 39.00% | 55.84% | **+30.17%** | 2.5000 |

---

## 4. Explainable AI & Differential Privacy Verification

### Explanation Stability Under Attack:
- **Windows PE:** Mean Cosine Similarity = **0.7959**, Top-5 Jaccard Overlap = **0.4962**, Spearman Rank Correlation = **0.6880**, Mean Sensitivity = **0.2335**.
- **Android APK:** Mean Cosine Similarity = **0.6469**, Top-5 Jaccard Overlap = **0.3351**, Spearman Rank Correlation = **0.4707**, Mean Sensitivity = **0.4189**.

### Differential Privacy Accounting (Explanation Release Protection):
- Formal $( \epsilon, \delta )$-DP implemented on explanation attribution vectors with sensitivity $\Delta_1 = 2 \cdot C_{clip}$.
- Multi-query stateful tracking using Advanced Composition Theorem: $\epsilon' = \sqrt{2k\ln(1/\delta)}\bar{\epsilon} + k\bar{\epsilon}(e^{\bar{\epsilon}}-1)$.
- Evaluated Privacy-Utility Trade-off curve across $\epsilon \in [0.1, 10.0]$:
  - $\epsilon = 0.1$: Laplace scale $b = 10.0$, High Privacy, Cosine Similarity $\approx 0.0001$.
  - $\epsilon = 1.0$: Laplace scale $b = 1.0$, Balanced Privacy, Cosine Similarity $\approx 0.052$.
  - $\epsilon = 10.0$: Laplace scale $b = 0.1$, High Utility, preserved top feature attribution rankings.
- **Scientific Disclaimer:** Differential privacy is applied strictly at the explanation vector release layer to thwart reconstruction attacks. No unsupported claims of model-training DP or dataset-level DP are made.

---

## 5. Artifact Verification
- Checkpoints saved: `adv_xcmd/reports/weights_windows_base.pt`, `weights_windows_robust.pt`, `weights_android_base.pt`, `weights_android_robust.pt`, `windows_rf.pkl`, `windows_xgb.pkl`, `android_rf.pkl`, `android_xgb.pkl`, `windows_scaler.pkl`, `android_scaler.pkl`.
- Full evaluation reports: `adv_xcmd/reports/phase3/phase3_attack_evaluation.json`, `attack_comparison_table.csv`.
