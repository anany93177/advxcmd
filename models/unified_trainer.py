"""Unified Model Training and Validation Engine for ADV-XCMD 100-Feature Pipelines.
Directly ingests real EMBER 2018 (100 features) and CICMalDroid 2020 (100 features).
Applies proper train-split-only scaling for deep neural network stability.
"""

import os
import json
import time
import joblib
from typing import Dict, Any, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from adv_xcmd.data.real_data_loader import RealDataIntegrationLayer
from adv_xcmd.explainer.xai_engine import TreeSHAPExplainer
from adv_xcmd.models.xcmd_100_net import (
    Windows100BaselineNet, Windows100RobustNet, Windows100CNN,
    Android100BaselineNet, Android100RobustNet
)
from adv_xcmd.attacks.attacks_100 import PGD100


class PlatformModelManager:
    """Manages 100-feature baseline and robust model lifecycle, training, validation, and serialization."""

    def __init__(self, output_dir: str = "adv_xcmd/reports", device: Optional[str] = None):
        self.output_dir = output_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        os.makedirs(self.output_dir, exist_ok=True)
        self.data_loader = RealDataIntegrationLayer()

    @staticmethod
    def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Calculates standard classification metrics and confusion matrix."""
        acc = float(accuracy_score(y_true, y_pred))
        prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
        rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
        f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

        auc = 0.5
        if y_prob is not None:
            try:
                if y_prob.ndim == 2 and y_prob.shape[1] == 2:
                    auc = float(roc_auc_score(y_true, y_prob[:, 1]))
                elif y_prob.ndim == 2 and y_prob.shape[1] > 2:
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

    def train_windows_models(
        self,
        n_samples: Optional[int] = None,
        max_train_samples: int = 12000,
        max_test_samples: int = 3000,
        epochs: int = 8,
        random_seed: int = 42
    ) -> Dict[str, Any]:
        """Loads real EMBER 100-feature dataset, fits isolated scaler on train only, trains PyTorch baseline and robust nets."""
        if n_samples is not None:
            max_train_samples = n_samples
            max_test_samples = max(20, n_samples // 4)
        print("\n" + "="*70)
        print("[*] TRAINING & EVALUATING WINDOWS PE 100-FEATURE MODELS (REAL EMBER 2018)")
        print("="*70)

        X_train, y_train, X_test, y_test, meta = self.data_loader.load_windows_100_data(
            max_train_samples=max_train_samples,
            max_test_samples=max_test_samples
        )
        print(f"[+] Loaded Windows EMBER Data: {X_train.shape[0]} train, {X_test.shape[0]} test samples, 100 features.")

        # Fit isolated scaler on train split ONLY
        scaler_win = StandardScaler()
        X_tr_scaled = scaler_win.fit_transform(X_train)
        X_te_scaled = scaler_win.transform(X_test)
        scaler_path = os.path.join(self.output_dir, "windows_scaler.pkl")
        joblib.dump(scaler_win, scaler_path)

        # 1. Random Forest Baseline
        rf_path = os.path.join(self.output_dir, "windows_rf.pkl")
        xcmd_rf_path = os.path.join(self.data_loader.ember_dir, "..", "models", "rf_model.pkl")
        rf = None
        if os.path.exists(xcmd_rf_path):
            try:
                rf = joblib.load(xcmd_rf_path)
                print("[+] Loaded pre-trained XC-MD Windows Random Forest.")
            except Exception:
                pass
        if rf is None:
            print("[*] Fitting Windows Random Forest Baseline...")
            rf = RandomForestClassifier(n_estimators=100, max_depth=16, random_state=random_seed, n_jobs=-1)
            rf.fit(X_train, y_train)
        joblib.dump(rf, rf_path)

        rf_preds = rf.predict(X_test)
        rf_probs = rf.predict_proba(X_test)
        rf_metrics = self.compute_metrics(y_test, rf_preds, rf_probs)

        # 2. XGBoost Baseline
        xgb_path = os.path.join(self.output_dir, "windows_xgb.pkl")
        xcmd_xgb_path = os.path.join(self.data_loader.ember_dir, "..", "models", "xgb_model.pkl")
        xgb = None
        if os.path.exists(xcmd_xgb_path):
            try:
                xgb = joblib.load(xcmd_xgb_path)
                print("[+] Loaded pre-trained XC-MD Windows XGBoost.")
            except Exception:
                pass
        if xgb is None:
            print("[*] Fitting Windows XGBoost Baseline...")
            xgb = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=random_seed, eval_metric="logloss")
            xgb.fit(X_train, y_train)
        joblib.dump(xgb, xgb_path)

        xgb_preds = xgb.predict(X_test)
        xgb_probs = xgb.predict_proba(X_test)
        xgb_metrics = self.compute_metrics(y_test, xgb_preds, xgb_probs)

        # DataLoaders for PyTorch with SCALED features
        tr_ds = TensorDataset(torch.tensor(X_tr_scaled, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
        te_ds = TensorDataset(torch.tensor(X_te_scaled, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))
        tr_loader = DataLoader(tr_ds, batch_size=128, shuffle=True)

        # 3. PyTorch Deep Baseline Net
        print(f"[*] Training PyTorch Windows100BaselineNet on standardized features ({epochs} epochs)...")
        base_net = Windows100BaselineNet(input_dim=100, num_classes=2).to(self.device)
        optimizer_base = torch.optim.Adam(base_net.parameters(), lr=1e-3, weight_decay=1e-5)
        criterion = nn.CrossEntropyLoss()

        base_net.train()
        t0 = time.time()
        for ep in range(epochs):
            for bx, by in tr_loader:
                bx, by = bx.to(self.device), by.to(self.device)
                optimizer_base.zero_grad()
                out = base_net(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer_base.step()
        train_time_base = time.time() - t0

        base_weights_path = os.path.join(self.output_dir, "weights_windows_base.pt")
        torch.save(base_net.state_dict(), base_weights_path)

        # 4. PyTorch Deep Robust Net (Feasible Adversarial Training)
        print(f"[*] Training PyTorch Windows100RobustNet with Feasible PGD Adversarial Training ({epochs} epochs)...")
        rob_net = Windows100RobustNet(input_dim=100, num_classes=2, smoothing_sigma=0.03).to(self.device)
        optimizer_rob = torch.optim.Adam(rob_net.parameters(), lr=1e-3, weight_decay=1e-5)
        pgd_adv = PGD100(rob_net, platform="windows", epsilon=0.15, alpha=0.03, steps=5, feasible=True, device=self.device)

        rob_net.train()
        t0 = time.time()
        for ep in range(epochs):
            for bx, by in tr_loader:
                bx, by = bx.to(self.device), by.to(self.device)
                bx_adv = pgd_adv.generate(bx, by)

                optimizer_rob.zero_grad()
                out_clean = rob_net(bx)
                out_adv = rob_net(bx_adv)
                loss = 0.5 * criterion(out_clean, by) + 0.5 * criterion(out_adv, by)
                loss.backward()
                optimizer_rob.step()
        train_time_rob = time.time() - t0

        rob_weights_path = os.path.join(self.output_dir, "weights_windows_robust.pt")
        torch.save(rob_net.state_dict(), rob_weights_path)

        # Evaluate Deep Models on held-out test set
        base_net.eval()
        rob_net.eval()
        X_test_t = torch.tensor(X_te_scaled, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            b_logits = base_net(X_test_t)
            b_preds = torch.argmax(b_logits, dim=-1).cpu().numpy()
            b_probs = torch.softmax(b_logits, dim=-1).cpu().numpy()

            r_logits = rob_net(X_test_t, apply_defense=False)
            r_preds = torch.argmax(r_logits, dim=-1).cpu().numpy()
            r_probs = torch.softmax(r_logits, dim=-1).cpu().numpy()

        deep_base_metrics = self.compute_metrics(y_test, b_preds, b_probs)
        deep_rob_metrics = self.compute_metrics(y_test, r_preds, r_probs)

        # Stacking ensemble
        stack_probs = 0.4 * xgb_probs + 0.3 * rf_probs + 0.3 * b_probs
        stack_preds = np.argmax(stack_probs, axis=-1)
        stack_metrics = self.compute_metrics(y_test, stack_preds, stack_probs)

        summary = {
            "platform": "windows",
            "dataset_provenance": meta,
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "models": {
                "random_forest": rf_metrics,
                "xgboost": xgb_metrics,
                "stacking_ensemble": stack_metrics,
                "deep_baseline": deep_base_metrics,
                "deep_robust": deep_rob_metrics
            },
            "training_time_sec": {
                "deep_baseline": round(train_time_base, 2),
                "deep_robust": round(train_time_rob, 2)
            },
            "saved_checkpoints": {
                "scaler": scaler_path,
                "rf": rf_path,
                "xgb": xgb_path,
                "deep_baseline": base_weights_path,
                "deep_robust": rob_weights_path
            }
        }

        with open(os.path.join(self.output_dir, "windows_model_config.json"), "w") as f:
            json.dump(summary, f, indent=4)

        return summary

    def train_android_models(
        self,
        n_samples: Optional[int] = None,
        max_train_samples: int = 12000,
        max_test_samples: int = 2320,
        epochs: int = 8,
        random_seed: int = 42
    ) -> Dict[str, Any]:
        """Loads real CICMalDroid 100-feature dataset, trains PyTorch baseline and robust nets (5-class)."""
        if n_samples is not None:
            max_train_samples = n_samples
            max_test_samples = max(20, n_samples // 4)
        print("\n" + "="*70)
        print("[*] TRAINING & EVALUATING ANDROID APK 100-FEATURE MODELS (REAL CICMALDROID 2020)")
        print("="*70)

        X_train, y_train, X_test, y_test, meta = self.data_loader.load_android_100_data(
            max_train_samples=max_train_samples,
            max_test_samples=max_test_samples
        )
        print(f"[+] Loaded Android CICMalDroid Data: {X_train.shape[0]} train, {X_test.shape[0]} test samples, 100 features.")

        # Android features are already scaled system call frequencies; fit scaler on train split for neural net stability
        scaler_and = StandardScaler()
        X_tr_scaled = scaler_and.fit_transform(X_train)
        X_te_scaled = scaler_and.transform(X_test)
        scaler_path = os.path.join(self.output_dir, "android_scaler.pkl")
        joblib.dump(scaler_and, scaler_path)

        # 1. Random Forest Baseline
        rf_path = os.path.join(self.output_dir, "android_rf.pkl")
        xcmd_rf_path = os.path.join(self.data_loader.maldroid_dir, "..", "..", "models", "rf_base.pkl")
        rf = None
        if os.path.exists(xcmd_rf_path):
            try:
                rf = joblib.load(xcmd_rf_path)
                print("[+] Loaded pre-trained XC-MD Android Random Forest.")
            except Exception:
                pass
        if rf is None:
            print("[*] Fitting Android Random Forest Baseline...")
            rf = RandomForestClassifier(n_estimators=100, max_depth=16, random_state=random_seed, n_jobs=-1)
            rf.fit(X_train, y_train)
        joblib.dump(rf, rf_path)

        rf_preds = rf.predict(X_test)
        rf_probs = rf.predict_proba(X_test)
        rf_metrics = self.compute_metrics(y_test, rf_preds, rf_probs)

        # 2. XGBoost Baseline
        xgb_path = os.path.join(self.output_dir, "android_xgb.pkl")
        xcmd_xgb_path = os.path.join(self.data_loader.maldroid_dir, "..", "..", "models", "xgb_base.pkl")
        xgb = None
        if os.path.exists(xcmd_xgb_path):
            try:
                xgb = joblib.load(xcmd_xgb_path)
                print("[+] Loaded pre-trained XC-MD Android XGBoost.")
            except Exception:
                pass
        if xgb is None:
            print("[*] Fitting Android XGBoost Baseline...")
            xgb = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=random_seed, eval_metric="mlogloss")
            xgb.fit(X_train, y_train)
        joblib.dump(xgb, xgb_path)

        xgb_preds = xgb.predict(X_test)
        xgb_probs = xgb.predict_proba(X_test)
        xgb_metrics = self.compute_metrics(y_test, xgb_preds, xgb_probs)

        # DataLoaders for PyTorch
        tr_ds = TensorDataset(torch.tensor(X_tr_scaled, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
        te_ds = TensorDataset(torch.tensor(X_te_scaled, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))
        tr_loader = DataLoader(tr_ds, batch_size=128, shuffle=True)

        # 3. Train PyTorch Android Deep Baseline Net (5-class)
        print(f"[*] Training PyTorch Android100BaselineNet ({epochs} epochs, 5 classes)...")
        base_net = Android100BaselineNet(input_dim=100, num_classes=5).to(self.device)
        optimizer_base = torch.optim.Adam(base_net.parameters(), lr=1e-3, weight_decay=1e-5)
        criterion = nn.CrossEntropyLoss()

        base_net.train()
        t0 = time.time()
        for ep in range(epochs):
            for bx, by in tr_loader:
                bx, by = bx.to(self.device), by.to(self.device)
                optimizer_base.zero_grad()
                out = base_net(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer_base.step()
        train_time_base = time.time() - t0

        base_weights_path = os.path.join(self.output_dir, "weights_android_base.pt")
        torch.save(base_net.state_dict(), base_weights_path)

        # 4. Train PyTorch Android Deep Robust Net (Feasible Adversarial Training, 5-class)
        print(f"[*] Training PyTorch Android100RobustNet with Feasible PGD Adversarial Training ({epochs} epochs)...")
        rob_net = Android100RobustNet(input_dim=100, num_classes=5, smoothing_sigma=0.03).to(self.device)
        optimizer_rob = torch.optim.Adam(rob_net.parameters(), lr=1e-3, weight_decay=1e-5)
        pgd_adv = PGD100(rob_net, platform="android", epsilon=0.15, alpha=0.03, steps=5, feasible=True, device=self.device)

        rob_net.train()
        t0 = time.time()
        for ep in range(epochs):
            for bx, by in tr_loader:
                bx, by = bx.to(self.device), by.to(self.device)
                bx_adv = pgd_adv.generate(bx, by)

                optimizer_rob.zero_grad()
                out_clean = rob_net(bx)
                out_adv = rob_net(bx_adv)
                loss = 0.5 * criterion(out_clean, by) + 0.5 * criterion(out_adv, by)
                loss.backward()
                optimizer_rob.step()
        train_time_rob = time.time() - t0

        rob_weights_path = os.path.join(self.output_dir, "weights_android_robust.pt")
        torch.save(rob_net.state_dict(), rob_weights_path)

        # Evaluate on held-out test set
        base_net.eval()
        rob_net.eval()
        X_test_t = torch.tensor(X_te_scaled, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            b_logits = base_net(X_test_t)
            b_preds = torch.argmax(b_logits, dim=-1).cpu().numpy()
            b_probs = torch.softmax(b_logits, dim=-1).cpu().numpy()

            r_logits = rob_net(X_test_t, apply_defense=False)
            r_preds = torch.argmax(r_logits, dim=-1).cpu().numpy()
            r_probs = torch.softmax(r_logits, dim=-1).cpu().numpy()

        deep_base_metrics = self.compute_metrics(y_test, b_preds, b_probs)
        deep_rob_metrics = self.compute_metrics(y_test, r_preds, r_probs)

        # Stacking ensemble
        stack_probs = 0.4 * xgb_probs + 0.3 * rf_probs + 0.3 * b_probs
        stack_preds = np.argmax(stack_probs, axis=-1)
        stack_metrics = self.compute_metrics(y_test, stack_preds, stack_probs)

        summary = {
            "platform": "android",
            "dataset_provenance": meta,
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "models": {
                "random_forest": rf_metrics,
                "xgboost": xgb_metrics,
                "stacking_ensemble": stack_metrics,
                "deep_baseline": deep_base_metrics,
                "deep_robust": deep_rob_metrics
            },
            "training_time_sec": {
                "deep_baseline": round(train_time_base, 2),
                "deep_robust": round(train_time_rob, 2)
            },
            "saved_checkpoints": {
                "scaler": scaler_path,
                "rf": rf_path,
                "xgb": xgb_path,
                "deep_baseline": base_weights_path,
                "deep_robust": rob_weights_path
            }
        }

        with open(os.path.join(self.output_dir, "android_model_config.json"), "w") as f:
            json.dump(summary, f, indent=4)

        return summary

    def load_and_verify_models(self, platform: str) -> Dict[str, Any]:
        """Verifies checkpoint presence and integrity."""
        plat = platform.lower()
        cfg_name = f"{plat}_model_config.json"
        cfg_path = os.path.join(self.output_dir, cfg_name)
        if not os.path.exists(cfg_path):
            return {"baseline_restored": False, "robust_restored": False, "baseline_out_shape": []}
        with open(cfg_path, "r") as f:
            cfg = json.load(f)
        b_path = cfg["saved_checkpoints"]["deep_baseline"]
        r_path = cfg["saved_checkpoints"]["deep_robust"]

        dummy_x = torch.zeros(4, 100)
        net_b = Windows100BaselineNet(100, 2) if plat == "windows" else Android100BaselineNet(100, 5)
        net_b.load_state_dict(torch.load(b_path, map_location="cpu"))
        net_b.eval()
        with torch.no_grad():
            out_shape = list(net_b(dummy_x).shape)

        return {
            "baseline_restored": os.path.exists(b_path),
            "robust_restored": os.path.exists(r_path),
            "baseline_out_shape": out_shape
        }

    def _predict_cnn_proba(self, cnn_net: nn.Module, X_scaled: np.ndarray, batch_size: int = 512) -> np.ndarray:
        """Run batched inference for Windows100CNN returning (N, 2) probabilities."""
        cnn_net.eval()
        probs = []
        with torch.no_grad():
            for i in range(0, len(X_scaled), batch_size):
                bx = torch.tensor(X_scaled[i : i + batch_size], dtype=torch.float32).to(self.device)
                logits = cnn_net(bx)
                probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.vstack(probs)

    def _train_windows_cnn(
        self,
        X_tr_scaled: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 10,
        batch_size: int = 256,
        lr: float = 1e-3,
        seed: int = 42,
    ) -> Tuple[Windows100CNN, float]:
        """Train PyTorch Windows100CNN matching original XC-MD 1D-CNN topology."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        cnn = Windows100CNN(input_dim=X_tr_scaled.shape[1], num_classes=2).to(self.device)
        ds = TensorDataset(
            torch.tensor(X_tr_scaled, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.long),
        )
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
        opt = torch.optim.Adam(cnn.parameters(), lr=lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        crit = nn.CrossEntropyLoss()

        t0 = time.time()
        cnn.train()
        for ep in range(epochs):
            ep_loss = 0.0
            for bx, by in dl:
                bx, by = bx.to(self.device), by.to(self.device)
                opt.zero_grad()
                loss = crit(cnn(bx), by)
                loss.backward()
                opt.step()
                ep_loss += float(loss.item()) * len(bx)
            sched.step()
            print(f"    [1D-CNN] Epoch {ep + 1}/{epochs} - Loss: {ep_loss / len(ds):.4f}")
        return cnn, time.time() - t0

    def train_xcmd_section1(
        self,
        cnn_epochs: int = 10,
        shap_sample_count: int = 500,
        lime_bg_count: int = 1000,
        max_win_train: Optional[int] = None,
        max_win_test: Optional[int] = None,
        max_and_train: Optional[int] = None,
        max_and_test: Optional[int] = None,
        random_seed: int = 42,
    ) -> Dict[str, Any]:
        """Train and verify original XC-MD Section 1 pipelines on real datasets.

        - Windows PE (EMBER 2018): RF + XGBoost + 1D-CNN -> LogisticRegression Stacking
        - Android APK (CICMalDroid 2020): RF + XGBoost + LightGBM -> LogisticRegression Stacking
        - Precomputes TreeSHAP global attributions & stratified LIME background arrays.
        """
        print("\n" + "=" * 75)
        print("[*] TRAINING & VERIFYING ORIGINAL XC-MD SECTION 1 PIPELINES")
        print("=" * 75)

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_seed)

        # ------------------------------------------------------------------
        # 1. WINDOWS PE (EMBER 2018: 48,000 train / 12,000 test)
        # ------------------------------------------------------------------
        X_tr_w, y_tr_w, X_te_w, y_te_w, meta_w = self.data_loader.load_windows_100_data(
            max_train_samples=max_win_train,
            max_test_samples=max_win_test,
        )
        print(f"\n[Windows PE] Loaded {len(X_tr_w)} train / {len(X_te_w)} test samples (100 features).")

        win_cnn_scaler = StandardScaler()
        X_tr_w_sc = win_cnn_scaler.fit_transform(X_tr_w)
        X_te_w_sc = win_cnn_scaler.transform(X_te_w)
        win_cnn_scaler_path = os.path.join(self.output_dir, "windows_cnn_scaler.pkl")
        joblib.dump(win_cnn_scaler, win_cnn_scaler_path)

        print("[Windows PE] Training Random Forest (100 trees)...")
        win_rf = RandomForestClassifier(n_estimators=100, random_state=random_seed, n_jobs=-1)
        win_rf_oof = cross_val_predict(win_rf, X_tr_w, y_tr_w, cv=skf, method="predict_proba", n_jobs=-1)[:, 1]
        win_rf.fit(X_tr_w, y_tr_w)
        win_rf_path = os.path.join(self.output_dir, "windows_rf.pkl")
        joblib.dump(win_rf, win_rf_path)

        win_rf_probs = win_rf.predict_proba(X_te_w)
        win_rf_metrics = self.compute_metrics(y_te_w, np.argmax(win_rf_probs, axis=1), win_rf_probs)
        print(f"    - RF Acc: {win_rf_metrics['accuracy']*100:.2f}%, AUC: {win_rf_metrics['roc_auc']:.4f}")

        print("[Windows PE] Training XGBoost (200 trees, depth=6)...")
        win_xgb = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=random_seed,
            n_jobs=-1,
            eval_metric="logloss",
        )
        win_xgb_oof = cross_val_predict(win_xgb, X_tr_w, y_tr_w, cv=skf, method="predict_proba", n_jobs=-1)[:, 1]
        win_xgb.fit(X_tr_w, y_tr_w)
        win_xgb_path = os.path.join(self.output_dir, "windows_xgb.pkl")
        joblib.dump(win_xgb, win_xgb_path)

        win_xgb_probs = win_xgb.predict_proba(X_te_w)
        win_xgb_metrics = self.compute_metrics(y_te_w, np.argmax(win_xgb_probs, axis=1), win_xgb_probs)
        print(f"    - XGB Acc: {win_xgb_metrics['accuracy']*100:.2f}%, AUC: {win_xgb_metrics['roc_auc']:.4f}")

        print(f"[Windows PE] Training Original XC-MD 1D-CNN ({cnn_epochs} epochs)...")
        win_cnn, cnn_time = self._train_windows_cnn(X_tr_w_sc, y_tr_w, epochs=cnn_epochs, seed=random_seed)
        win_cnn_path = os.path.join(self.output_dir, "weights_windows_cnn.pt")
        torch.save(win_cnn.state_dict(), win_cnn_path)

        win_cnn_tr_probs = self._predict_cnn_proba(win_cnn, X_tr_w_sc)[:, 1]
        win_cnn_probs = self._predict_cnn_proba(win_cnn, X_te_w_sc)
        win_cnn_metrics = self.compute_metrics(y_te_w, np.argmax(win_cnn_probs, axis=1), win_cnn_probs)
        print(f"    - 1D-CNN Acc: {win_cnn_metrics['accuracy']*100:.2f}%, AUC: {win_cnn_metrics['roc_auc']:.4f} ({cnn_time:.1f}s)")

        print("[Windows PE] Training Stacking Meta-Learner (RF + XGB + 1D-CNN -> LogisticRegression)...")
        win_meta_train = np.column_stack([win_rf_oof, win_xgb_oof, win_cnn_tr_probs])
        win_meta_test = np.column_stack([win_rf_probs[:, 1], win_xgb_probs[:, 1], win_cnn_probs[:, 1]])
        win_meta_lr = LogisticRegression(C=1.0, max_iter=1000, random_state=random_seed)
        win_meta_lr.fit(win_meta_train, y_tr_w)
        win_meta_path = os.path.join(self.output_dir, "windows_meta_lr.pkl")
        joblib.dump(win_meta_lr, win_meta_path)

        win_stack_probs = win_meta_lr.predict_proba(win_meta_test)
        win_stack_metrics = self.compute_metrics(y_te_w, np.argmax(win_stack_probs, axis=1), win_stack_probs)
        print(f"    - Stacking Ensemble Acc: {win_stack_metrics['accuracy']*100:.2f}%, AUC: {win_stack_metrics['roc_auc']:.4f}")

        # ------------------------------------------------------------------
        # 2. ANDROID APK (CICMalDroid 2020: 15,615 train / 2,320 test)
        # ------------------------------------------------------------------
        X_tr_a, y_tr_a, X_te_a, y_te_a, meta_a = self.data_loader.load_android_100_data(
            max_train_samples=max_and_train,
            max_test_samples=max_and_test,
        )
        print(f"\n[Android APK] Loaded {len(X_tr_a)} train / {len(X_te_a)} test samples (100 features, 5 classes).")

        print("[Android APK] Training Random Forest (200 trees)...")
        and_rf = RandomForestClassifier(n_estimators=200, random_state=random_seed, n_jobs=-1)
        and_rf_oof = cross_val_predict(and_rf, X_tr_a, y_tr_a, cv=skf, method="predict_proba", n_jobs=-1)
        and_rf.fit(X_tr_a, y_tr_a)
        and_rf_path = os.path.join(self.output_dir, "android_rf.pkl")
        joblib.dump(and_rf, and_rf_path)

        and_rf_probs = and_rf.predict_proba(X_te_a)
        and_rf_metrics = self.compute_metrics(y_te_a, np.argmax(and_rf_probs, axis=1), and_rf_probs)
        print(f"    - RF Acc: {and_rf_metrics['accuracy']*100:.2f}%, AUC: {and_rf_metrics['roc_auc']:.4f}")

        print("[Android APK] Training XGBoost (300 trees, depth=6)...")
        and_xgb = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_seed,
            n_jobs=-1,
            eval_metric="mlogloss",
        )
        and_xgb_oof = cross_val_predict(and_xgb, X_tr_a, y_tr_a, cv=skf, method="predict_proba", n_jobs=-1)
        and_xgb.fit(X_tr_a, y_tr_a)
        and_xgb_path = os.path.join(self.output_dir, "android_xgb.pkl")
        joblib.dump(and_xgb, and_xgb_path)

        and_xgb_probs = and_xgb.predict_proba(X_te_a)
        and_xgb_metrics = self.compute_metrics(y_te_a, np.argmax(and_xgb_probs, axis=1), and_xgb_probs)
        print(f"    - XGB Acc: {and_xgb_metrics['accuracy']*100:.2f}%, AUC: {and_xgb_metrics['roc_auc']:.4f}")

        print("[Android APK] Training Original XC-MD LightGBM (300 trees, leaves=63)...")
        and_lgbm = LGBMClassifier(
            n_estimators=300,
            max_depth=7,
            num_leaves=63,
            learning_rate=0.1,
            min_child_samples=20,
            random_state=random_seed,
            n_jobs=-1,
            verbose=-1,
        )
        and_lgbm_oof = cross_val_predict(and_lgbm, X_tr_a, y_tr_a, cv=skf, method="predict_proba", n_jobs=-1)
        and_lgbm.fit(X_tr_a, y_tr_a)
        and_lgbm_path = os.path.join(self.output_dir, "android_lgbm.pkl")
        joblib.dump(and_lgbm, and_lgbm_path)

        and_lgbm_probs = and_lgbm.predict_proba(X_te_a)
        and_lgbm_metrics = self.compute_metrics(y_te_a, np.argmax(and_lgbm_probs, axis=1), and_lgbm_probs)
        print(f"    - LightGBM Acc: {and_lgbm_metrics['accuracy']*100:.2f}%, AUC: {and_lgbm_metrics['roc_auc']:.4f}")

        print("[Android APK] Training Stacking Meta-Learner (RF + XGB + LightGBM -> LogisticRegression)...")
        and_meta_train = np.hstack([and_rf_oof, and_xgb_oof, and_lgbm_oof])
        and_meta_test = np.hstack([and_rf_probs, and_xgb_probs, and_lgbm_probs])
        and_meta_lr = LogisticRegression(max_iter=1000, C=1.0, random_state=random_seed)
        and_meta_lr.fit(and_meta_train, y_tr_a)
        and_meta_path = os.path.join(self.output_dir, "android_meta_lr.pkl")
        joblib.dump(and_meta_lr, and_meta_path)

        and_stack_probs = and_meta_lr.predict_proba(and_meta_test)
        and_stack_metrics = self.compute_metrics(y_te_a, np.argmax(and_stack_probs, axis=1), and_stack_probs)
        print(f"    - Stacking Ensemble Acc: {and_stack_metrics['accuracy']*100:.2f}%, AUC: {and_stack_metrics['roc_auc']:.4f}")

        # ------------------------------------------------------------------
        # 3. PRECOMPUTE TREE-SHAP & LIME BACKGROUND ARTIFACTS
        # ------------------------------------------------------------------
        print("\n[XAI] Computing TreeSHAP global attributions & LIME backgrounds...")
        n_shap_w = min(shap_sample_count, len(X_te_w))
        win_shap_exp = TreeSHAPExplainer(win_xgb, feature_names=meta_w["feature_names"])
        win_shap_global = win_shap_exp.explain_batch(X_te_w[:n_shap_w], num_classes=2)
        win_shap_path = os.path.join(self.output_dir, "windows_shap_global.npy")
        np.save(win_shap_path, win_shap_global)

        n_shap_a = min(shap_sample_count, len(X_te_a))
        and_shap_exp = TreeSHAPExplainer(and_lgbm, feature_names=meta_a["feature_names"])
        and_shap_global = and_shap_exp.explain_batch(X_te_a[:n_shap_a], num_classes=5)
        and_shap_path = os.path.join(self.output_dir, "android_shap_global.npy")
        np.save(and_shap_path, and_shap_global)

        rng = np.random.RandomState(random_seed)
        w_bg_idx = rng.choice(len(X_tr_w), size=min(lime_bg_count, len(X_tr_w)), replace=False)
        a_bg_idx = rng.choice(len(X_tr_a), size=min(lime_bg_count, len(X_tr_a)), replace=False)
        win_lime_bg_path = os.path.join(self.output_dir, "windows_lime_bg.npy")
        and_lime_bg_path = os.path.join(self.output_dir, "android_lime_bg.npy")
        np.save(win_lime_bg_path, X_tr_w[w_bg_idx])
        np.save(and_lime_bg_path, X_tr_a[a_bg_idx])

        # ------------------------------------------------------------------
        # 4. SAVE SECTION 1 CONFIG & UPDATE PLATFORM CONFIGS
        # ------------------------------------------------------------------
        section1_cfg = {
            "windows": {
                "dataset": meta_w["dataset"],
                "train_samples": len(X_tr_w),
                "test_samples": len(X_te_w),
                "models": {
                    "random_forest": win_rf_metrics,
                    "xgboost": win_xgb_metrics,
                    "cnn_1d": win_cnn_metrics,
                    "stacking_ensemble": win_stack_metrics,
                },
                "checkpoints": {
                    "rf": win_rf_path,
                    "xgb": win_xgb_path,
                    "cnn_1d": win_cnn_path,
                    "cnn_scaler": win_cnn_scaler_path,
                    "meta_lr": win_meta_path,
                    "shap_global": win_shap_path,
                    "lime_bg": win_lime_bg_path,
                },
            },
            "android": {
                "dataset": meta_a["dataset"],
                "train_samples": len(X_tr_a),
                "test_samples": len(X_te_a),
                "models": {
                    "random_forest": and_rf_metrics,
                    "xgboost": and_xgb_metrics,
                    "lightgbm": and_lgbm_metrics,
                    "stacking_ensemble": and_stack_metrics,
                },
                "checkpoints": {
                    "rf": and_rf_path,
                    "xgb": and_xgb_path,
                    "lgbm": and_lgbm_path,
                    "meta_lr": and_meta_path,
                    "shap_global": and_shap_path,
                    "lime_bg": and_lime_bg_path,
                },
            },
        }
        sec1_cfg_path = os.path.join(self.output_dir, "xcmd_section1_config.json")
        with open(sec1_cfg_path, "w") as f:
            json.dump(section1_cfg, f, indent=4)

        # Update windows_model_config.json & android_model_config.json preserving Section 2 deep models
        for plat_key, sec_data in [("windows", section1_cfg["windows"]), ("android", section1_cfg["android"])]:
            cfg_p = os.path.join(self.output_dir, f"{plat_key}_model_config.json")
            if os.path.exists(cfg_p):
                with open(cfg_p, "r") as f:
                    existing = json.load(f)
                existing.setdefault("models", {}).update(sec_data["models"])
                existing["xcmd_section1_train_samples"] = sec_data["train_samples"]
                existing["xcmd_section1_test_samples"] = sec_data["test_samples"]
                with open(cfg_p, "w") as f:
                    json.dump(existing, f, indent=4)

        print("\n[+] Section 1 Original XC-MD training & verification complete!")
        return section1_cfg
