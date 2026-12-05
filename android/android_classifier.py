"""Android Malware Classifier Architectures & Adversarial Training Pipeline.
Implements:
1. AndroidBaselineNet (Deep Neural Network for CICMalDroid 100-feature space)
2. AndroidRobustNet (Fortified with Android Feasibility Projection & Randomized Smoothing)
3. AndroidAdversarialTrainer (Madry Min-Max Adversarial Training with PGD)
"""

import os
from typing import Dict, Any, Tuple, Optional
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from adv_xcmd.android.defense_layer import (
    AndroidFeasibleProjector, AndroidFeatureSanitizationLayer
)
from adv_xcmd.models.defense_layer import RandomizedSmoothingDefense


class AndroidBaselineNet(nn.Module):
    """Deep Multi-Layer Perceptron for Android Malware Classification."""

    def __init__(
        self,
        input_dim: int = 100,
        hidden_dims: Tuple[int, ...] = (256, 128, 64),
        num_classes: int = 2,
        dropout: float = 0.25
    ):
        super().__init__()
        layers = []
        prev_dim = input_dim

        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, num_classes))
        self.classifier = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            logits = self.forward(x)
            return torch.softmax(logits, dim=-1)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            logits = self.forward(x)
            return torch.argmax(logits, dim=-1)


class AndroidRobustNet(nn.Module):
    """Fortified Deep Neural Network for Robust Android Malware Classification."""

    def __init__(
        self,
        input_dim: int = 100,
        hidden_dims: Tuple[int, ...] = (256, 128, 64),
        num_classes: int = 2,
        dropout: float = 0.20,
        smoothing_sigma: float = 0.05
    ):
        super().__init__()
        self.sanitizer = AndroidFeatureSanitizationLayer(clip_min=-5.0, clip_max=5.0)
        self.smoothing = RandomizedSmoothingDefense(sigma=smoothing_sigma)

        layers = []
        prev_dim = input_dim

        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, num_classes))
        self.classifier = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, apply_defense: bool = True) -> torch.Tensor:
        if apply_defense:
            x = self.sanitizer(x)
            x = self.smoothing(x)
        return self.classifier(x)

    def predict_proba(self, x: torch.Tensor, apply_defense: bool = True) -> torch.Tensor:
        with torch.no_grad():
            logits = self.forward(x, apply_defense=apply_defense)
            return torch.softmax(logits, dim=-1)

    def predict(self, x: torch.Tensor, apply_defense: bool = True) -> torch.Tensor:
        with torch.no_grad():
            logits = self.forward(x, apply_defense=apply_defense)
            return torch.argmax(logits, dim=-1)


class AndroidBaselineTrainer:
    """Trains standard Android baseline classifier using Cross-Entropy."""

    def __init__(
        self,
        model: AndroidBaselineNet,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        device: Optional[str] = None
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    def train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        for X_b, y_b in loader:
            X_b, y_b = X_b.to(self.device), y_b.to(self.device)
            self.optimizer.zero_grad()
            logits = self.model(X_b)
            loss = self.criterion(logits, y_b)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item() * len(X_b)
        return total_loss / len(loader.dataset)

    def evaluate(self, loader: DataLoader) -> Tuple[float, float]:
        self.model.eval()
        total_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for X_b, y_b in loader:
                X_b, y_b = X_b.to(self.device), y_b.to(self.device)
                logits = self.model(X_b)
                loss = self.criterion(logits, y_b)
                total_loss += loss.item() * len(X_b)
                preds = torch.argmax(logits, dim=-1)
                correct += (preds == y_b).sum().item()
                total += len(y_b)
        return total_loss / max(total, 1), correct / max(total, 1)

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, epochs: int = 15) -> Dict[str, list]:
        hist = {"train_loss": [], "val_loss": [], "val_acc": []}
        for ep in range(1, epochs + 1):
            tl = self.train_epoch(train_loader)
            vl, va = self.evaluate(val_loader)
            hist["train_loss"].append(tl)
            hist["val_loss"].append(vl)
            hist["val_acc"].append(va)
        return hist

    def save_weights(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        torch.save(self.model.state_dict(), filepath)

    def load_weights(self, filepath: str) -> None:
        self.model.load_state_dict(torch.load(filepath, map_location=self.device))


class AndroidAdversarialTrainer:
    """Trains robust Android classifier using Min-Max Adversarial Training with APK feasibility."""

    def __init__(
        self,
        model: AndroidRobustNet,
        epsilon: float = 0.15,
        pgd_steps: int = 7,
        pgd_alpha: float = 0.025,
        adv_weight: float = 0.6,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        device: Optional[str] = None
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.epsilon = epsilon
        self.pgd_steps = pgd_steps
        self.pgd_alpha = pgd_alpha
        self.adv_weight = adv_weight
        self.projector = AndroidFeasibleProjector()
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    def generate_training_pgd(self, X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        x_adv = X.clone().detach() + torch.FloatTensor(*X.shape).uniform_(-self.epsilon, self.epsilon).to(self.device)
        x_adv = self.projector.project_perturbation(X, x_adv)

        for _ in range(self.pgd_steps):
            x_adv.requires_grad_()
            logits = self.model(x_adv, apply_defense=False)
            loss = self.criterion(logits, y)
            grad = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)[0]

            x_adv = x_adv.detach() + self.pgd_alpha * torch.sign(grad)
            delta = torch.clamp(x_adv - X, min=-self.epsilon, max=self.epsilon)
            x_adv = X + delta
            x_adv = self.projector.project_perturbation(X, x_adv)

        self.model.train()
        return x_adv.detach()

    def train_epoch(self, loader: DataLoader) -> Tuple[float, float]:
        self.model.train()
        total_clean_loss, total_adv_loss = 0.0, 0.0

        for X_b, y_b in loader:
            X_b, y_b = X_b.to(self.device), y_b.to(self.device)
            X_adv = self.generate_training_pgd(X_b, y_b)

            self.optimizer.zero_grad()
            c_logits = self.model(X_b, apply_defense=True)
            c_loss = self.criterion(c_logits, y_b)

            a_logits = self.model(X_adv, apply_defense=True)
            a_loss = self.criterion(a_logits, y_b)

            loss = (1.0 - self.adv_weight) * c_loss + self.adv_weight * a_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.5)
            self.optimizer.step()

            total_clean_loss += c_loss.item() * len(X_b)
            total_adv_loss += a_loss.item() * len(X_b)

        n = len(loader.dataset)
        return total_clean_loss / n, total_adv_loss / n

    def evaluate(self, loader: DataLoader) -> Tuple[float, float]:
        self.model.eval()
        total_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for X_b, y_b in loader:
                X_b, y_b = X_b.to(self.device), y_b.to(self.device)
                logits = self.model(X_b, apply_defense=True)
                loss = self.criterion(logits, y_b)
                total_loss += loss.item() * len(X_b)
                preds = torch.argmax(logits, dim=-1)
                correct += (preds == y_b).sum().item()
                total += len(y_b)
        return total_loss / max(total, 1), correct / max(total, 1)

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, epochs: int = 15) -> Dict[str, list]:
        hist = {"clean_loss": [], "adv_loss": [], "val_loss": [], "val_acc": []}
        for ep in range(1, epochs + 1):
            cl, al = self.train_epoch(train_loader)
            vl, va = self.evaluate(val_loader)
            hist["clean_loss"].append(cl)
            hist["adv_loss"].append(al)
            hist["val_loss"].append(vl)
            hist["val_acc"].append(va)
        return hist

    def save_weights(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        torch.save(self.model.state_dict(), filepath)

    def load_weights(self, filepath: str) -> None:
        self.model.load_state_dict(torch.load(filepath, map_location=self.device))
