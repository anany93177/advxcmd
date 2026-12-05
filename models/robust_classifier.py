"""Robust Adv-XCMD Deep Neural Network Classifier.
Implements Min-Max Adversarial Training (Madry et al.) combined with
feasibility projection and randomized smoothing to resist explanation-exploiting evasion.
"""

import os
from typing import Dict, Any, Tuple, Optional
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from adv_xcmd.models.defense_layer import (
    FeasiblePerturbationProjector,
    RandomizedSmoothingDefense,
    FeatureSanitizationLayer
)


class RobustXCMDNet(nn.Module):
    """Fortified Deep Neural Network for Robust Malware Classification."""

    def __init__(
        self,
        input_dim: int = 55,
        hidden_dims: Tuple[int, ...] = (128, 64, 32),
        dropout: float = 0.20,
        smoothing_sigma: float = 0.05
    ):
        super().__init__()
        self.sanitizer = FeatureSanitizationLayer(clip_min=-5.0, clip_max=5.0)
        self.smoothing = RandomizedSmoothingDefense(sigma=smoothing_sigma)
        
        layers = []
        prev_dim = input_dim
        
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = h_dim
            
        layers.append(nn.Linear(prev_dim, 2))
        self.classifier = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, apply_defense: bool = True) -> torch.Tensor:
        """Forward pass with optional feature sanitization and randomized smoothing."""
        if apply_defense:
            x = self.sanitizer(x)
            x = self.smoothing(x)
        return self.classifier(x)

    def predict_proba(self, x: torch.Tensor, apply_defense: bool = True) -> torch.Tensor:
        """Returns softmax class probabilities."""
        with torch.no_grad():
            logits = self.forward(x, apply_defense=apply_defense)
            return torch.softmax(logits, dim=-1)

    def predict(self, x: torch.Tensor, apply_defense: bool = True) -> torch.Tensor:
        """Returns predicted class labels (0=Benign, 1=Malware)."""
        with torch.no_grad():
            logits = self.forward(x, apply_defense=apply_defense)
            return torch.argmax(logits, dim=-1)


class RobustAdversarialTrainer:
    """Trains the robust classifier using Min-Max Adversarial Training with PGD generation."""

    def __init__(
        self,
        model: RobustXCMDNet,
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
        self.projector = FeasiblePerturbationProjector()
        
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    def generate_training_pgd(self, X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Generates PGD adversarial perturbation for inner min-max training step."""
        self.model.eval()
        x_adv = X.clone().detach() + torch.FloatTensor(*X.shape).uniform_(-self.epsilon, self.epsilon).to(self.device)
        x_adv = self.projector.project_perturbation(X, x_adv)
        
        for _ in range(self.pgd_steps):
            x_adv.requires_grad_()
            logits = self.model(x_adv, apply_defense=False)
            loss = self.criterion(logits, y)
            
            grad = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)[0]
            
            # Step in gradient direction
            x_adv = x_adv.detach() + self.pgd_alpha * torch.sign(grad)
            
            # Project into epsilon-ball
            delta = torch.clamp(x_adv - X, min=-self.epsilon, max=self.epsilon)
            x_adv = X + delta
            
            # Enforce PE feasibility constraints
            x_adv = self.projector.project_perturbation(X, x_adv)
            
        self.model.train()
        return x_adv.detach()

    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        self.model.train()
        total_clean_loss = 0.0
        total_adv_loss = 0.0
        
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            # 1. Generate adversarial batch using inner loop
            X_adv = self.generate_training_pgd(X_batch, y_batch)
            
            # 2. Outer optimization: Minimize weighted clean + adversarial loss
            self.optimizer.zero_grad()
            
            clean_logits = self.model(X_batch, apply_defense=True)
            clean_loss = self.criterion(clean_logits, y_batch)
            
            adv_logits = self.model(X_adv, apply_defense=True)
            adv_loss = self.criterion(adv_logits, y_batch)
            
            total_batch_loss = (1.0 - self.adv_weight) * clean_loss + self.adv_weight * adv_loss
            total_batch_loss.backward()
            
            # Gradient clipping to stabilize training
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.5)
            self.optimizer.step()
            
            total_clean_loss += clean_loss.item() * len(X_batch)
            total_adv_loss += adv_loss.item() * len(X_batch)
            
        n_samples = len(train_loader.dataset)
        return total_clean_loss / n_samples, total_adv_loss / n_samples

    def evaluate(self, loader: DataLoader) -> Tuple[float, float]:
        """Evaluates model on clean evaluation loader."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for X_batch, y_batch in loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                
                logits = self.model(X_batch, apply_defense=True)
                loss = self.criterion(logits, y_batch)
                total_loss += loss.item() * len(X_batch)
                
                preds = torch.argmax(logits, dim=-1)
                correct += (preds == y_batch).sum().item()
                total += len(y_batch)
                
        return total_loss / max(total, 1), correct / max(total, 1)

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, epochs: int = 25) -> Dict[str, list]:
        history = {"clean_loss": [], "adv_loss": [], "val_loss": [], "val_acc": []}
        
        for epoch in range(1, epochs + 1):
            clean_loss, adv_loss = self.train_epoch(train_loader)
            val_loss, val_acc = self.evaluate(val_loader)
            
            history["clean_loss"].append(clean_loss)
            history["adv_loss"].append(adv_loss)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            
        return history

    def save_weights(self, filepath: str) -> None:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        except OSError:
            pass
        torch.save(self.model.state_dict(), filepath)

    def load_weights(self, filepath: str) -> None:
        self.model.load_state_dict(torch.load(filepath, map_location=self.device))
        self.model.to(self.device)
