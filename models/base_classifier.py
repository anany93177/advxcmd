"""Baseline XC-MD Deep Neural Network Classifier.
Represents standard explainable malware detection model without adversarial defense.
"""

import os
from typing import Dict, Any, Tuple, Optional
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader


class BaseXCMDNet(nn.Module):
    """Multi-Layer Perceptron architecture for static PE malware classification."""

    def __init__(self, input_dim: int = 55, hidden_dims: Tuple[int, ...] = (128, 64, 32), dropout: float = 0.25):
        super().__init__()
        layers = []
        prev_dim = input_dim
        
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = h_dim
            
        layers.append(nn.Linear(prev_dim, 2)) # 2 classes: 0 = Benign, 1 = Malware
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw logits [batch_size, 2]."""
        return self.network(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Returns softmax probabilities [batch_size, 2]."""
        with torch.no_grad():
            logits = self.forward(x)
            return torch.softmax(logits, dim=-1)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Returns predicted class labels (0 or 1)."""
        with torch.no_grad():
            logits = self.forward(x)
            return torch.argmax(logits, dim=-1)


class BaseTrainer:
    """Trains the baseline XC-MD model using standard cross-entropy minimization."""

    def __init__(
        self,
        model: BaseXCMDNet,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        device: Optional[str] = None
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    def train_epoch(self, train_loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            self.optimizer.zero_grad()
            logits = self.model(X_batch)
            loss = self.criterion(logits, y_batch)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item() * len(X_batch)
            
        return total_loss / len(train_loader.dataset)

    def evaluate(self, loader: DataLoader) -> Tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for X_batch, y_batch in loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                
                logits = self.model(X_batch)
                loss = self.criterion(logits, y_batch)
                total_loss += loss.item() * len(X_batch)
                
                preds = torch.argmax(logits, dim=-1)
                correct += (preds == y_batch).sum().item()
                total += len(y_batch)
                
        accuracy = correct / max(total, 1)
        avg_loss = total_loss / max(total, 1)
        return avg_loss, accuracy

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, epochs: int = 25) -> Dict[str, list]:
        history = {"train_loss": [], "val_loss": [], "val_acc": []}
        
        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(train_loader)
            val_loss, val_acc = self.evaluate(val_loader)
            
            history["train_loss"].append(train_loss)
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
