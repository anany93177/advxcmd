"""PyTorch Deep Neural Network Architectures for 100-Feature Cross-Platform Pipelines.
Implements:
1. Windows100BaselineNet & Windows100RobustNet
2. Android100BaselineNet & Android100RobustNet
"""

from typing import Optional
import torch
import torch.nn as nn
from adv_xcmd.defenses.feasible_projector_100 import Windows100FeasibleProjector, Android100FeasibleProjector


class Windows100BaselineNet(nn.Module):
    """Deep Neural Network Classifier for 100-feature Windows EMBER representation."""

    def __init__(self, input_dim: int = 100, num_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.softmax(self.forward(x), dim=-1)


class Windows100RobustNet(nn.Module):
    """Adversarially Hardened Neural Network with Feasible Projection and Randomized Smoothing."""

    def __init__(self, input_dim: int = 100, num_classes: int = 2, smoothing_sigma: float = 0.05):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )
        self.projector = Windows100FeasibleProjector()
        self.smoothing_sigma = smoothing_sigma

    def forward(self, x: torch.Tensor, apply_defense: bool = True) -> torch.Tensor:
        if apply_defense and self.smoothing_sigma > 0 and self.training:
            noise = torch.randn_like(x) * self.smoothing_sigma
            x = x + noise
        return self.net(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.softmax(self.forward(x, apply_defense=False), dim=-1)


class Android100BaselineNet(nn.Module):
    """Deep Neural Network Classifier for 100-feature Android CICMalDroid representation."""

    def __init__(self, input_dim: int = 100, num_classes: int = 5):
        super().__init__()
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.softmax(self.forward(x), dim=-1)


class Android100RobustNet(nn.Module):
    """Adversarially Hardened Neural Network with Feasible Android Projection and Randomized Smoothing."""

    def __init__(self, input_dim: int = 100, num_classes: int = 5, smoothing_sigma: float = 0.05):
        super().__init__()
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )
        self.projector = Android100FeasibleProjector()
        self.smoothing_sigma = smoothing_sigma

    def forward(self, x: torch.Tensor, apply_defense: bool = True) -> torch.Tensor:
        if apply_defense and self.smoothing_sigma > 0 and self.training:
            noise = torch.randn_like(x) * self.smoothing_sigma
            x = x + noise
        return self.net(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.softmax(self.forward(x, apply_defense=False), dim=-1)


class Windows100CNN(nn.Module):
    """Original XC-MD 1D-CNN Classifier for 100-feature Windows EMBER representation.

    Mirrors the XC-MD Keras Conv1D architecture:
    Conv1d(1->64, k=3) -> ReLU -> MaxPool1d(2) ->
    Conv1d(64->128, k=3) -> ReLU -> MaxPool1d(2) ->
    Flatten -> Linear(2944->128) -> ReLU -> Dropout(0.3) -> Linear(128->2)
    """

    def __init__(self, input_dim: int = 100, num_classes: int = 2):
        super().__init__()
        self.input_dim = input_dim
        self.conv_block = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(64, 128, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )
        # Compute flattened dimension dynamically for arbitrary input_dim
        with torch.no_grad():
            dummy = torch.zeros(1, 1, input_dim)
            flat_dim = self.conv_block(dummy).view(1, -1).shape[1]
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept (N, 100), (N, 100, 1), or (N, 1, 100)
        if x.ndim == 2:
            x = x.unsqueeze(1)
        elif x.ndim == 3 and x.shape[1] != 1 and x.shape[2] == 1:
            x = x.permute(0, 2, 1)
        return self.classifier(self.conv_block(x))

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.softmax(self.forward(x), dim=-1)
