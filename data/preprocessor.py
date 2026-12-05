"""Data Preprocessor for Adv-XCMD.
Handles feature scaling, tensor conversion, train/val/test splits,
and PyTorch Dataset / DataLoader generation.
"""

import pickle
import os
from typing import Tuple, Optional
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


class PEBinaryDataset(Dataset):
    """PyTorch Dataset wrapper for static PE feature vectors."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


class DataPreprocessor:
    """Scales feature matrices and prepares train/val/test data splits."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.is_fitted = False

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fits scaler on training data and transforms."""
        X_scaled = self.scaler.fit_transform(X).astype(np.float32)
        self.is_fitted = True
        return X_scaled

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transforms data using existing fitted scaler."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted before transforming data.")
        return self.scaler.transform(X).astype(np.float32)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """Reverts scaled features back to original scale."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted before inverse transforming.")
        return self.scaler.inverse_transform(X).astype(np.float32)

    def split_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        test_size: float = 0.2,
        val_size: float = 0.1,
        random_seed: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Splits raw dataset into Train, Validation, and Test partitions."""
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_seed, stratify=y
        )
        
        adjusted_val_size = val_size / (1.0 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val, test_size=adjusted_val_size, random_state=random_seed, stratify=y_train_val
        )
        
        # Fit scaler on train only to prevent data leakage
        X_train_scaled = self.fit_transform(X_train)
        X_val_scaled = self.transform(X_val)
        X_test_scaled = self.transform(X_test)
        
        return X_train_scaled, y_train, X_val_scaled, y_val, X_test_scaled, y_test

    def create_loaders(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        batch_size: int = 64
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """Creates PyTorch DataLoaders for train, val, and test splits."""
        train_ds = PEBinaryDataset(X_train, y_train)
        val_ds = PEBinaryDataset(X_val, y_val)
        test_ds = PEBinaryDataset(X_test, y_test)
        
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
        
        return train_loader, val_loader, test_loader

    def save(self, filepath: str) -> None:
        """Saves fitted scaler to disk."""
        try:
            os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        except OSError:
            pass
        with open(filepath, "wb") as f:
            pickle.dump(self.scaler, f)

    def load(self, filepath: str) -> None:
        """Loads fitted scaler from disk."""
        with open(filepath, "rb") as f:
            self.scaler = pickle.load(f)
        self.is_fitted = True
