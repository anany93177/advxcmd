"""Dataset Generator for Benchmark Malware Analysis.
Generates realistic, statistically grounded PE feature vectors conforming
to standard malware distributions (EMBER / BODMAS benchmark characteristics).
"""

import os
from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd
from adv_xcmd.data.pe_feature_extractor import FEATURE_NAMES, MANIPULABLE_FEATURE_INDICES


class MalwareDatasetGenerator:
    """Generates synthetic benchmark datasets for training and adversarial evaluation."""

    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
        np.random.seed(random_seed)
        self.feature_names = FEATURE_NAMES
        self.num_features = len(FEATURE_NAMES)

    def generate_benign_sample(self) -> np.ndarray:
        """Generates a realistic benign executable feature vector with continuous distributions."""
        vec = np.zeros(self.num_features, dtype=np.float32)
        
        # 1. Size: Log-normal distribution reflecting legitimate software (100KB - 15MB)
        file_size = float(np.exp(np.random.normal(loc=6.8, scale=0.9)) + 80.0)
        vec[0] = file_size
        expansion = float(np.random.uniform(1.02, 1.75))
        vec[1] = file_size * expansion
        vec[2] = vec[1] / (vec[0] + 1e-5)
        vec[3] = float(np.random.binomial(1, 0.68)) # Debug info
        vec[4] = float(np.random.binomial(1, 0.82)) # Relocations
        vec[5] = float(np.random.binomial(1, 0.86)) # Resources
        vec[6] = float(np.random.binomial(1, 0.65)) # Authenticode signed
        
        # 2. Header
        vec[7] = float(np.random.binomial(1, 0.42)) # x86
        vec[8] = 1.0 - vec[7]                       # x64
        vec[9] = float(np.random.binomial(1, 0.78)) # GUI
        vec[10] = 1.0 - vec[9]                      # Console
        vec[11] = float(np.random.randint(2, 6))
        vec[12] = float(np.random.randint(3, 9))
        
        # 3. Section properties: Moderate entropy with realistic spread
        vec[13] = float(np.random.poisson(lam=4.2) + 2) # 3 to 8 sections
        mean_entropy = float(np.random.normal(loc=5.6, scale=0.65))
        mean_entropy = float(np.clip(mean_entropy, 3.8, 7.3))
        vec[14] = mean_entropy
        vec[15] = float(np.clip(mean_entropy - np.random.uniform(0.8, 2.2), 1.0, 5.5))
        vec[16] = float(np.clip(mean_entropy + np.random.uniform(0.4, 1.4), 5.2, 7.6))
        # Realistic overlap on entropy variance
        vec[17] = float(np.clip(np.random.normal(loc=0.52, scale=0.18), 0.15, 1.10))
        vec[18] = file_size * float(np.random.uniform(0.30, 0.60)) # Code size
        vec[19] = file_size * float(np.random.uniform(0.18, 0.45)) # Init data
        vec[20] = file_size * float(np.random.uniform(0.01, 0.12)) # Uninit data
        vec[21] = float(np.random.randint(1, 3)) # Executable sections
        vec[22] = float(np.random.randint(1, 4)) # Writable sections
        vec[23] = float(np.random.binomial(1, 0.04)) # Rarely both in benign JIT/legacy
        vec[24] = float(np.random.binomial(1, 0.06)) # Some benign packers use non-std names
        
        # 4. Imports: Rich standard libraries with natural variance
        vec[25] = float(np.random.poisson(lam=6.5) + 2) # DLL count (3 to 18)
        func_count = float(np.exp(np.random.normal(loc=4.5, scale=0.6)) + 15.0)
        vec[26] = float(np.clip(func_count, 20.0, 300.0))
        vec[27] = float(np.random.poisson(lam=0.15)) # Occasional memory management APIs
        vec[28] = float(np.random.poisson(lam=1.4))  # Routine registry
        vec[29] = float(np.random.poisson(lam=1.8))  # Standard network
        vec[30] = float(np.random.poisson(lam=0.7))  # Standard crypto
        vec[31] = float(np.random.poisson(lam=5.2))  # Regular file IO
        vec[32] = float(np.random.poisson(lam=0.12)) # DRM / anti-cheat anti-debug
        vec[33] = float(np.random.poisson(lam=1.8))  # Dynamic loading
        vec[34] = float(np.random.poisson(lam=0.4))  # Persistence
        vec[35] = vec[26] / (vec[25] + 1e-5)
        vec[36] = float(np.random.binomial(1, 0.98)) # kernel32
        vec[37] = float(np.random.binomial(1, 0.82)) # advapi32
        vec[38] = float(np.random.binomial(1, 0.85)) # user32
        vec[39] = float(np.random.binomial(1, 0.38)) # ws2_32
        
        # 5. Exports
        vec[40] = float(np.random.poisson(lam=0.5))
        vec[41] = 1.0 if vec[40] > 0 else 0.0
        vec[42] = vec[40] / (vec[26] + 1e-5)
        
        # 6. Byte & String distributions
        vec[43] = float(np.clip(np.random.normal(loc=0.44, scale=0.07), 0.22, 0.62)) # Printable
        vec[44] = float(np.clip(np.random.normal(loc=0.23, scale=0.06), 0.06, 0.40)) # Null bytes
        vec[45] = float(np.clip(np.random.normal(loc=0.24, scale=0.06), 0.10, 0.44)) # High bytes
        vec[46] = float(np.random.poisson(lam=1.2))
        vec[47] = float(np.random.poisson(lam=0.15))
        vec[48] = float(np.random.poisson(lam=2.6))
        vec[49] = float(np.random.poisson(lam=0.10)) # Occasional admin scripts
        vec[50] = float(np.random.uniform(0.20, 0.33))
        vec[51] = float(np.random.uniform(0.24, 0.36))
        vec[52] = float(np.random.uniform(0.16, 0.26))
        vec[53] = float(np.random.uniform(0.12, 0.22))
        vec[54] = float(np.random.normal(loc=0.96, scale=0.03))
        
        return vec

    def generate_malware_sample(self) -> np.ndarray:
        """Generates a realistic malware executable feature vector with continuous distributions."""
        vec = np.zeros(self.num_features, dtype=np.float32)
        
        # 1. Size: Often compact, packed droppers or loaders, but overlapping with benign (30KB - 6MB)
        file_size = float(np.exp(np.random.normal(loc=5.8, scale=1.1)) + 30.0)
        vec[0] = file_size
        expansion = float(np.random.uniform(1.18, 3.20))
        vec[1] = file_size * expansion
        vec[2] = vec[1] / (vec[0] + 1e-5)
        vec[3] = float(np.random.binomial(1, 0.24)) # Stripped debug info common
        vec[4] = float(np.random.binomial(1, 0.38)) # Relocations
        vec[5] = float(np.random.binomial(1, 0.62)) # Resources
        vec[6] = float(np.random.binomial(1, 0.12)) # Occasional stolen cert
        
        # 2. Header
        vec[7] = float(np.random.binomial(1, 0.62)) # High x86 prevalence
        vec[8] = 1.0 - vec[7]
        vec[9] = float(np.random.binomial(1, 0.64)) # GUI
        vec[10] = 1.0 - vec[9]
        vec[11] = float(np.random.randint(1, 5))
        vec[12] = float(np.random.randint(2, 7))
        
        # 3. Section properties: Higher entropy due to packing/encryption, with natural overlap
        vec[13] = float(np.random.poisson(lam=3.2) + 2) # 2 to 7 sections
        mean_entropy = float(np.random.normal(loc=6.8, scale=0.65))
        mean_entropy = float(np.clip(mean_entropy, 4.8, 7.98))
        vec[14] = mean_entropy
        vec[15] = float(np.clip(mean_entropy - np.random.uniform(1.0, 2.6), 2.2, 6.2))
        vec[16] = float(np.clip(mean_entropy + np.random.uniform(0.3, 0.9), 6.5, 7.99))
        # Realistic overlap on entropy variance
        vec[17] = float(np.clip(np.random.normal(loc=0.88, scale=0.28), 0.35, 1.80))
        vec[18] = file_size * float(np.random.uniform(0.18, 0.45))
        vec[19] = file_size * float(np.random.uniform(0.35, 0.75))
        vec[20] = file_size * float(np.random.uniform(0.04, 0.28))
        vec[21] = float(np.random.randint(1, 3))
        vec[22] = float(np.random.randint(2, 5))
        vec[23] = float(np.random.binomial(1, 0.58)) # Writable AND Executable in packed
        vec[24] = float(np.random.binomial(1, 0.46)) # Abnormal section names (UPX, etc.)
        
        # 4. Imports: Lower import count with suspicious density, but overlapping
        vec[25] = float(np.random.poisson(lam=3.2) + 1) # DLL count (1 to 9)
        func_count = float(np.exp(np.random.normal(loc=3.4, scale=0.7)) + 6.0)
        vec[26] = float(np.clip(func_count, 8.0, 140.0))
        vec[27] = float(np.random.poisson(lam=1.8))  # Process injection APIs
        vec[28] = float(np.random.poisson(lam=2.8))  # Registry tampering
        vec[29] = float(np.random.poisson(lam=3.4))  # Network beacons
        vec[30] = float(np.random.poisson(lam=1.9))  # Ransomware / crypto
        vec[31] = float(np.random.poisson(lam=3.8))  # Dropper file IO
        vec[32] = float(np.random.poisson(lam=1.5))  # Anti-debug APIs
        vec[33] = float(np.random.poisson(lam=2.6))  # Dynamic loading
        vec[34] = float(np.random.poisson(lam=1.4))  # Persistence
        vec[35] = vec[26] / (vec[25] + 1e-5)
        vec[36] = float(np.random.binomial(1, 0.94)) # kernel32
        vec[37] = float(np.random.binomial(1, 0.68)) # advapi32
        vec[38] = float(np.random.binomial(1, 0.58)) # user32
        vec[39] = float(np.random.binomial(1, 0.58)) # ws2_32
        
        # 5. Exports
        vec[40] = float(np.random.poisson(lam=0.15))
        vec[41] = 1.0 if vec[40] > 0 else 0.0
        vec[42] = vec[40] / (vec[26] + 1e-5)
        
        # 6. Byte & String distributions
        vec[43] = float(np.clip(np.random.normal(loc=0.33, scale=0.08), 0.14, 0.52)) # Printable
        vec[44] = float(np.clip(np.random.normal(loc=0.13, scale=0.06), 0.02, 0.32)) # Null bytes
        vec[45] = float(np.clip(np.random.normal(loc=0.38, scale=0.08), 0.18, 0.65)) # High bytes
        vec[46] = float(np.random.poisson(lam=2.8))
        vec[47] = float(np.random.poisson(lam=1.2))
        vec[48] = float(np.random.poisson(lam=2.8))
        vec[49] = float(np.random.poisson(lam=1.6))
        vec[50] = float(np.random.uniform(0.20, 0.29))
        vec[51] = float(np.random.uniform(0.21, 0.29))
        vec[52] = float(np.random.uniform(0.20, 0.28))
        vec[53] = float(np.random.uniform(0.18, 0.28))
        vec[54] = float(np.random.normal(loc=0.94, scale=0.04))
        
        return vec

    def generate_dataset(self, n_samples: int = 2000, malware_ratio: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        """Generates a balanced dataset of feature vectors and labels (0=Benign, 1=Malware)."""
        n_malware = int(n_samples * malware_ratio)
        n_benign = n_samples - n_malware
        
        X = np.zeros((n_samples, self.num_features), dtype=np.float32)
        y = np.zeros(n_samples, dtype=np.int64)
        
        for i in range(n_benign):
            X[i] = self.generate_benign_sample()
            y[i] = 0
            
        for i in range(n_malware):
            idx = n_benign + i
            X[idx] = self.generate_malware_sample()
            y[idx] = 1
            
        # Shuffle indices
        indices = np.random.permutation(n_samples)
        return X[indices], y[indices]

    def save_dataset_csv(self, X: np.ndarray, y: np.ndarray, filepath: str) -> None:
        """Saves dataset to CSV with standard header names."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        df = pd.DataFrame(X, columns=self.feature_names)
        df["label"] = y
        df.to_csv(filepath, index=False)
