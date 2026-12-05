"""Feasible Perturbation Projectors for 100-Feature Cross-Platform Pipelines.
Enforces physical domain feasibility constraints on adversarial vectors:
1. Windows 100-feature EMBER PE constraints:
   - Freezes 3 critical header/machine features (F692, F680, F682).
   - Enforces non-decreasing monotonicity on 28 additive sizing/padding features.
2. Android 100-feature CICMalDroid APK constraints:
   - Freezes 20 core kernel execution syscalls and privilege checks.
   - Enforces non-decreasing monotonicity on 23 filesystem/network padding features.
"""

from typing import List, Optional
import torch
import torch.nn as nn
from adv_xcmd.data.windows_100_constraints import WINDOWS_100_MANIPULABLE_INDICES, WINDOWS_100_ADDITIVE_INDICES
from adv_xcmd.android.android_100_constraints import ANDROID_100_MANIPULABLE_INDICES, ANDROID_100_ADDITIVE_INDICES


class Windows100FeasibleProjector:
    """Projects adversarial candidate vectors onto feasible PE binary space for 100-feature EMBER."""

    def __init__(self):
        self.manipulable_indices = WINDOWS_100_MANIPULABLE_INDICES
        self.additive_indices = WINDOWS_100_ADDITIVE_INDICES
        self.frozen_indices = [i for i in range(100) if i not in self.manipulable_indices]

    def project_perturbation(
        self,
        x_clean: torch.Tensor,
        x_adv: torch.Tensor,
        enforce_non_decreasing: bool = True
    ) -> torch.Tensor:
        """Projects x_adv back to valid PE domain."""
        x_proj = x_adv.clone()
        dim = x_clean.shape[-1]
        frozen_idx = [i for i in self.frozen_indices if i < dim]
        additive_idx = [i for i in self.additive_indices if i < dim]

        # 1. Reset non-manipulable (frozen) features to clean values
        if frozen_idx:
            x_proj[..., frozen_idx] = x_clean[..., frozen_idx]

        # 2. Enforce non-decreasing constraints on additive features
        if enforce_non_decreasing:
            for idx in additive_idx:
                x_proj[..., idx] = torch.maximum(x_proj[..., idx], x_clean[..., idx])

        return x_proj


class Android100FeasibleProjector:
    """Projects adversarial candidate vectors onto feasible APK binary space for 100-feature CICMalDroid."""

    def __init__(self):
        self.manipulable_indices = ANDROID_100_MANIPULABLE_INDICES
        self.additive_indices = ANDROID_100_ADDITIVE_INDICES
        self.frozen_indices = [i for i in range(100) if i not in self.manipulable_indices]

    def project_perturbation(
        self,
        x_clean: torch.Tensor,
        x_adv: torch.Tensor,
        enforce_non_decreasing: bool = True
    ) -> torch.Tensor:
        """Projects x_adv back to valid Android APK domain."""
        x_proj = x_adv.clone()
        dim = x_clean.shape[-1]
        frozen_idx = [i for i in self.frozen_indices if i < dim]
        additive_idx = [i for i in self.additive_indices if i < dim]

        # 1. Reset non-manipulable (frozen) syscalls / privileges to clean values
        if frozen_idx:
            x_proj[..., frozen_idx] = x_clean[..., frozen_idx]

        # 2. Enforce non-decreasing constraints on additive features
        if enforce_non_decreasing:
            for idx in additive_idx:
                x_proj[..., idx] = torch.maximum(x_proj[..., idx], x_clean[..., idx])

        return x_proj
