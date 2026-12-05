"""Android APK Feasibility Constraints & Defensive Layers.
Enforces physical APK packaging validity constraints:
- Manifest permissions can only be monotonically added (cannot remove declared permissions needed by payload).
- Kernel system calls required for application functionality cannot be zeroed out.
- APK components (activities, services, providers) cannot be deleted without breaking package integrity.
"""

from typing import List, Optional
import torch
import torch.nn as nn
from adv_xcmd.android.android_feature_extractor import ANDROID_MANIPULABLE_INDICES, ANDROID_ADDITIVE_INDICES


class AndroidFeasibleProjector:
    """Projects adversarial candidate vectors onto feasible APK manipulation space."""

    def __init__(
        self,
        manipulable_indices: Optional[List[int]] = None,
        additive_indices: Optional[List[int]] = None
    ):
        self.manipulable_indices = manipulable_indices or ANDROID_MANIPULABLE_INDICES
        self.additive_indices = additive_indices or ANDROID_ADDITIVE_INDICES

    def project_perturbation(
        self,
        x_clean: torch.Tensor,
        x_adv: torch.Tensor,
        enforce_non_decreasing: bool = True
    ) -> torch.Tensor:
        """Projects adversarial vector x_adv back onto feasible APK parameter space."""
        x_projected = x_adv.clone()
        num_features = x_clean.shape[-1]

        # 1. Freeze non-manipulable features (core system calls, sensitive API signatures)
        non_manipulable = [i for i in range(num_features) if i not in self.manipulable_indices]
        if non_manipulable:
            x_projected[..., non_manipulable] = x_clean[..., non_manipulable]

        # 2. Enforce non-decreasing constraint on additive features (permission padding, component addition)
        if enforce_non_decreasing:
            for idx in self.additive_indices:
                if idx < num_features:
                    x_projected[..., idx] = torch.maximum(x_projected[..., idx], x_clean[..., idx])

        return x_projected


class AndroidFeatureSanitizationLayer(nn.Module):
    """Clips extreme outlier values to prevent extreme numerical overflow attacks."""

    def __init__(self, clip_min: float = -5.0, clip_max: float = 5.0):
        super().__init__()
        self.clip_min = clip_min
        self.clip_max = clip_max

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x, min=self.clip_min, max=self.clip_max)
