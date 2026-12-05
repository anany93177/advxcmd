"""Windows 100-Feature Adversarial Constraints Specification.
Maps all 100 selected EMBER 2018 features from the XC-MD research framework to
feasible physical manipulation constraints, distinguishing manipulable, frozen,
and additive monotonic features.
"""

from typing import List, Dict, Any
import json
import os

# 100 features from XC-MD EMBER dataset
with open(os.path.join(os.path.dirname(__file__), "ember", "top_feature_names.json"), "r") as f:
    WINDOWS_100_FEATURE_NAMES: List[str] = json.load(f)

# Frozen: Header flags and machine types that cause Windows PE loader failure if modified
# F692 (idx 692), F680 (idx 680), F682 (idx 682)
WINDOWS_100_FROZEN_INDICES: List[int] = [
    pos for pos, fname in enumerate(WINDOWS_100_FEATURE_NAMES)
    if int(fname.replace("F", "")) in [680, 682, 692]
]

# Manipulable: All byte histograms, byte-entropy, string statistics, slack space, and benign import/export padding
WINDOWS_100_MANIPULABLE_INDICES: List[int] = [
    pos for pos in range(len(WINDOWS_100_FEATURE_NAMES))
    if pos not in WINDOWS_100_FROZEN_INDICES
]

# Additive Monotonic: Sizing metrics, string padding, and API/export insertions that can only increase under realistic evasion
WINDOWS_100_ADDITIVE_INDICES: List[int] = [
    pos for pos, fname in enumerate(WINDOWS_100_FEATURE_NAMES)
    if (512 <= int(fname.replace("F", "")) < 616) or int(fname.replace("F", "")) in [
        616, 618, 621, 627, 638, 640, 641, 1061, 1560, 2352, 2355, 2360, 2361, 2365
    ]
]

# Strict Partition Verification: Manipulable (97) + Frozen (3) = 100
assert len(WINDOWS_100_MANIPULABLE_INDICES) == 97
assert len(WINDOWS_100_FROZEN_INDICES) == 3
assert len(WINDOWS_100_ADDITIVE_INDICES) == 28
assert set(WINDOWS_100_ADDITIVE_INDICES).issubset(set(WINDOWS_100_MANIPULABLE_INDICES))
assert len(set(WINDOWS_100_MANIPULABLE_INDICES).intersection(set(WINDOWS_100_FROZEN_INDICES))) == 0
assert len(set(WINDOWS_100_MANIPULABLE_INDICES).union(set(WINDOWS_100_FROZEN_INDICES))) == 100
