"""Android 100-Feature Adversarial Constraints Specification.
Maps all 100 selected CICMalDroid features from the XC-MD research framework to
feasible physical manipulation constraints, distinguishing manipulable, frozen,
and additive monotonic features.
"""

from typing import List, Dict, Any
import json
import os

with open(os.path.join(os.path.dirname(__file__), "..", "data", "maldroid", "top_feature_names.json"), "r") as f:
    ANDROID_100_FEATURE_NAMES: List[str] = json.load(f)

FROZEN_TOKENS = [
    "execve", "mprotect", "clone", "exit", "isAdminActive", "getDeviceId",
    "getSubscriberId", "getLine1Number", "setpriority", "getpriority",
    "chmod", "fchmod", "fchown32", "prctl", "sigaction", "sigaltstack",
    "sigprocmask", "wait4", "statfs64", "flock"
]

# Frozen: Critical kernel execution syscalls and privileged capability checks that adversaries cannot delete without breaking malware execution
ANDROID_100_FROZEN_INDICES: List[int] = [
    pos for pos, fname in enumerate(ANDROID_100_FEATURE_NAMES)
    if any(tok.lower() == fname.lower() for tok in FROZEN_TOKENS)
]

# Manipulable: Harmless benign system calls, dummy intent filters, filesystem/network padding
ANDROID_100_MANIPULABLE_INDICES: List[int] = [
    pos for pos in range(len(ANDROID_100_FEATURE_NAMES))
    if pos not in ANDROID_100_FROZEN_INDICES
]

# Additive: Features that can only increase under realistic non-destructive APK evasion constraints (e.g. padding files, adding benign network queries)
ANDROID_100_ADDITIVE_INDICES: List[int] = [
    pos for pos, fname in enumerate(ANDROID_100_FEATURE_NAMES)
    if any(prefix in fname for prefix in [
        "FS_", "NETWORK_", "CREATE_", "mkdir", "nanosleep", "gettimeofday",
        "clock_gettime", "getPackageInfo", "getApplicationInfo", "getDisplayInfo", "getInstallerPackageName"
    ])
]

# Strict Partition Verification: Manipulable (80) + Frozen (20) = 100
assert len(ANDROID_100_MANIPULABLE_INDICES) == 80
assert len(ANDROID_100_FROZEN_INDICES) == 20
assert len(ANDROID_100_ADDITIVE_INDICES) == 23
assert set(ANDROID_100_ADDITIVE_INDICES).issubset(set(ANDROID_100_MANIPULABLE_INDICES))
assert len(set(ANDROID_100_MANIPULABLE_INDICES).intersection(set(ANDROID_100_FROZEN_INDICES))) == 0
assert len(set(ANDROID_100_MANIPULABLE_INDICES).union(set(ANDROID_100_FROZEN_INDICES))) == 100
