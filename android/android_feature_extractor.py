"""Android APK Feature Extractor & Feature Schema Definition.
Extracts 100 standardized static and dynamic Android malware features aligned with
the Canadian Institute for Cybersecurity (CIC) CICMalDroid 2020 benchmark.
Covers:
- Kernel System Calls (Process execution, memory mapping, timing, file I/O)
- Android Manifest Permissions (Dangerous, Signature, Normal)
- Intent Filters & Broadcast Receivers
- Dalvik / ART Opcode & Bytecode Characteristics
"""

import os
import math
import zipfile
import re
from typing import List, Dict, Any, Optional
import numpy as np

# 100 features conforming to CICMalDroid 2020 Mutual Information Top Selection
ANDROID_FEATURE_NAMES: List[str] = [
    # 1. Critical Linux Kernel System Calls (Top informativeness in CICMalDroid) (0-39)
    "sys_gettimeofday",        # Anti-analysis timing checks & frequency
    "sys_mmap2",               # Dynamic memory mapping / payload unpacking
    "sys_read",                # File and stream read operations
    "sys_open",                # Resource and file opening
    "sys_ioctl",               # Device driver / binder IPC control
    "sys_stat64",              # File status checking / anti-emulation
    "sys_write",               # Data and payload writing
    "sys_fstat64",             # File descriptor status
    "sys_close",               # File closing
    "sys_lseek",               # File seek / payload navigation
    "sys_rt_sigprocmask",      # Signal mask / anti-debug interception
    "sys_getpid",              # Process ID retrieval
    "sys_futex",               # Fast userspace locking / thread sync
    "sys_clone",               # Thread / process creation (worker injection)
    "sys_munmap",              # Memory unmapping
    "sys_brk",                 # Heap allocation
    "sys_nanosleep",           # Evasion delay sleeping
    "sys_kill",                # Process termination
    "sys_fork",                # Process forking
    "sys_execve",              # Command execution (e.g. su, sh, payload dropping)
    "sys_socket",              # Network socket creation
    "sys_connect",             # C2 remote server connection
    "sys_sendto",              # Network transmission
    "sys_recvfrom",            # Network payload reception
    "sys_ptrace",              # Anti-debugging / process inspection
    "sys_prctl",               # Process security manipulation
    "sys_getuid",              # Privilege verification
    "sys_setuid",              # Privilege escalation attempts
    "sys_access",              # File accessibility checking
    "sys_unlink",              # File deletion / anti-forensics
    "sys_rename",              # File renaming
    "sys_chmod",               # Permission escalation on dropped files
    "sys_pipe",                # Inter-process communication
    "sys_fcntl64",             # File control
    "sys_getdents64",          # Directory enumeration
    "sys_poll",                # I/O multiplexing
    "sys_select",              # Synchronous I/O
    "sys_statfs64",            # Filesystem statistics
    "sys_sched_yield",         # CPU thread yielding
    "sys_mprotect",            # Memory page protection modification (W^X violation)

    # 2. Android Manifest Dangerous Permissions (40-69)
    "perm_INTERNET",
    "perm_READ_PHONE_STATE",       # IMEI, IMSI harvesting
    "perm_SEND_SMS",               # Premium rate SMS fraud
    "perm_RECEIVE_SMS",            # OTP / 2FA interception
    "perm_READ_SMS",               # SMS stealing
    "perm_WRITE_SMS",
    "perm_RECEIVE_BOOT_COMPLETED", # Device restart persistence
    "perm_ACCESS_FINE_LOCATION",   # Geolocation tracking
    "perm_ACCESS_COARSE_LOCATION",
    "perm_WRITE_EXTERNAL_STORAGE",
    "perm_READ_EXTERNAL_STORAGE",
    "perm_CAMERA",                 # Spyware image capture
    "perm_RECORD_AUDIO",           # Spyware audio recording
    "perm_READ_CONTACTS",          # Contact harvesting
    "perm_WRITE_CONTACTS",
    "perm_CALL_PHONE",             # Unauthorized dialing
    "perm_READ_CALL_LOG",
    "perm_WRITE_CALL_LOG",
    "perm_SYSTEM_ALERT_WINDOW",    # Banking overlay injection attacks
    "perm_REQUEST_INSTALL_PACKAGES",# Dropper / payload loader
    "perm_WAKE_LOCK",
    "perm_ACCESS_NETWORK_STATE",
    "perm_ACCESS_WIFI_STATE",
    "perm_CHANGE_WIFI_STATE",
    "perm_GET_TASKS",              # Top activity monitoring (overlay trigger)
    "perm_KILL_BACKGROUND_PROCESSES",
    "perm_RECEIVE_MMS",
    "perm_WRITE_SETTINGS",
    "perm_VIBRATE",
    "perm_FLASHLIGHT",

    # 3. Intent Filters, Broadcast Receivers & Android APIs (70-84)
    "intent_BOOT_COMPLETED",
    "intent_SMS_RECEIVED",
    "intent_NEW_OUTGOING_CALL",
    "intent_CONNECTIVITY_CHANGE",
    "intent_USER_PRESENT",         # Screen unlock detection
    "intent_BATTERY_LOW",
    "intent_PACKAGE_ADDED",        # Watch for security app install
    "intent_SCREEN_OFF",
    "intent_SCREEN_ON",
    "api_telephony_manager",
    "api_crypto_cipher",
    "api_http_client",
    "api_runtime_exec",
    "api_dex_class_loader",        # Dynamic code loading
    "api_base64_decode",

    # 4. APK Structural, DEX & Signature Metrics (85-99)
    "apk_file_size_kb",
    "dex_file_size_kb",
    "num_dex_files",
    "num_activities",
    "num_services",
    "num_receivers",
    "num_providers",
    "num_dangerous_permissions",
    "permission_density",
    "ratio_system_calls_to_apis",
    "dex_entropy",
    "has_native_arm_libs",         # .so library presence
    "has_anti_emulation_strings",  # 'goldfish', 'qemu', 'generic', etc.
    "has_hardcoded_ip_addresses",
    "uses_reflection_count"
]

# Android Malware Category Names (CICMalDroid 5-class schema)
CICMALDROID_CLASSES: Dict[int, str] = {
    0: "Adware",
    1: "Banking",
    2: "SMS Malware",
    3: "Riskware",
    4: "Benign"
}

# Features that adversaries CAN perturb in an APK without breaking execution
# Category 1: Harmless Manifest Permission padding (additive)
# Category 2: Dummy Intent Filter insertion
# Category 3: Resource & file padding
# Category 4: Anti-analysis delay timing (sleep scaling)
ANDROID_MANIPULABLE_INDICES: List[int] = [
    # Permission padding (can add harmless extra permissions)
    40, 60, 61, 62, 63, 64, 65, 68, 69,
    # Intent padding (can declare dummy intent filters)
    70, 73, 74, 75, 76, 77, 78,
    # APK structural padding
    85, 86, 88, 89, 90, 91,
    # Timing delay injection
    0, 16, 38,
    # Benign string / reflection padding
    98, 99
]

# Features that can only increase in value in realistic APK manipulations (cannot delete declared permissions/activities)
ANDROID_ADDITIVE_INDICES: List[int] = [
    40, 60, 61, 62, 63, 64, 65, 68, 69, # Perms
    70, 73, 74, 75, 76, 77, 78,         # Intents
    85, 86, 88, 89, 90, 91,             # Sizes & components
    92, 93                               # Perm count & density
]

# Strict Partition: 27 Manipulable + 73 Frozen = 100 Features Total
ANDROID_FROZEN_INDICES: List[int] = [
    i for i in range(len(ANDROID_FEATURE_NAMES)) if i not in ANDROID_MANIPULABLE_INDICES
]

# High-Level Semantic Security Domains for Android
ANDROID_SEMANTIC_DOMAINS: Dict[str, List[int]] = {
    "Process Execution & System Calls": list(range(0, 40)),
    "Financial & Surveillance Permissions": [41, 42, 43, 44, 45, 47, 48, 51, 52, 53, 58, 59],
    "Persistence & Background Services": [46, 54, 60, 64, 65, 70, 71, 72, 73, 74, 89, 90],
    "Network & C2 Communication": [20, 21, 22, 23, 40, 61, 62, 63, 81, 97],
    "Dynamic Unpacking & Anti-Analysis": [0, 1, 10, 14, 16, 24, 25, 83, 84, 94, 95, 96, 99],
    "Package Structural Integrity": [85, 86, 87, 88, 91, 92, 93]
}


class AndroidFeatureExtractor:
    """Extracts 100-dimensional standardized feature vectors for Android malware detection."""

    def __init__(self):
        self.feature_names = ANDROID_FEATURE_NAMES
        self.num_features = len(ANDROID_FEATURE_NAMES)
        self.classes = CICMALDROID_CLASSES
        self.manipulable_indices = ANDROID_MANIPULABLE_INDICES
        self.additive_indices = ANDROID_ADDITIVE_INDICES
        self.semantic_domains = ANDROID_SEMANTIC_DOMAINS

    def get_feature_dict(self, vector: np.ndarray) -> Dict[str, float]:
        """Maps numerical vector to feature names."""
        return {name: float(vector[i]) for i, name in enumerate(self.feature_names)}

    def extract_from_apk(self, apk_path: str) -> np.ndarray:
        """Extracts 100-dimensional feature vector statically from an APK file.
        Uses safe static inspection of ZIP archive, DEX bytecode strings,
        and AndroidManifest without executing any untrusted code.
        """
        if not os.path.exists(apk_path):
            raise FileNotFoundError(f"APK file not found: {apk_path}")
        if not zipfile.is_zipfile(apk_path):
            raise ValueError(f"File is not a valid ZIP/APK archive: {apk_path}")

        features = np.zeros(self.num_features, dtype=np.float32)
        apk_size_kb = os.path.getsize(apk_path) / 1024.0

        with zipfile.ZipFile(apk_path, "r") as zf:
            file_list = zf.namelist()
            dex_files = [f for f in file_list if f.endswith(".dex")]
            dex_bytes_all = bytearray()

            for dex_f in dex_files:
                try:
                    dex_bytes_all.extend(zf.read(dex_f))
                except Exception:
                    pass

            manifest_bytes = b""
            if "AndroidManifest.xml" in file_list:
                try:
                    manifest_bytes = zf.read("AndroidManifest.xml")
                except Exception:
                    pass

            # Combined string content from static inspection
            searchable_bytes = bytes(dex_bytes_all) + manifest_bytes
            searchable_text = searchable_bytes.decode("latin1", errors="ignore")

            # 1. System Calls (0-39)
            for i in range(40):
                feat_name = self.feature_names[i]
                syscall_name = feat_name.replace("sys_", "")
                # Count occurrences of syscall name in bytecode strings
                count = searchable_text.count(syscall_name)
                features[i] = float(min(count, 50.0))

            # 2. Manifest Dangerous Permissions (40-69)
            dangerous_count = 0
            for i in range(40, 70):
                feat_name = self.feature_names[i]
                perm_suffix = feat_name.replace("perm_", "")
                has_perm = (perm_suffix in searchable_text) or (f"android.permission.{perm_suffix}" in searchable_text)
                features[i] = 1.0 if has_perm else 0.0
                if has_perm:
                    dangerous_count += 1

            # 3. Intent Filters & APIs (70-84)
            for i in range(70, 80):
                feat_name = self.feature_names[i]
                intent_suffix = feat_name.replace("intent_", "")
                has_intent = (intent_suffix in searchable_text) or (f"android.intent.action.{intent_suffix}" in searchable_text)
                features[i] = 1.0 if has_intent else 0.0

            api_mappings = {
                "api_telephony_manager": ["TelephonyManager", "getDeviceId", "getSubscriberId"],
                "api_crypto_cipher": ["javax/crypto/Cipher", "Cipher.getInstance", "AES", "DES"],
                "api_http_client": ["HttpURLConnection", "HttpClient", "okhttp3"],
                "api_runtime_exec": ["Runtime.getRuntime().exec", "java/lang/Runtime;->exec"],
                "api_dex_class_loader": ["DexClassLoader", "PathClassLoader"],
                "api_base64_decode": ["android/util/Base64;->decode", "Base64.decode"]
            }
            for i in range(80, 85):
                feat_name = self.feature_names[i]
                tokens = api_mappings.get(feat_name, [])
                count = sum(searchable_text.count(tok) for tok in tokens)
                features[i] = float(min(count, 30.0))

            # 4. Structural, DEX & Signature Metrics (85-99)
            dex_size_kb = len(dex_bytes_all) / 1024.0
            num_dex = len(dex_files)
            num_activities = searchable_text.count("activity")
            num_services = searchable_text.count("service")
            num_receivers = searchable_text.count("receiver")
            num_providers = searchable_text.count("provider")

            # Shannon Entropy of DEX bytes
            dex_entropy = 0.0
            if len(dex_bytes_all) > 0:
                counts = np.bincount(np.frombuffer(dex_bytes_all, dtype=np.uint8), minlength=256)
                probs = counts[counts > 0] / len(dex_bytes_all)
                dex_entropy = float(-np.sum(probs * np.log2(probs)))

            has_native_arm = any("lib/arm" in f or "lib/aarch64" in f for f in file_list)
            has_anti_emul = any(s in searchable_text.lower() for s in ["goldfish", "qemu", "vbox", "nox", "genymotion"])
            ip_pattern = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
            has_hardcoded_ip = 1.0 if bool(ip_pattern.search(searchable_text)) else 0.0
            reflection_count = float(searchable_text.count("java/lang/reflect"))

            total_components = max(1, num_activities + num_services + num_receivers + num_providers)
            perm_density = dangerous_count / float(total_components)
            syscall_sum = float(np.sum(features[:40]))
            api_sum = float(np.sum(features[80:85])) + 1.0
            ratio_syscall_api = syscall_sum / api_sum

            features[85] = float(apk_size_kb)
            features[86] = float(dex_size_kb)
            features[87] = float(num_dex)
            features[88] = float(num_activities)
            features[89] = float(num_services)
            features[90] = float(num_receivers)
            features[91] = float(num_providers)
            features[92] = float(dangerous_count)
            features[93] = float(perm_density)
            features[94] = float(ratio_syscall_api)
            features[95] = float(dex_entropy)
            features[96] = 1.0 if has_native_arm else 0.0
            features[97] = 1.0 if has_anti_emul else 0.0
            features[98] = has_hardcoded_ip
            features[99] = reflection_count

        return features

    def extract_batch(self, apk_paths: List[str]) -> np.ndarray:
        """Extracts features for a list of APK paths into a 2D numpy array."""
        features_list = []
        for path in apk_paths:
            features_list.append(self.extract_from_apk(path))
        return np.array(features_list, dtype=np.float32)
