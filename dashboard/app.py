"""ADV-XCMD: Cross-Platform Malware Detector + Adversarial Defense Dashboard.

Preserves the clean original XC-MD dashboard layout (Android APK, Windows EXE,
SHAP Explanations, About) and adds a single unified Adversarial tab for evasion
testing, robust defense comparison, XAI stability, and optional DP shielding.
"""

import json
import os
import sys
import types

# Cap BLAS/OMP threads on Windows before importing heavy math libraries
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
import torch

DASHBOARD_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.abspath(os.path.join(DASHBOARD_DIR, ".."))
SRC_DIR = os.path.abspath(os.path.join(DASHBOARD_DIR, "..", ".."))

for p in [SRC_DIR, PKG_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

if "adv_xcmd" not in sys.modules:
    try:
        import adv_xcmd  # noqa: F401
    except ImportError:
        _pkg = types.ModuleType("adv_xcmd")
        _pkg.__path__ = [PKG_DIR]
        _pkg.__file__ = os.path.join(PKG_DIR, "__init__.py")
        _pkg.__package__ = "adv_xcmd"
        sys.modules["adv_xcmd"] = _pkg

from adv_xcmd.attacks.attacks_100 import FGSM100, PGD100
from adv_xcmd.explainer.explanation_masker import (
    ANDROID_100_SEMANTIC_DOMAINS,
    PE_100_SEMANTIC_DOMAINS,
    ExplanationMasker,
    PrivacyAccountant,
)
from adv_xcmd.explainer.stability_metrics import ExplanationStabilityEvaluator
from adv_xcmd.explainer.xai_engine import IntegratedGradientsExplainer, LIMETabularExplainerWrapper
from adv_xcmd.models.portable_models import (
    PortableRandomForest,
    PortableStandardScaler,
    load_portable_xgb,
)
from adv_xcmd.models.xcmd_100_net import (
    Android100BaselineNet,
    Android100RobustNet,
    Windows100BaselineNet,
    Windows100RobustNet,
)

# -----------------------------------------------------------------------------
# PAGE CONFIG & ORIGINAL XC-MD DARK THEME CSS
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="XC-MD | Cross-Platform Malware Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
html, body, [class*="css"] {
    font-family: 'Inter', 'Segoe UI', sans-serif;
    background-color: #0D1B2A;
    color: #cbd5e1;
}
.stApp { background-color: #0D1B2A; }

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 0.6rem; padding-bottom: 2rem; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background-color: #0a1520;
    border-bottom: 1px solid #1e3a5f;
    gap: 0px;
}
.stTabs [data-baseweb="tab"] {
    background-color: #0a1520;
    color: #8899A6;
    border: none;
    border-bottom: 2px solid transparent;
    padding: 14px 24px;
    font-size: 13px;
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background-color: #0D1B2A;
    color: #5DCAA5;
    border-bottom: 2px solid #00A896;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background-color: #0D1B2A;
    border: 1.5px dashed #1e3a5f;
    border-radius: 8px;
    padding: 8px;
}
[data-testid="stFileUploader"] label { color: #8899A6 !important; }

/* Buttons */
.stButton > button {
    background-color: #00A896;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    font-size: 14px;
    padding: 12px 24px;
    width: 100%;
    transition: background 0.2s;
}
.stButton > button:hover { background-color: #028090; color: white; }

/* Metrics / info boxes */
[data-testid="metric-container"] {
    background-color: #0a1520;
    border: 1px solid #1e3a5f;
    border-radius: 8px;
    padding: 12px;
}

/* Plot area */
[data-testid="stpyplot"] {
    background-color: #0a1520;
    border: 1px solid #1e3a5f;
    border-radius: 10px;
}

hr { border-color: #1e3a5f; }
</style>
""",
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# LOAD MODELS & DATA (Cached once, preserves test contract)
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading XC-MD & Adversarial Defense models...")
def load_system_assets():
    """Load trained checkpoints, scalers, real test slices, and Phase 3 reports."""
    rep_dir = os.path.join(PKG_DIR, "reports")
    data_dir = os.path.join(PKG_DIR, "data")
    diag_dir = os.path.join(PKG_DIR, "diagrams_and_graphs")

    with open(os.path.join(rep_dir, "phase3", "phase3_attack_evaluation.json"), "r") as f:
        attack_json = json.load(f)
    attack_csv = pd.read_csv(os.path.join(rep_dir, "phase3", "attack_comparison_table.csv"))

    with open(os.path.join(rep_dir, "windows_model_config.json"), "r") as f:
        win_cfg = json.load(f)
    with open(os.path.join(rep_dir, "android_model_config.json"), "r") as f:
        and_cfg = json.load(f)

    with open(os.path.join(data_dir, "ember", "top_feature_names.json"), "r") as f:
        win_features = json.load(f)
    with open(os.path.join(data_dir, "maldroid", "top_feature_names.json"), "r") as f:
        and_features = json.load(f)

    win_scaler = PortableStandardScaler.load(os.path.join(rep_dir, "windows_scaler_portable.npz"))
    and_scaler = PortableStandardScaler.load(os.path.join(rep_dir, "android_scaler_portable.npz"))

    win_rf = PortableRandomForest.load(os.path.join(rep_dir, "windows_rf_portable.npz"))
    win_xgb = load_portable_xgb(os.path.join(rep_dir, "windows_xgb.json"))
    and_rf = PortableRandomForest.load(os.path.join(rep_dir, "android_rf_portable.npz"))
    and_xgb = load_portable_xgb(os.path.join(rep_dir, "android_xgb.json"))

    w_base_net = Windows100BaselineNet()
    w_base_net.load_state_dict(
        torch.load(os.path.join(rep_dir, "weights_windows_base.pt"), map_location="cpu", weights_only=True)
    )
    w_base_net.eval()

    w_rob_net = Windows100RobustNet()
    w_rob_net.load_state_dict(
        torch.load(os.path.join(rep_dir, "weights_windows_robust.pt"), map_location="cpu", weights_only=True)
    )
    w_rob_net.eval()

    a_base_net = Android100BaselineNet()
    a_base_net.load_state_dict(
        torch.load(os.path.join(rep_dir, "weights_android_base.pt"), map_location="cpu", weights_only=True)
    )
    a_base_net.eval()

    a_rob_net = Android100RobustNet()
    a_rob_net.load_state_dict(
        torch.load(os.path.join(rep_dir, "weights_android_robust.pt"), map_location="cpu", weights_only=True)
    )
    a_rob_net.eval()

    win_lime_bg = pd.read_csv(os.path.join(data_dir, "ember", "X_test_selected_new.csv"), nrows=200).values
    win_x_raw = win_lime_bg[:25]
    win_y_raw = pd.read_csv(os.path.join(data_dir, "ember", "y_test_new.csv"), nrows=25).values.ravel().astype(int)
    win_x_scaled = win_scaler.transform(win_x_raw)

    and_lime_bg = np.load(os.path.join(data_dir, "maldroid", "X_test_final.npy"))[:200]
    and_x_raw = and_lime_bg[:25]
    and_y_raw = np.load(os.path.join(data_dir, "maldroid", "y_test_final.npy"))[:25].astype(int)
    and_x_scaled = and_scaler.transform(and_x_raw)

    explainer_w = shap.TreeExplainer(win_xgb)
    explainer_a = shap.TreeExplainer(and_xgb)
    lime_w = LIMETabularExplainerWrapper(win_lime_bg, win_features, ["Benign", "Malicious"])
    lime_a = LIMETabularExplainerWrapper(
        and_lime_bg, and_features, ["Adware", "Banking Malware", "SMS Malware", "Riskware", "Benign"]
    )

    return {
        "rep_dir": rep_dir,
        "diag_dir": diag_dir,
        "attack_json": attack_json,
        "attack_csv": attack_csv,
        "win_cfg": win_cfg,
        "and_cfg": and_cfg,
        "win_features": win_features,
        "and_features": and_features,
        "win_scaler": win_scaler,
        "and_scaler": and_scaler,
        "win_rf": win_rf,
        "win_xgb": win_xgb,
        "and_rf": and_rf,
        "and_xgb": and_xgb,
        "w_base_net": w_base_net,
        "w_rob_net": w_rob_net,
        "a_base_net": a_base_net,
        "a_rob_net": a_rob_net,
        "win_test_x": win_x_scaled,
        "win_test_y": win_y_raw,
        "and_test_x": and_x_scaled,
        "and_test_y": and_y_raw,
        "explainer_w": explainer_w,
        "explainer_a": explainer_a,
        "lime_w": lime_w,
        "lime_a": lime_a,
    }


# -----------------------------------------------------------------------------
# CLASS / RISK MAPS (Original XC-MD Palette)
# -----------------------------------------------------------------------------
ANDROID_CLASSES = {
    0: "Adware",
    1: "Banking Malware",
    2: "SMS Malware",
    3: "Riskware",
    4: "Benign",
}
ANDROID_COLORS = {
    0: "#F4A261",
    1: "#E76F51",
    2: "#E63946",
    3: "#457B9D",
    4: "#2A9D8F",
}
ANDROID_RISK = {0: "HIGH", 1: "CRITICAL", 2: "CRITICAL", 3: "MEDIUM", 4: "SAFE"}

WINDOWS_CLASSES = {0: "Benign", 1: "Malicious"}
WINDOWS_COLORS = {0: "#2A9D8F", 1: "#E63946"}
WINDOWS_RISK = {0: "SAFE", 1: "CRITICAL"}

RISK_COLORS = {
    "SAFE": ("#2A9D8F", "#0f3d35"),
    "MEDIUM": ("#F4A261", "#3d2a0f"),
    "HIGH": ("#E76F51", "#3d1a0f"),
    "CRITICAL": ("#E63946", "#3d0f10"),
}
RISK_ICONS = {"SAFE": "✅", "MEDIUM": "⚠️", "HIGH": "🚨", "CRITICAL": "🔴"}
ADVICE = {
    "SAFE": "This sample appears clean and safe to execute.",
    "MEDIUM": "Potentially unwanted. Exercise caution.",
    "HIGH": "Malware detected. Do not execute this file.",
    "CRITICAL": "Critical threat detected. Quarantine immediately.",
}


# -----------------------------------------------------------------------------
# PREDICTION & CHART HELPERS
# -----------------------------------------------------------------------------
def extract_shap_for_class(explainer, x_row: np.ndarray, pred_class: int) -> np.ndarray:
    """Safely extract 1D SHAP attribution vector for the predicted class."""
    sv_raw = explainer.shap_values(x_row)
    if isinstance(sv_raw, list):
        return np.array(sv_raw[pred_class])[0]
    sv = np.array(sv_raw)
    if sv.ndim == 3:
        return sv[0, :, pred_class]
    return sv[0]


def predict_ensemble_proba(X_raw: np.ndarray, platform: str, assets: dict) -> np.ndarray:
    """Compute batched ensemble probabilities (0.45 XGB + 0.35 RF + 0.20 BaseNet)."""
    X_raw = np.asarray(X_raw, dtype=np.float32)
    if platform == "android":
        rf_p = assets["and_rf"].predict_proba(X_raw)
        xgb_p = assets["and_xgb"].predict_proba(X_raw)
        x_scaled = assets["and_scaler"].transform(X_raw)
        with torch.no_grad():
            dnn_p = torch.softmax(
                assets["a_base_net"](torch.tensor(x_scaled, dtype=torch.float32)), dim=-1
            ).numpy()
    else:
        rf_p = assets["win_rf"].predict_proba(X_raw)
        xgb_p = assets["win_xgb"].predict_proba(X_raw)
        x_scaled = assets["win_scaler"].transform(X_raw)
        with torch.no_grad():
            dnn_p = torch.softmax(
                assets["w_base_net"](torch.tensor(x_scaled, dtype=torch.float32)), dim=-1
            ).numpy()
    return 0.45 * xgb_p + 0.35 * rf_p + 0.20 * dnn_p


def predict_xai_detector(x_raw: np.ndarray, platform: str, assets: dict):
    """Run original XC-MD ensemble consensus (RF + XGB + BaseNet) with SHAP + LIME.

    Tree models (RF, XGB) and TreeSHAP operate on unscaled `x_raw` (as trained),
    while PyTorch BaseNet receives standardized features via the platform scaler.
    """
    conf = predict_ensemble_proba(x_raw, platform, assets)[0]
    pred = int(np.argmax(conf))
    shap_explainer = assets["explainer_a"] if platform == "android" else assets["explainer_w"]
    shap_vals = extract_shap_for_class(shap_explainer, x_raw, pred)

    lime_wrapper = assets["lime_a"] if platform == "android" else assets["lime_w"]
    try:
        lime_res = lime_wrapper.explain_instance(
            x_raw[0],
            lambda arr: predict_ensemble_proba(arr, platform, assets),
            target_class=pred,
            num_features=10,
            num_samples=300,
        )
        lime_rules = lime_res["rules"]
    except Exception:
        lime_rules = []

    return pred, conf, shap_vals, lime_rules


def prepare_uploaded_vector(df: pd.DataFrame, scaler=None, expected_dim: int = 100) -> np.ndarray:
    """Normalize uploaded 1D feature CSV to (1, 100) vector (optionally scaled)."""
    vals = df.values.flatten().astype(float)
    if len(vals) > expected_dim:
        vals = vals[:expected_dim]
    elif len(vals) < expected_dim:
        vals = np.pad(vals, (0, expected_dim - len(vals)))
    vec = vals.reshape(1, -1)
    return scaler.transform(vec) if scaler is not None else vec


def set_dark_style():
    plt.rcParams.update(
        {
            "figure.facecolor": "#0a1520",
            "axes.facecolor": "#0a1520",
            "axes.edgecolor": "#1e3a5f",
            "axes.labelcolor": "#8899A6",
            "xtick.color": "#8899A6",
            "ytick.color": "#8899A6",
            "text.color": "#ffffff",
            "grid.color": "#1e3a5f",
            "grid.linewidth": 0.5,
            "font.family": "sans-serif",
            "font.size": 10,
        }
    )


def make_confidence_chart(confidence, classes_dict, colors_dict):
    set_dark_style()
    fig, ax = plt.subplots(figsize=(7, 3.2))
    fig.patch.set_facecolor("#0a1520")

    labels = list(classes_dict.values())
    values = [confidence[i] * 100 for i in range(len(labels))]
    colors = [colors_dict[i] for i in range(len(labels))]

    bars = ax.barh(labels, values, color=colors, edgecolor="#1e3a5f", height=0.55, linewidth=0.5)
    for bar, val in zip(bars, values):
        ax.text(
            min(val + 1.5, 92),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            fontsize=9,
            fontweight="600",
            color="#ffffff",
        )

    ax.set_xlim(0, 105)
    ax.set_xlabel("Confidence (%)", fontsize=9, color="#8899A6")
    ax.set_title("Class Confidence", fontsize=11, fontweight="600", color="#ffffff", pad=10)
    ax.axvline(x=50, color="#1e3a5f", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(colors="#8899A6", labelsize=9)
    plt.tight_layout(pad=1.2)
    return fig


def make_shap_chart(shap_values, feature_names, pred_class):
    set_dark_style()
    top_idx = np.argsort(np.abs(shap_values))[::-1][:12]
    top_vals = shap_values[top_idx]
    top_names = [feature_names[i] for i in top_idx]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    fig.patch.set_facecolor("#0a1520")

    colors = ["#E63946" if v > 0 else "#2A9D8F" for v in top_vals]
    ax.barh(range(len(top_vals)), top_vals[::-1], color=colors[::-1], edgecolor="#1e3a5f", height=0.6, linewidth=0.5)
    ax.set_yticks(range(len(top_vals)))
    ax.set_yticklabels(top_names[::-1], fontsize=9, color="#cbd5e1")
    ax.axvline(x=0, color="#8899A6", linewidth=0.8)
    ax.set_xlabel("SHAP value (impact on prediction)", fontsize=9, color="#8899A6")
    ax.set_title(f"SHAP Feature Importance — {pred_class}", fontsize=11, fontweight="600", color="#ffffff", pad=10)

    red_p = mpatches.Patch(color="#E63946", label=f"Toward {pred_class}")
    green_p = mpatches.Patch(color="#2A9D8F", label=f"Away from {pred_class}")
    ax.legend(
        handles=[red_p, green_p],
        fontsize=8,
        loc="lower right",
        facecolor="#0D1B2A",
        edgecolor="#1e3a5f",
        labelcolor="#8899A6",
    )
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(pad=1.2)
    return fig


def make_lime_chart(lime_rules, pred_class):
    """Plot top local LIME rule weights in dark XC-MD styling."""
    set_dark_style()
    sorted_rules = sorted(lime_rules, key=lambda r: abs(r[1]), reverse=True)[:10]
    labels = [r[0] for r in sorted_rules][::-1]
    vals = [r[1] for r in sorted_rules][::-1]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    fig.patch.set_facecolor("#0a1520")

    colors = ["#E63946" if v > 0 else "#2A9D8F" for v in vals]
    ax.barh(range(len(vals)), vals, color=colors, edgecolor="#1e3a5f", height=0.6, linewidth=0.5)
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels(labels, fontsize=8.5, color="#cbd5e1")
    ax.axvline(x=0, color="#8899A6", linewidth=0.8)
    ax.set_xlabel("LIME local rule weight", fontsize=9, color="#8899A6")
    ax.set_title(f"LIME Local Rules — {pred_class}", fontsize=11, fontweight="600", color="#ffffff", pad=10)

    red_p = mpatches.Patch(color="#E63946", label=f"Toward {pred_class}")
    green_p = mpatches.Patch(color="#2A9D8F", label=f"Away from {pred_class}")
    ax.legend(
        handles=[red_p, green_p],
        fontsize=8,
        loc="lower right",
        facecolor="#0D1B2A",
        edgecolor="#1e3a5f",
        labelcolor="#8899A6",
    )
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(pad=1.2)
    return fig


def format_feature_label(feat_name: str, is_win: bool) -> str:
    """Attach a concise semantic domain tag to raw EMBER feature IDs for readability."""
    if is_win and feat_name.startswith("F") and feat_name[1:].isdigit():
        idx = int(feat_name[1:])
        if idx < 128:
            tag = "Meta"
        elif idx < 256:
            tag = "Header"
        elif idx < 512:
            tag = "Entropy"
        elif idx < 616:
            tag = "Strings"
        elif idx < 700:
            tag = "Sections"
        else:
            tag = "Imports/API"
        return f"{feat_name} ({tag})"
    return feat_name


def compute_semantic_domain_scores(attr: np.ndarray, is_win: bool) -> dict:
    """Aggregate signed 100-dim feature attributions into security domains."""
    domains = PE_100_SEMANTIC_DOMAINS if is_win else ANDROID_100_SEMANTIC_DOMAINS
    scores = {}
    for name, indices in domains.items():
        valid = [i for i in indices if i < len(attr)]
        scores[name] = float(np.sum(attr[valid])) if valid else 0.0
    return scores


def make_adv_attribution_chart(
    attr_clean,
    attr_adv,
    feature_names,
    is_win: bool = False,
    title: str = "Top-10 Feature Attributions: Clean vs Attacked",
    clean_label: str = "Clean XAI",
    adv_label: str = "Under Attack",
):
    """Plot top-10 features ranked by combined clean + attacked attribution magnitude."""
    set_dark_style()
    combined_mag = np.abs(attr_clean) + np.abs(attr_adv)
    top_idx = np.argsort(combined_mag)[::-1][:10][::-1]
    names = [format_feature_label(feature_names[i], is_win) for i in top_idx]
    y = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    fig.patch.set_facecolor("#0a1520")

    h = 0.36
    ax.barh(y + h / 2, attr_clean[top_idx], height=h, color="#00A896", label=clean_label)
    ax.barh(y - h / 2, attr_adv[top_idx], height=h, color="#E63946", label=adv_label)

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.5, color="#cbd5e1")
    ax.axvline(x=0, color="#8899A6", linewidth=0.8)
    ax.set_title(title, fontsize=10.5, fontweight="600", color="#ffffff")
    ax.set_xlabel("Attribution Score", fontsize=9, color="#8899A6")
    ax.legend(fontsize=8, facecolor="#0D1B2A", edgecolor="#1e3a5f", labelcolor="#cbd5e1")
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(pad=1.2)
    return fig


def make_semantic_domain_chart(domain_clean: dict, domain_adv: dict, domain_dp: dict = None):
    """Plot signed security domain attributions for Robust DNN (Clean vs Attacked vs DP)."""
    set_dark_style()
    labels = list(domain_clean.keys())[::-1]
    y = np.arange(len(labels))
    clean_vals = [domain_clean[k] for k in labels]
    adv_vals = [domain_adv[k] for k in labels]

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    fig.patch.set_facecolor("#0a1520")

    if domain_dp is not None:
        dp_vals = [domain_dp[k] for k in labels]
        h = 0.26
        ax.barh(y + h, clean_vals, height=h, color="#00A896", label="Robust Clean")
        ax.barh(y, adv_vals, height=h, color="#E63946", label="Robust Attacked")
        ax.barh(y - h, dp_vals, height=h, color="#AFA9EC", label="DP-Protected")
    else:
        h = 0.36
        ax.barh(y + h / 2, clean_vals, height=h, color="#00A896", label="Robust Clean")
        ax.barh(y - h / 2, adv_vals, height=h, color="#E63946", label="Robust Attacked")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5, color="#cbd5e1")
    ax.axvline(x=0, color="#8899A6", linewidth=0.8)
    ax.set_title("Semantic Security Domain Attributions (Robust DNN)", fontsize=10.5, fontweight="600", color="#ffffff")
    ax.set_xlabel("Aggregated Attribution", fontsize=9, color="#8899A6")
    ax.legend(fontsize=8, facecolor="#0D1B2A", edgecolor="#1e3a5f", labelcolor="#cbd5e1")
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(pad=1.2)
    return fig


def make_benchmark_asr_chart(df_filt: pd.DataFrame, platform_label: str):
    set_dark_style()
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    fig.patch.set_facecolor("#0a1520")

    short_names = [a.replace(" (feasible, ", "\n(").replace(" (unconstrained, ", "\n(") for a in df_filt["Attack"]]
    x = np.arange(len(short_names))
    w = 0.36

    ax.bar(x - w / 2, df_filt["Baseline_ASR_%"], width=w, color="#E63946", label="Baseline ASR % (Undefended)")
    ax.bar(x + w / 2, df_filt["Robust_ASR_%"], width=w, color="#00A896", label="Robust ASR % (Hardened)")

    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=7.5, rotation=28, ha="right", color="#cbd5e1")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Attack Success Rate (%)", fontsize=9, color="#8899A6")
    ax.set_title(f"{platform_label} — Held-Out Attack Success Rate (Lower = Better)", fontsize=10.5, fontweight="600", color="#ffffff")
    ax.legend(fontsize=8, facecolor="#0D1B2A", edgecolor="#1e3a5f", labelcolor="#cbd5e1")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(pad=1.2)
    return fig


def show_verdict(pred, confidence, classes_dict, risk_dict, model_label="XC-MD Ensemble"):
    cls = classes_dict[pred]
    conf = confidence[pred] * 100
    risk = risk_dict[pred]
    color, bg = RISK_COLORS[risk]
    icon = RISK_ICONS[risk]

    st.markdown(
        f"""
    <div style="background:{bg};border:1px solid {color}40;border-radius:8px;
                padding:14px 16px;margin-bottom:16px;display:flex;
                align-items:center;gap:12px">
        <span style="font-size:28px">{icon}</span>
        <div>
            <div style="font-size:18px;font-weight:700;color:{color}">{cls}</div>
            <div style="font-size:12px;color:#8899A6;margin-top:3px">
                Confidence: {conf:.1f}% &nbsp;|&nbsp; Risk: {risk}
            </div>
        </div>
    </div>
    <p style="font-size:13px;color:#cbd5e1;margin-bottom:16px">{ADVICE[risk]}</p>
    """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Confidence", f"{conf:.1f}%")
    with c2:
        st.metric("Risk Level", risk)
    with c3:
        st.metric("Model", model_label)


def render_detection_results(pred, conf, shap_vals, lime_rules, feature_names, classes_dict, colors_dict, risk_dict):
    """Render verdict banner, class confidence, SHAP importance, and LIME local rules."""
    show_verdict(pred, conf, classes_dict, risk_dict)
    st.markdown("---")
    fig1 = make_confidence_chart(conf, classes_dict, colors_dict)
    st.pyplot(fig1)
    plt.close(fig1)

    st.markdown("---")
    st.markdown("**🔍 Explainable AI (SHAP & LIME)**")
    c_shap, c_lime = st.columns(2)
    with c_shap:
        fig2 = make_shap_chart(shap_vals, feature_names, classes_dict[pred])
        st.pyplot(fig2)
        plt.close(fig2)
    with c_lime:
        if lime_rules:
            fig3 = make_lime_chart(lime_rules, classes_dict[pred])
            st.pyplot(fig3)
            plt.close(fig3)
        else:
            st.info("LIME rules unavailable for this sample.")


# -----------------------------------------------------------------------------
# HEADER (Original XC-MD Look + Adversarial Pill)
# -----------------------------------------------------------------------------
st.markdown(
    """
<div style="background:#0D1B2A;border-bottom:1px solid #1e3a5f;
            padding:16px 24px;display:flex;align-items:center;
            justify-content:space-between;margin-bottom:18px">
  <div style="display:flex;align-items:center;gap:12px">
    <div style="width:40px;height:40px;background:#00A896;border-radius:8px;
                display:flex;align-items:center;justify-content:center;
                font-weight:700;font-size:15px;color:#fff">XC</div>
    <div>
      <div style="font-size:18px;font-weight:700;color:#fff">ADV-XCMD</div>
      <div style="font-size:11px;color:#8899A6">Explainable &amp; Adversarially Hardened Cross-Platform Malware Detector</div>
    </div>
  </div>
  <div style="display:flex;gap:8px;flex-wrap:wrap">
    <span style="padding:4px 12px;border-radius:20px;font-size:11px;font-weight:600;
                 background:#1D9E7520;color:#5DCAA5;border:1px solid #1D9E7540">Android</span>
    <span style="padding:4px 12px;border-radius:20px;font-size:11px;font-weight:600;
                 background:#F4A26120;color:#F4A261;border:1px solid #F4A26140">Windows</span>
    <span style="padding:4px 12px;border-radius:20px;font-size:11px;font-weight:600;
                 background:#534AB720;color:#AFA9EC;border:1px solid #534AB740">SHAP / XAI</span>
    <span style="padding:4px 12px;border-radius:20px;font-size:11px;font-weight:600;
                 background:#E6394620;color:#F87171;border:1px solid #E6394640">Adversarial Guard</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)


def main():
    try:
        assets = load_system_assets()
    except Exception as e:
        st.error(f"❌ Failed to load models: {e}")
        st.stop()

    if "privacy_accountant" not in st.session_state:
        st.session_state.privacy_accountant = PrivacyAccountant(total_epsilon_budget=10.0, target_delta=1e-5)

    # -------------------------------------------------------------------------
    # TABS: Original XC-MD Tabs + One Unified Adversarial Tab
    # -------------------------------------------------------------------------
    tab1, tab2, tab3, tab4 = st.tabs(
        ["🤖 Android APK", "🪟 Windows EXE", "🛡️ Adversarial", "ℹ️ About"]
    )

    # =========================================================================
    # TAB 1: ANDROID APK (Original XC-MD Flow)
    # =========================================================================
    with tab1:
        col_left, col_right = st.columns([1, 2])

        with col_left:
            st.markdown("**Input Android Sample**")
            android_file = st.file_uploader(
                "System call frequency vector (.csv)",
                type=["csv"],
                key="android_upload",
            )

            st.markdown(
                """
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:12px;margin-bottom:14px">
              <div style="background:#0a1520;border:1px solid #1e3a5f;border-radius:8px;padding:10px 12px">
                <div style="font-size:10px;color:#8899A6">Dataset</div>
                <div style="font-size:12px;color:#fff;font-weight:500">CICMalDroid 2020</div>
              </div>
              <div style="background:#0a1520;border:1px solid #1e3a5f;border-radius:8px;padding:10px 12px">
                <div style="font-size:10px;color:#8899A6">Features</div>
                <div style="font-size:12px;color:#fff;font-weight:500">100 selected (MI)</div>
              </div>
              <div style="background:#0a1520;border:1px solid #1e3a5f;border-radius:8px;padding:10px 12px">
                <div style="font-size:10px;color:#8899A6">Classes</div>
                <div style="font-size:12px;color:#fff;font-weight:500">5 categories</div>
              </div>
              <div style="background:#0a1520;border:1px solid #1e3a5f;border-radius:8px;padding:10px 12px">
                <div style="font-size:10px;color:#8899A6">Model AUC</div>
                <div style="font-size:12px;color:#00A896;font-weight:600">99.47%</div>
              </div>
            </div>
            """,
                unsafe_allow_html=True,
            )

            analyze_android = st.button("🔍 Analyze APK", key="btn_android")

        with col_right:
            if analyze_android:
                if android_file is None:
                    st.warning("⚠️ Please upload a CSV file first.")
                else:
                    try:
                        with st.spinner("Analyzing APK..."):
                            df = pd.read_csv(android_file, header=None)
                            x_vec = prepare_uploaded_vector(df, expected_dim=100)
                            pred, conf, shap_vals, lime_rules = predict_xai_detector(x_vec, "android", assets)
                            st.session_state["and_res"] = (pred, conf, shap_vals, lime_rules)
                    except Exception as e:
                        st.error(f"❌ Error: {e}")

            if "and_res" in st.session_state:
                pred, conf, shap_vals, lime_rules = st.session_state["and_res"]
                render_detection_results(
                    pred, conf, shap_vals, lime_rules, assets["and_features"], ANDROID_CLASSES, ANDROID_COLORS, ANDROID_RISK
                )
            else:
                st.markdown(
                    """
                <div style="background:#0a1520;border:1px solid #1e3a5f;border-radius:10px;
                            padding:44px;text-align:center;margin-top:12px">
                    <div style="font-size:38px;margin-bottom:10px">🔍</div>
                    <div style="font-size:14px;color:#8899A6">
                        Upload a feature CSV and click <b>Analyze APK</b>
                    </div>
                    <div style="font-size:11px;color:#475569;margin-top:6px">
                        XC-MD will classify the Android family and explain top syscall drivers
                    </div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

    # =========================================================================
    # TAB 2: WINDOWS EXE (Original XC-MD Flow)
    # =========================================================================
    with tab2:
        col_left, col_right = st.columns([1, 2])

        with col_left:
            st.markdown("**Input Windows PE Sample**")
            windows_file = st.file_uploader(
                "PE file feature vector (.csv)",
                type=["csv"],
                key="windows_upload",
            )

            st.markdown(
                """
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:12px;margin-bottom:14px">
              <div style="background:#0a1520;border:1px solid #1e3a5f;border-radius:8px;padding:10px 12px">
                <div style="font-size:10px;color:#8899A6">Dataset</div>
                <div style="font-size:12px;color:#fff;font-weight:500">EMBER 2018</div>
              </div>
              <div style="background:#0a1520;border:1px solid #1e3a5f;border-radius:8px;padding:10px 12px">
                <div style="font-size:10px;color:#8899A6">Features</div>
                <div style="font-size:12px;color:#fff;font-weight:500">100 selected (MI)</div>
              </div>
              <div style="background:#0a1520;border:1px solid #1e3a5f;border-radius:8px;padding:10px 12px">
                <div style="font-size:10px;color:#8899A6">Classes</div>
                <div style="font-size:12px;color:#fff;font-weight:500">Binary</div>
              </div>
              <div style="background:#0a1520;border:1px solid #1e3a5f;border-radius:8px;padding:10px 12px">
                <div style="font-size:10px;color:#8899A6">Model AUC</div>
                <div style="font-size:12px;color:#F4A261;font-weight:600">99.13%</div>
              </div>
            </div>
            """,
                unsafe_allow_html=True,
            )

            analyze_windows = st.button("🔍 Analyze EXE", key="btn_windows")

        with col_right:
            if analyze_windows:
                if windows_file is None:
                    st.warning("⚠️ Please upload a CSV file first.")
                else:
                    try:
                        with st.spinner("Analyzing EXE..."):
                            df = pd.read_csv(windows_file, header=None)
                            x_vec = prepare_uploaded_vector(df, expected_dim=100)
                            pred, conf, shap_vals, lime_rules = predict_xai_detector(x_vec, "windows", assets)
                            st.session_state["win_res"] = (pred, conf, shap_vals, lime_rules)
                    except Exception as e:
                        st.error(f"❌ Error: {e}")

            if "win_res" in st.session_state:
                pred, conf, shap_vals, lime_rules = st.session_state["win_res"]
                render_detection_results(
                    pred, conf, shap_vals, lime_rules, assets["win_features"], WINDOWS_CLASSES, WINDOWS_COLORS, WINDOWS_RISK
                )
            else:
                st.markdown(
                    """
                <div style="background:#0a1520;border:1px solid #1e3a5f;border-radius:10px;
                            padding:44px;text-align:center;margin-top:12px">
                    <div style="font-size:38px;margin-bottom:10px">🔍</div>
                    <div style="font-size:14px;color:#8899A6">
                        Upload a feature CSV and click <b>Analyze EXE</b>
                    </div>
                    <div style="font-size:11px;color:#475569;margin-top:6px">
                        XC-MD will classify the PE binary and explain top structural features
                    </div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

    # =========================================================================
    # TAB 3: UNIFIED ADVERSARIAL ATTACK, DEFENSE & DP SHIELD
    # =========================================================================
    with tab3:
        col_left, col_right = st.columns([1, 2])

        with col_left:
            st.markdown("**Adversarial Attack & Defense Controls**")
            adv_platform = st.selectbox(
                "Target Platform",
                ["Windows EXE (EMBER 2018)", "Android APK (CICMalDroid 2020)"],
                key="adv_plat",
            )
            is_win = "Windows" in adv_platform
            plat_key = "windows" if is_win else "android"
            class_map = WINDOWS_CLASSES if is_win else ANDROID_CLASSES
            scaler = assets["win_scaler"] if is_win else assets["and_scaler"]
            feat_names = assets["win_features"] if is_win else assets["and_features"]

            upload_label = "PE file feature vector (.csv)" if is_win else "System call frequency vector (.csv)"
            adv_file = st.file_uploader(
                upload_label,
                type=["csv"],
                key="adv_upload",
            )

            att_method = st.selectbox(
                "Attack Vector",
                [
                    "FGSM (Feasible OS-Constrained)",
                    "PGD (Feasible OS-Constrained)",
                ],
                key="adv_method",
            )
            default_eps = 0.25 if is_win else 0.15
            epsilon = st.slider("Perturbation Budget (ε)", 0.05, 0.50, default_eps, 0.05, key="adv_eps")

            pgd_steps = 15
            if "PGD" in att_method:
                pgd_steps = st.slider("PGD Steps", 5, 25, 15, 5, key="adv_steps")

            use_dp = st.checkbox("Enable (ε, δ)-DP Explanation Shield", value=True, key="adv_dp_toggle")
            dp_eps = 1.5
            if use_dp:
                dp_eps = st.slider("Privacy Budget per Query (ε_DP)", 0.5, 5.0, 1.5, 0.5, key="adv_dp_eps")
                if st.button("Reset DP Budget", key="btn_dp_reset"):
                    st.session_state.privacy_accountant.reset()
                    st.info("Privacy budget reset to 10.0 ε.")

            run_adv = st.button("⚔️ Run Adversarial Attack & Defense", key="btn_adv_run")

        with col_right:
            if run_adv:
                if adv_file is None:
                    st.warning("⚠️ Please upload a CSV file first.")
                else:
                    try:
                        with st.spinner("Generating adversarial perturbation and testing Baseline vs Robust defender..."):
                            base_net = assets["w_base_net"] if is_win else assets["a_base_net"]
                            rob_net = assets["w_rob_net"] if is_win else assets["a_rob_net"]

                            df = pd.read_csv(adv_file, header=None)
                            x_vec = prepare_uploaded_vector(df, scaler, 100)
                            x_clean = torch.tensor(x_vec, dtype=torch.float32)

                            with torch.no_grad():
                                b_clean_p = torch.softmax(base_net(x_clean), dim=-1)[0].numpy()
                                r_clean_p = torch.softmax(rob_net(x_clean), dim=-1)[0].numpy()

                            y_true = int(np.argmax(b_clean_p))
                            y_t = torch.tensor([y_true], dtype=torch.long)

                            ig_base = IntegratedGradientsExplainer(base_net, steps=15, feature_names=feat_names)
                            ig_rob = IntegratedGradientsExplainer(rob_net, steps=15, feature_names=feat_names)
                            attr_clean_base = ig_base.attribute(x_clean, target_class=y_true)[0]
                            attr_clean_rob = ig_rob.attribute(x_clean, target_class=y_true)[0]

                            if "FGSM" in att_method:
                                x_adv = FGSM100(base_net, platform=plat_key, epsilon=epsilon, feasible=True).generate(x_clean, y_t)
                            else:
                                x_adv = PGD100(
                                    base_net, platform=plat_key, epsilon=epsilon, alpha=epsilon / 5, steps=pgd_steps, feasible=True
                                ).generate(x_clean, y_t)

                            with torch.no_grad():
                                b_adv_p = torch.softmax(base_net(x_adv), dim=-1)[0].numpy()
                                r_adv_p = torch.softmax(rob_net(x_adv), dim=-1)[0].numpy()

                            attr_adv_base = ig_base.attribute(x_adv, target_class=y_true)[0]
                            attr_adv_rob = ig_rob.attribute(x_adv, target_class=y_true)[0]
                            evaluator = ExplanationStabilityEvaluator()
                            base_cos_sim = evaluator.cosine_similarity(attr_clean_base, attr_adv_base)
                            rob_cos_sim = evaluator.cosine_similarity(attr_clean_rob, attr_adv_rob)
                            base_jaccard = evaluator.top_k_jaccard_similarity(attr_clean_base, attr_adv_base, k=10)
                            rob_jaccard = evaluator.top_k_jaccard_similarity(attr_clean_rob, attr_adv_rob, k=10)

                            domain_clean_rob = compute_semantic_domain_scores(attr_clean_rob, is_win)
                            domain_adv_rob = compute_semantic_domain_scores(attr_adv_rob, is_win)

                            attr_clipped = None
                            attr_dp = None
                            domain_dp = None
                            dp_snr_db = None
                            acct_res = None
                            if use_dp:
                                masker = ExplanationMasker(
                                    dp_epsilon=dp_eps, dp_delta=1e-5, clip_bound=0.50, noise_mechanism="laplace", platform=plat_key
                                )
                                q_id = f"q_{len(st.session_state.privacy_accountant.query_history) + 1}"
                                attr_clipped = masker.clip_attributions(attr_clean_rob)
                                protected = masker.get_protected_explanation(attr_clean_rob, top_k=10, query_id=q_id)
                                attr_dp = protected["protected_attributions"]
                                domain_dp = protected["semantic_domains"]
                                dp_snr_db = protected["privacy_accounting"]["snr_db"]
                                acct_res = st.session_state.privacy_accountant.record_query(q_id, dp_eps, 0.50)

                            diff = (x_adv - x_clean)[0].numpy()
                            st.session_state["adv_last"] = {
                                "is_win": is_win,
                                "plat_label": "Windows PE" if is_win else "Android APK",
                                "class_map": class_map,
                                "feat_names": feat_names,
                                "y_true": y_true,
                                "b_clean": int(np.argmax(b_clean_p)),
                                "b_clean_conf": float(np.max(b_clean_p)) * 100,
                                "b_adv": int(np.argmax(b_adv_p)),
                                "b_adv_conf": float(np.max(b_adv_p)) * 100,
                                "r_clean": int(np.argmax(r_clean_p)),
                                "r_clean_conf": float(np.max(r_clean_p)) * 100,
                                "r_adv": int(np.argmax(r_adv_p)),
                                "r_adv_conf": float(np.max(r_adv_p)) * 100,
                                "l2_dist": float(np.linalg.norm(diff)),
                                "n_mod": int(np.sum(np.abs(diff) > 1e-5)),
                                "base_cos_sim": float(base_cos_sim),
                                "rob_cos_sim": float(rob_cos_sim),
                                "base_jaccard": float(base_jaccard),
                                "rob_jaccard": float(rob_jaccard),
                                "attr_clean_base": attr_clean_base,
                                "attr_adv_base": attr_adv_base,
                                "attr_clean_rob": attr_clean_rob,
                                "attr_adv_rob": attr_adv_rob,
                                "domain_clean_rob": domain_clean_rob,
                                "domain_adv_rob": domain_adv_rob,
                                "attr_clipped": attr_clipped,
                                "attr_dp": attr_dp,
                                "domain_dp": domain_dp,
                                "dp_snr_db": dp_snr_db,
                                "acct_res": acct_res,
                            }
                    except Exception as e:
                        st.error(f"❌ Error: {e}")

            if "adv_last" in st.session_state:
                res = st.session_state["adv_last"]
                cmap = res["class_map"]
                c_base, c_rob = st.columns(2)

                with c_base:
                    evaded = res["b_clean"] != res["b_adv"]
                    b_col = "#E63946" if evaded else "#F4A261"
                    b_status = "EVADED (Fooled!)" if evaded else "Unchanged"
                    st.markdown(
                        f"""
                    <div style="background:#0a1520;border:1px solid {b_col};border-radius:8px;padding:14px">
                        <div style="font-size:13px;font-weight:700;color:{b_col}">❌ Undefended Baseline DNN</div>
                        <div style="font-size:13px;color:#fff;margin-top:6px">
                            Clean: <b>{cmap[res['b_clean']]}</b> ({res['b_clean_conf']:.1f}%) →
                            Attacked: <b>{cmap[res['b_adv']]}</b> ({res['b_adv_conf']:.1f}%)
                        </div>
                        <div style="font-size:11px;color:#8899A6;margin-top:4px">Status: {b_status}</div>
                    </div>
                    """,
                        unsafe_allow_html=True,
                    )

                with c_rob:
                    held = (res["r_adv"] == res["y_true"]) or (not res["is_win"] and res["y_true"] != 4 and res["r_adv"] != 4)
                    r_col = "#2A9D8F" if held else "#F4A261"
                    r_status = "DEFENSE HELD (Caught!)" if held else "Boundary Shifted"
                    st.markdown(
                        f"""
                    <div style="background:#0a1520;border:1px solid {r_col};border-radius:8px;padding:14px">
                        <div style="font-size:13px;font-weight:700;color:{r_col}">🛡️ Robust Hardened DNN (Ours)</div>
                        <div style="font-size:13px;color:#fff;margin-top:6px">
                            Clean: <b>{cmap[res['r_clean']]}</b> ({res['r_clean_conf']:.1f}%) →
                            Attacked: <b>{cmap[res['r_adv']]}</b> ({res['r_adv_conf']:.1f}%)
                        </div>
                        <div style="font-size:11px;color:#8899A6;margin-top:4px">Status: {r_status}</div>
                    </div>
                    """,
                        unsafe_allow_html=True,
                    )

                st.write("")
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("L2 Perturbation", f"{res['l2_dist']:.3f}")
                m2.metric("Modified Features", f"{res['n_mod']}/100")
                m3.metric("Baseline XAI Cos", f"{res['base_cos_sim']:.3f}", help=f"Top-10 Jaccard: {res['base_jaccard']:.2f}")
                cos_delta = res["rob_cos_sim"] - res["base_cos_sim"]
                m4.metric(
                    "Robust XAI Cos",
                    f"{res['rob_cos_sim']:.3f}",
                    delta=f"{cos_delta:+.3f}",
                    help=f"Top-10 Jaccard: {res['rob_jaccard']:.2f}",
                )
                if res["acct_res"] is not None:
                    m5.metric("DP Budget Left", f"{res['acct_res']['remaining_basic_budget']:.1f} ε", help=f"DP SNR: {res['dp_snr_db']:.1f} dB")
                else:
                    m5.metric("OS Invariants", "100% Intact")

                st.markdown("---")
                st.markdown("**🔍 Integrated Gradients Attribution Shift: Baseline vs Robust DNN**")
                g_base, g_rob = st.columns(2)
                with g_base:
                    fig_attr_base = make_adv_attribution_chart(
                        res["attr_clean_base"],
                        res["attr_adv_base"],
                        res["feat_names"],
                        is_win=res["is_win"],
                        title="Undefended Baseline DNN (Clean vs Attacked)",
                    )
                    st.pyplot(fig_attr_base)
                    plt.close(fig_attr_base)
                with g_rob:
                    fig_attr_rob = make_adv_attribution_chart(
                        res["attr_clean_rob"],
                        res["attr_adv_rob"],
                        res["feat_names"],
                        is_win=res["is_win"],
                        title="Robust Hardened DNN (Clean vs Attacked)",
                    )
                    st.pyplot(fig_attr_rob)
                    plt.close(fig_attr_rob)

                st.markdown("**🧩 Semantic Security Domains & DP Shield**")
                if res["attr_dp"] is not None:
                    g_dom, g_dp = st.columns(2)
                    with g_dom:
                        fig_dom = make_semantic_domain_chart(
                            res["domain_clean_rob"], res["domain_adv_rob"], domain_dp=res["domain_dp"]
                        )
                        st.pyplot(fig_dom)
                        plt.close(fig_dom)
                    with g_dp:
                        fig_dp = make_adv_attribution_chart(
                            res["attr_clipped"],
                            res["attr_dp"],
                            res["feat_names"],
                            is_win=res["is_win"],
                            title=f"DP Shield (Clipped Clean vs Noisy Release, SNR {res['dp_snr_db']:.1f} dB)",
                            clean_label="Clipped Clean (C=0.5)",
                            adv_label="DP-Protected",
                        )
                        st.pyplot(fig_dp)
                        plt.close(fig_dp)
                else:
                    fig_dom = make_semantic_domain_chart(res["domain_clean_rob"], res["domain_adv_rob"])
                    st.pyplot(fig_dom)
                    plt.close(fig_dom)
            else:
                st.markdown(
                    """
                <div style="background:#0a1520;border:1px solid #1e3a5f;border-radius:10px;
                            padding:32px;text-align:center;margin-bottom:16px">
                    <div style="font-size:32px;margin-bottom:8px">🛡️</div>
                    <div style="font-size:14px;color:#8899A6">
                        Upload a feature CSV, configure an attack on the left, and click <b>Run Adversarial Attack &amp; Defense</b>
                    </div>
                    <div style="font-size:11px;color:#475569;margin-top:6px">
                        Compare Undefended Baseline vs Adversarially Hardened Model under real OS constraints
                    </div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

            # Always show verified held-out benchmark below for quick presentation
            st.markdown("---")
            st.markdown("**📊 Pre-Computed Held-Out Dataset Benchmark (Phase 3 Evaluation)**")
            st.caption("Global test-set Attack Success Rate across all 15 evaluated threat models (independent of single-sample sliders above).")
            plat_filter = "Windows PE" if is_win else "Android APK"
            df_bench = assets["attack_csv"][assets["attack_csv"]["Platform"] == plat_filter]
            fig_asr = make_benchmark_asr_chart(df_bench, plat_filter)
            st.pyplot(fig_asr)
            plt.close(fig_asr)

    # =========================================================================
    # TAB 4: ABOUT (Architecture, Verified Benchmarks & Defense Pillars)
    # =========================================================================
    with tab4:
        win_models = assets["win_cfg"]["models"]
        and_models = assets["and_cfg"]["models"]
        df_all = assets["attack_csv"]
        win_max_drop = float(df_all[df_all["Platform"] == "Windows PE"]["ASR_Reduction_%"].max())
        and_max_drop = float(df_all[df_all["Platform"] == "Android APK"]["ASR_Reduction_%"].max())

        st.markdown(
            """
        <div style="background:linear-gradient(135deg,#0a1520 0%,#10253b 100%);
                    border:1px solid #1e3a5f;border-left:4px solid #00A896;
                    border-radius:10px;padding:18px 22px;margin-bottom:16px">
          <div style="font-size:21px;font-weight:700;color:#fff;margin-bottom:4px">
            ADV-XCMD Framework
          </div>
          <div style="font-size:13px;color:#cbd5e1;line-height:1.6">
            eXplainable &amp; Adversarially Robust Cross-Platform Malware Detection combining
            consensus tree+neural ensembles, OS-feasible evasion hardening, axiomatic XAI stability,
            and differentially private explanation release.
          </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Windows Best ROC-AUC", f"{win_models['xgboost']['roc_auc'] * 100:.2f}%", "XGBoost · EMBER 2018")
        k2.metric("Android Best ROC-AUC", f"{and_models['random_forest']['roc_auc'] * 100:.2f}%", "RF · CICMalDroid 2020")
        k3.metric("Max Windows ASR Drop", f"+{win_max_drop:.2f}%", "Feasible Defense")
        k4.metric("Max Android ASR Drop", f"+{and_max_drop:.2f}%", "Feasible Defense")

        st.write("")
        st.markdown("**⚙️ End-to-End Defense & XAI Pipeline**")
        s1, s2, s3, s4 = st.columns(4)
        pipeline_stages = [
            ("1. FEATURE SELECTION", "#5DCAA5", "100 MI-selected features per OS: EMBER PE attributes (Windows) and Linux syscalls (Android)."),
            ("2. CONSENSUS + ROBUST DNN", "#F4A261", "0.45 XGB + 0.35 RF + 0.20 DNN for clean triage, paired with min-max PGD hardened DNNs."),
            ("3. MULTI-METHOD XAI", "#AFA9EC", "TreeSHAP, LIME local rules, Integrated Gradients, and Semantic Security Domain aggregation."),
            ("4. DP SHIELD + INVARIANTS", "#F87171", "Locks OS-critical headers/syscalls and clips+noises explanations under (ε, δ)-DP accounting."),
        ]
        for col, (title, accent, desc) in zip([s1, s2, s3, s4], pipeline_stages):
            with col:
                st.markdown(
                    f"""
                <div style="background:#0a1520;border:1px solid #1e3a5f;border-top:2px solid {accent};
                            border-radius:8px;padding:12px;height:128px">
                  <div style="font-size:10.5px;font-weight:700;color:{accent};letter-spacing:.4px;margin-bottom:6px">{title}</div>
                  <div style="font-size:11.5px;color:#cbd5e1;line-height:1.5">{desc}</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

        st.write("")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                f"""
            <div style="background:#0a1520;border:1px solid #1e3a5f;border-radius:10px;padding:16px">
              <div style="font-size:11px;color:#5DCAA5;font-weight:600;letter-spacing:.5px;margin-bottom:8px">ANDROID PIPELINE</div>
              <div style="font-size:12px;color:#cbd5e1;line-height:1.85">
                <b style="color:#fff">Dataset:</b> CICMalDroid 2020 ({assets['and_cfg']['train_samples']:,} train / {assets['and_cfg']['test_samples']:,} test slice)<br>
                <b style="color:#fff">Features:</b> 100 Linux syscalls (20 frozen kernel calls, 23 monotonic APIs)<br>
                <b style="color:#fff">Classes:</b> 5 (Adware, Banking, SMS, Riskware, Benign)<br>
                <b style="color:#fff">XGBoost Accuracy:</b> {and_models['xgboost']['accuracy'] * 100:.2f}% &nbsp;|&nbsp;
                <b style="color:#00A896">AUC: {and_models['xgboost']['roc_auc'] * 100:.2f}%</b>
              </div>
            </div>
            """,
                unsafe_allow_html=True,
            )

        with c2:
            st.markdown(
                f"""
            <div style="background:#0a1520;border:1px solid #1e3a5f;border-radius:10px;padding:16px">
              <div style="font-size:11px;color:#F4A261;font-weight:600;letter-spacing:.5px;margin-bottom:8px">WINDOWS PIPELINE</div>
              <div style="font-size:12px;color:#cbd5e1;line-height:1.85">
                <b style="color:#fff">Dataset:</b> EMBER 2018 ({assets['win_cfg']['train_samples']:,} train / {assets['win_cfg']['test_samples']:,} test slice)<br>
                <b style="color:#fff">Features:</b> 100 PE features (3 frozen header flags, 28 monotonic sizes)<br>
                <b style="color:#fff">Classes:</b> Binary (Benign / Malicious)<br>
                <b style="color:#fff">XGBoost Accuracy:</b> {win_models['xgboost']['accuracy'] * 100:.2f}% &nbsp;|&nbsp;
                <b style="color:#F4A261">AUC: {win_models['xgboost']['roc_auc'] * 100:.2f}%</b>
              </div>
            </div>
            """,
                unsafe_allow_html=True,
            )

        st.write("")
        st.markdown("**📋 Verified Held-Out Model Benchmark**")
        model_labels = [
            ("random_forest", "Random Forest"),
            ("xgboost", "XGBoost"),
            ("stacking_ensemble", "Stacking Ensemble"),
            ("deep_baseline", "Baseline DNN"),
            ("deep_robust", "Robust Hardened DNN"),
        ]
        perf_rows = []
        for plat_name, cfg_models in [("Windows PE", win_models), ("Android APK", and_models)]:
            for key, label in model_labels:
                m = cfg_models[key]
                perf_rows.append(
                    {
                        "Platform": plat_name,
                        "Model": label,
                        "Accuracy (%)": round(m["accuracy"] * 100, 2),
                        "Macro-F1": round(m["f1_score"], 4),
                        "ROC-AUC (%)": round(m["roc_auc"] * 100, 2),
                    }
                )
        st.dataframe(pd.DataFrame(perf_rows), use_container_width=True, hide_index=True)

        st.markdown(
            """
        <div style="background:#0a1520;border:1px solid #1e3a5f;border-radius:10px;padding:16px;margin-top:8px">
          <div style="font-size:11px;color:#AFA9EC;font-weight:600;letter-spacing:.5px;margin-bottom:8px">SECURITY &amp; PRIVACY GUARANTEES</div>
          <div style="font-size:12px;color:#cbd5e1;line-height:1.85">
            <b style="color:#fff">Feasible Perturbation Projection:</b> Enforces OS loader and kernel invariants so simulated attacks remain valid executables.<br>
            <b style="color:#fff">Explanation Stability:</b> Tracks Cosine Similarity and Top-10 Jaccard overlap between clean and attacked attributions.<br>
            <b style="color:#fff">(ε, δ)-DP Explanation Scope:</b> Clips L1 norm (C=0.50) and injects calibrated Laplace noise with Dwork Advanced Composition tracking to defend released attributions against inversion (does not apply DP to model training weights).
          </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    # -------------------------------------------------------------------------
    # FOOTER
    # -------------------------------------------------------------------------
    st.markdown(
        """
    <div style="border-top:1px solid #1e3a5f;padding:12px 16px;margin-top:28px;
                display:flex;justify-content:space-between;align-items:center">
      <span style="font-size:11px;color:#64748b">ADV-XCMD · Stacking Ensemble + SHAP + Adversarial Defense</span>
      <span style="font-size:11px;color:#64748b">CICMalDroid 2020 · EMBER 2018</span>
    </div>
    """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
elif "streamlit" in sys.modules:
    # Streamlit executes script top-to-bottom where __name__ may be "__main__" or module
    pass
