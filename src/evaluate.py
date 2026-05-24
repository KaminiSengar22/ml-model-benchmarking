"""
evaluate.py
-----------
Phase 5 : Generate all evaluation plots and save to /results.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    ConfusionMatrixDisplay
)
from sklearn.preprocessing import label_binarize
import sys
sys.path.insert(0, os.path.dirname(__file__))
from preprocess import load_data, clean_data, encode_target, split_and_scale
from train import train_all

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

PALETTE = ["#4F8EF7", "#F76C5E", "#43C59E", "#F5A623", "#A78BFA", "#F87171"]
CLASS_NAMES = ["Dropout", "Enrolled", "Graduate"]


# ── 1. Benchmark comparison bar chart ─────────────────────────────────────────
def plot_benchmark(results: dict):
    models  = list(results.keys())
    metrics = ["accuracy", "precision", "recall", "f1"]
    x = np.arange(len(models))
    width = 0.18

    fig, ax = plt.subplots(figsize=(14, 6))
    fig.patch.set_facecolor("#0F1117")
    ax.set_facecolor("#0F1117")

    colors = ["#4F8EF7", "#43C59E", "#F5A623", "#F76C5E"]
    for i, metric in enumerate(metrics):
        vals = [results[m]["metrics"][metric] for m in models]
        bars = ax.bar(x + i * width, vals, width, label=metric.capitalize(),
                      color=colors[i], alpha=0.88, edgecolor="none")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=7.5,
                    color="white", fontweight="bold")

    ax.set_xlabel("Model", color="white", fontsize=11)
    ax.set_ylabel("Score", color="white", fontsize=11)
    ax.set_title("Model Benchmarking — All Metrics Comparison", color="white",
                 fontsize=14, fontweight="bold", pad=16)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(models, rotation=15, ha="right", color="white", fontsize=9)
    ax.tick_params(colors="white")
    ax.set_ylim(0, 1.12)
    ax.spines[:].set_color("#333")
    ax.legend(facecolor="#1a1a2e", edgecolor="#444", labelcolor="white", fontsize=9)
    ax.yaxis.grid(True, color="#333", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    path = os.path.join(RESULTS_DIR, "benchmark_comparison.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved: {path}")


# ── 2. Confusion matrices (all 6, 2×3 grid) ───────────────────────────────────
def plot_confusion_matrices(results: dict, y_test: np.ndarray):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.patch.set_facecolor("#0F1117")
    fig.suptitle("Confusion Matrices — All Models", color="white",
                 fontsize=15, fontweight="bold", y=1.01)

    for ax, (name, data) in zip(axes.flatten(), results.items()):
        cm = confusion_matrix(y_test, data["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", ax=ax,
                    cmap="Blues", linewidths=0.5,
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                    cbar=False)
        ax.set_title(name, color="white", fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted", color="#aaa", fontsize=8)
        ax.set_ylabel("Actual", color="#aaa", fontsize=8)
        ax.tick_params(colors="white", labelsize=7)
        ax.set_facecolor("#0F1117")

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "confusion_matrices.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved: {path}")


# ── 3. ROC curves (one-vs-rest, all models on one plot) ───────────────────────
def plot_roc_curves(results: dict, X_test: np.ndarray, y_test: np.ndarray, n_classes: int = 3):
    y_bin = label_binarize(y_test, classes=list(range(n_classes)))

    fig, axes = plt.subplots(1, n_classes, figsize=(16, 5))
    fig.patch.set_facecolor("#0F1117")
    fig.suptitle("ROC Curves — One-vs-Rest per Class", color="white",
                 fontsize=14, fontweight="bold")

    for cls_idx, ax in enumerate(axes):
        ax.set_facecolor("#0F1117")
        ax.plot([0, 1], [0, 1], "w--", alpha=0.3, lw=1, label="Random (AUC=0.50)")

        for (name, data), color in zip(results.items(), PALETTE):
            model = data["model"]
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_test)[:, cls_idx]
            elif hasattr(model, "decision_function"):
                probs = model.decision_function(X_test)
                if probs.ndim > 1:
                    probs = probs[:, cls_idx]
            else:
                continue

            fpr, tpr, _ = roc_curve(y_bin[:, cls_idx], probs)
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=color, lw=1.5,
                    label=f"{name} (AUC={roc_auc:.2f})")

        ax.set_title(f"Class: {CLASS_NAMES[cls_idx]}", color="white", fontsize=10)
        ax.set_xlabel("False Positive Rate", color="#aaa", fontsize=8)
        ax.set_ylabel("True Positive Rate", color="#aaa", fontsize=8)
        ax.tick_params(colors="white", labelsize=7)
        ax.spines[:].set_color("#333")
        ax.legend(facecolor="#1a1a2e", edgecolor="#444",
                  labelcolor="white", fontsize=6.5, loc="lower right")
        ax.yaxis.grid(True, color="#333", linestyle="--", alpha=0.4)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "roc_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved: {path}")


# ── 4. Feature importance (Random Forest) ─────────────────────────────────────
def plot_feature_importance(results: dict, feature_names: list, top_n: int = 15):
    rf = results["Random Forest"]["model"]
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    top_features = [feature_names[i] for i in indices]
    top_importances = importances[indices]

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor("#0F1117")
    ax.set_facecolor("#0F1117")

    colors = plt.cm.Blues(np.linspace(0.4, 0.9, top_n))[::-1]
    bars = ax.barh(range(top_n), top_importances[::-1], color=colors[::-1],
                   edgecolor="none", height=0.65)

    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_features[::-1], color="white", fontsize=9)
    ax.set_xlabel("Feature Importance Score", color="white", fontsize=10)
    ax.set_title(f"Top {top_n} Feature Importances — Random Forest",
                 color="white", fontsize=13, fontweight="bold", pad=14)
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#333")
    ax.xaxis.grid(True, color="#333", linestyle="--", alpha=0.5)

    for bar, val in zip(bars, top_importances[::-1]):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", color="white", fontsize=7.5)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "feature_importance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved: {path}")


# ── 5. Training time comparison ───────────────────────────────────────────────
def plot_training_time(results: dict):
    models = list(results.keys())
    times  = [results[m]["metrics"]["train_time_sec"] for m in models]

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor("#0F1117")
    ax.set_facecolor("#0F1117")

    bars = ax.bar(models, times, color=PALETTE, edgecolor="none", width=0.55)
    for bar, t in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                f"{t:.3f}s", ha="center", va="bottom", color="white",
                fontsize=8.5, fontweight="bold")

    ax.set_xlabel("Model", color="white", fontsize=11)
    ax.set_ylabel("Training Time (seconds)", color="white", fontsize=11)
    ax.set_title("Training Time Comparison", color="white",
                 fontsize=13, fontweight="bold", pad=14)
    ax.tick_params(colors="white")
    plt.xticks(rotation=15, ha="right", color="white")
    ax.spines[:].set_color("#333")
    ax.yaxis.grid(True, color="#333", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "training_time.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved: {path}")


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading & preprocessing data...")
    df = load_data()
    df = clean_data(df)
    df, le = encode_target(df)
    X_train, X_test, y_train, y_test, scaler = split_and_scale(df)
    feature_names = list(df.drop(columns=["target"]).columns)

    print("\nTraining models...")
    results = train_all(X_train, X_test, y_train, y_test)

    print("\nGenerating plots...")
    plot_benchmark(results)
    plot_confusion_matrices(results, y_test)
    plot_roc_curves(results, X_test, y_test)
    plot_feature_importance(results, feature_names)
    plot_training_time(results)

    print("\nAll plots saved to /results folder.")
