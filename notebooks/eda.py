"""
eda.py  —  Phase 2: Exploratory Data Analysis
=============================================
Run this file after downloading the dataset.
It saves all EDA charts to /results/eda/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

DATA_PATH    = os.path.join(os.path.dirname(__file__), "..", "data", "dataset.csv")
EDA_OUT_DIR  = os.path.join(os.path.dirname(__file__), "..", "results", "eda")
os.makedirs(EDA_OUT_DIR, exist_ok=True)

DARK_BG = "#0F1117"
plt.rcParams.update({
    "figure.facecolor": DARK_BG,
    "axes.facecolor":   DARK_BG,
    "text.color":       "white",
    "axes.labelcolor":  "white",
    "xtick.color":      "white",
    "ytick.color":      "white",
    "axes.edgecolor":   "#444",
    "grid.color":       "#333",
})

# ── Load ──────────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH, sep=";")
df.columns = df.columns.str.strip().str.replace(" ", "_").str.lower()

print("=" * 55)
print("DATASET OVERVIEW")
print("=" * 55)
print(f"Shape        : {df.shape[0]} rows × {df.shape[1]} columns")
print(f"Target dist  :\n{df['target'].value_counts()}")
print(f"\nNull values  :\n{df.isnull().sum()[df.isnull().sum() > 0]}")
print(f"\nData types   :\n{df.dtypes.value_counts()}")
print("\nFirst 5 rows:")
print(df.head())

# ── Plot 1: Target distribution ───────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
counts = df["target"].value_counts()
colors = ["#F76C5E", "#4F8EF7", "#43C59E"]

axes[0].bar(counts.index, counts.values, color=colors, width=0.5, edgecolor="none")
for i, (label, val) in enumerate(counts.items()):
    axes[0].text(i, val + 20, str(val), ha="center", color="white",
                 fontsize=10, fontweight="bold")
axes[0].set_title("Target Class Distribution", fontsize=12, fontweight="bold", pad=10)
axes[0].set_xlabel("Target")
axes[0].set_ylabel("Count")
axes[0].yaxis.grid(True, linestyle="--", alpha=0.4)
axes[0].set_axisbelow(True)

axes[1].pie(counts.values, labels=counts.index, autopct="%1.1f%%",
            colors=colors, startangle=140,
            textprops={"color": "white", "fontsize": 10})
axes[1].set_title("Target Class Proportion", fontsize=12, fontweight="bold", pad=10)

plt.tight_layout()
path = os.path.join(EDA_OUT_DIR, "01_target_distribution.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print(f"\nSaved: {path}")

# ── Plot 2: Numeric feature distributions ─────────────────────────────────────
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
numeric_cols = [c for c in numeric_cols if c != "target"][:12]  # top 12

fig, axes = plt.subplots(3, 4, figsize=(18, 12))
fig.suptitle("Feature Distributions", fontsize=14, fontweight="bold", y=1.01, color="white")
palette = {"Dropout": "#F76C5E", "Enrolled": "#4F8EF7", "Graduate": "#43C59E"}

for ax, col in zip(axes.flatten(), numeric_cols):
    for target_class, color in palette.items():
        subset = df[df["target"] == target_class][col]
        ax.hist(subset, bins=30, alpha=0.6, color=color, label=target_class, edgecolor="none")
    ax.set_title(col.replace("_", " ").title(), fontsize=9, fontweight="bold")
    ax.set_xlabel("")
    ax.tick_params(labelsize=7)
    ax.yaxis.grid(True, linestyle="--", alpha=0.3)

handles = [plt.Rectangle((0, 0), 1, 1, fc=c) for c in palette.values()]
fig.legend(handles, palette.keys(), loc="upper right", facecolor="#1a1a2e",
           edgecolor="#444", labelcolor="white", fontsize=9)
plt.tight_layout()
path = os.path.join(EDA_OUT_DIR, "02_feature_distributions.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {path}")

# ── Plot 3: Correlation heatmap ───────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(16, 14))
corr = df[numeric_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", ax=ax,
            cmap="coolwarm", center=0, linewidths=0.3,
            annot_kws={"size": 7}, vmin=-1, vmax=1)
ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold", pad=14, color="white")
ax.tick_params(colors="white", labelsize=8)
plt.tight_layout()
path = os.path.join(EDA_OUT_DIR, "03_correlation_heatmap.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {path}")

# ── Plot 4: Boxplots — top 6 numeric features by class ────────────────────────
top_features = numeric_cols[:6]
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle("Feature Distribution by Target Class (Boxplots)",
             fontsize=13, fontweight="bold", color="white")
colors = ["#F76C5E", "#4F8EF7", "#43C59E"]

for ax, col in zip(axes.flatten(), top_features):
    groups = [df[df["target"] == cls][col].dropna() for cls in df["target"].unique()]
    bp = ax.boxplot(groups, patch_artist=True, notch=False,
                    medianprops=dict(color="white", linewidth=2))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    for whisker in bp["whiskers"]:
        whisker.set_color("#aaa")
    for cap in bp["caps"]:
        cap.set_color("#aaa")
    ax.set_xticklabels(df["target"].unique(), fontsize=8)
    ax.set_title(col.replace("_", " ").title(), fontsize=9, fontweight="bold")
    ax.yaxis.grid(True, linestyle="--", alpha=0.3)

plt.tight_layout()
path = os.path.join(EDA_OUT_DIR, "04_boxplots_by_class.png")
plt.savefig(path, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {path}")

# ── Plot 5: Missing values bar ────────────────────────────────────────────────
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)

if len(missing) > 0:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(missing.index, missing.values, color="#F5A623", edgecolor="none")
    ax.set_title("Missing Values per Column", fontsize=12, fontweight="bold")
    ax.set_xlabel("Column")
    ax.set_ylabel("Missing Count")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    path = os.path.join(EDA_OUT_DIR, "05_missing_values.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")
else:
    print("No missing values found — skipping missing values plot.")

print("\nEDA complete. All charts saved to results/eda/")
