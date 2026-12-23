"""
Supervised Classification on the Iris Dataset
----------------------------------------------
Workflow:
1. Load the Iris dataset using Pandas (local `iris.csv`, sourced from
   https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv).
2. Perform exploratory data analysis and generate a Seaborn pairplot.
3. Split data into train/test sets (80/20, stratified) and standardize features
   with StandardScaler (fit strictly on training data to prevent leakage).
4. Train LogisticRegression and DecisionTreeClassifier models.
5. Benchmark Accuracy, Precision, Recall, and F1-score (plus 5-fold CV).
6. Plot confusion matrix heatmaps, 2D decision boundaries (petal length vs.
   petal width), and a model metric comparison bar chart.
"""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for reliable file export
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "iris.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.2
FEATURE_COLS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TARGET_COL = "species"

# Clean, colorblind-friendly palette
PALETTE = {
    "setosa": "#2563EB",      # Royal Blue
    "versicolor": "#D97706",  # Amber
    "virginica": "#059669",   # Emerald
}
SPECIES_ORDER = ["setosa", "versicolor", "virginica"]

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)


# ---------------------------------------------------------------------------
# 1. Load & Inspect Dataset
# ---------------------------------------------------------------------------
def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    print("=" * 70)
    print("1. DATASET OVERVIEW")
    print("=" * 70)
    print(f"Loaded from: {path}")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nMissing values per column:")
    print(df.isnull().sum().to_string())
    print("\nClass distribution:")
    print(df[TARGET_COL].value_counts().reindex(SPECIES_ORDER).to_string())
    print("\nSummary statistics:")
    print(df[FEATURE_COLS].describe().round(3).to_string())
    print()
    return df


# ---------------------------------------------------------------------------
# 2. Exploratory Pairplot
# ---------------------------------------------------------------------------
def plot_pairplot(df: pd.DataFrame) -> Path:
    pair_grid = sns.pairplot(
        df,
        hue=TARGET_COL,
        hue_order=SPECIES_ORDER,
        palette=PALETTE,
        diag_kind="kde",
        plot_kws={"alpha": 0.8, "s": 45, "edgecolor": "white", "linewidth": 0.4},
        diag_kws={"fill": True, "alpha": 0.35, "linewidth": 1.6},
        height=2.3,
    )
    pair_grid.fig.suptitle(
        "Iris Dataset — Exploratory Feature Pairplot",
        y=1.02,
        fontsize=14,
        fontweight="bold",
    )
    out_path = OUTPUT_DIR / "01_exploratory_pairplot.png"
    pair_grid.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(pair_grid.fig)
    return out_path


# ---------------------------------------------------------------------------
# 3 & 4. Split, Scale, Train, and Evaluate Models
# ---------------------------------------------------------------------------
def train_and_evaluate(df: pd.DataFrame):
    X = df[FEATURE_COLS].values
    y_raw = df[TARGET_COL].values

    encoder = LabelEncoder()
    encoder.fit(SPECIES_ORDER)
    y = encoder.transform(y_raw)

    # Stratified 80/20 train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # StandardScaler fit strictly on training data (no data leakage)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("=" * 70)
    print("2. SPLIT & FEATURE SCALING SUMMARY")
    print("=" * 70)
    print(f"Train size: {len(X_train)} samples (80%) | Test size: {len(X_test)} samples (20%)")
    print("Train feature means (before scaling):", np.round(X_train.mean(axis=0), 3))
    print("Train feature stds  (before scaling):", np.round(X_train.std(axis=0), 3))
    print("Train feature means (after scaling): ", np.round(X_train_scaled.mean(axis=0), 3))
    print("Train feature stds  (after scaling): ", np.round(X_train_scaled.std(axis=0), 3))
    print()

    models = {
        "Logistic Regression": LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results = []
    fitted_models = {}
    confusion_matrices = {}
    reports = {}

    print("=" * 70)
    print("3. MODEL BENCHMARKING (TEST SET + 5-FOLD CV ON TRAIN SET)")
    print("=" * 70)

    for name, model in models.items():
        # Cross-validation using a Pipeline so scaling is performed inside each fold
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", model)])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")

        # Fit on scaled training set and evaluate on scaled test set
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

        acc = accuracy_score(y_test, y_pred)
        prec_macro = precision_score(y_test, y_pred, average="macro")
        rec_macro = recall_score(y_test, y_pred, average="macro")
        f1_macro = f1_score(y_test, y_pred, average="macro")
        prec_weighted = precision_score(y_test, y_pred, average="weighted")
        rec_weighted = recall_score(y_test, y_pred, average="weighted")
        f1_weighted = f1_score(y_test, y_pred, average="weighted")

        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(
            y_test, y_pred, target_names=SPECIES_ORDER, digits=4
        )

        fitted_models[name] = model
        confusion_matrices[name] = cm
        reports[name] = report

        results.append(
            {
                "Model": name,
                "Test Accuracy": round(float(acc), 4),
                "Precision (Macro)": round(float(prec_macro), 4),
                "Recall (Macro)": round(float(rec_macro), 4),
                "F1-Score (Macro)": round(float(f1_macro), 4),
                "Precision (Weighted)": round(float(prec_weighted), 4),
                "Recall (Weighted)": round(float(rec_weighted), 4),
                "F1-Score (Weighted)": round(float(f1_weighted), 4),
                "5-Fold CV Mean Acc": round(float(cv_scores.mean()), 4),
                "5-Fold CV Std": round(float(cv_scores.std()), 4),
            }
        )

        print(f"\n--- {name} ---")
        print(f"5-Fold CV Accuracy (train): {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
        print(f"Test Accuracy:              {acc:.4f}")
        print(f"Precision (macro/weighted): {prec_macro:.4f} / {prec_weighted:.4f}")
        print(f"Recall    (macro/weighted): {rec_macro:.4f} / {rec_weighted:.4f}")
        print(f"F1-Score  (macro/weighted): {f1_macro:.4f} / {f1_weighted:.4f}")
        print("\nClassification Report:")
        print(report)

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_DIR / "model_benchmark.csv", index=False)
    with open(OUTPUT_DIR / "model_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Benchmark Summary Table:")
    print(results_df.to_string(index=False))
    print()

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        results_df,
        confusion_matrices,
    )


# ---------------------------------------------------------------------------
# 5a. Confusion Matrix Heatmaps
# ---------------------------------------------------------------------------
def plot_confusion_matrices(confusion_matrices: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (name, cm) in zip(axes, confusion_matrices.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=SPECIES_ORDER,
            yticklabels=SPECIES_ORDER,
            linewidths=0.8,
            linecolor="white",
            annot_kws={"size": 13, "weight": "bold"},
            ax=ax,
        )
        acc = np.trace(cm) / cm.sum()
        ax.set_title(f"{name}\n(Test Accuracy: {acc:.2%})", fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Species", fontweight="bold")
        ax.set_ylabel("True Species", fontweight="bold")

    fig.suptitle(
        "Confusion Matrices on Held-Out Test Set (n = 30)",
        fontsize=14,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    out_path = OUTPUT_DIR / "02_confusion_matrices.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# 5b. 2D Decision Boundary Visualization (Petal Length vs. Petal Width)
# ---------------------------------------------------------------------------
def plot_decision_boundaries(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> Path:
    # Use petal_length (col 2) and petal_width (col 3) for interpretable 2D boundaries
    idx = [2, 3]
    scaler_2d = StandardScaler()
    X_tr_2d = scaler_2d.fit_transform(X_train[:, idx])
    X_te_2d = scaler_2d.transform(X_test[:, idx])

    models_2d = {
        "Logistic Regression": LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    }

    region_cmap = ListedColormap(["#BFDBFE", "#FDE68A", "#A7F3D0"])
    point_colors = [PALETTE[s] for s in SPECIES_ORDER]

    # Meshgrid in standardized feature space
    x_min, x_max = min(X_tr_2d[:, 0].min(), X_te_2d[:, 0].min()) - 0.6, max(
        X_tr_2d[:, 0].max(), X_te_2d[:, 0].max()
    ) + 0.6
    y_min, y_max = min(X_tr_2d[:, 1].min(), X_te_2d[:, 1].min()) - 0.6, max(
        X_tr_2d[:, 1].max(), X_te_2d[:, 1].max()
    ) + 0.6
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 400), np.linspace(y_min, y_max, 400))
    grid = np.c_[xx.ravel(), yy.ravel()]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharex=True, sharey=True)

    for ax, (name, model) in zip(axes, models_2d.items()):
        model.fit(X_tr_2d, y_train)
        acc_2d = accuracy_score(y_test, model.predict(X_te_2d))

        Z = model.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.65, cmap=region_cmap)
        ax.contour(xx, yy, Z, colors="#334155", linewidths=0.7, alpha=0.55)

        for cls_idx, species in enumerate(SPECIES_ORDER):
            tr_mask = y_train == cls_idx
            te_mask = y_test == cls_idx
            ax.scatter(
                X_tr_2d[tr_mask, 0],
                X_tr_2d[tr_mask, 1],
                c=point_colors[cls_idx],
                label=f"{species} (train)",
                s=42,
                alpha=0.85,
                edgecolor="white",
                linewidth=0.6,
            )
            ax.scatter(
                X_te_2d[te_mask, 0],
                X_te_2d[te_mask, 1],
                c=point_colors[cls_idx],
                marker="^",
                label=f"{species} (test)",
                s=72,
                edgecolor="#0F172A",
                linewidth=0.9,
            )

        ax.set_title(
            f"{name} (2D)\n(Test Accuracy: {acc_2d:.2%})",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xlabel("Petal Length (standardized)", fontweight="bold")

    axes[0].set_ylabel("Petal Width (standardized)", fontweight="bold")

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=True,
        bbox_to_anchor=(0.5, -0.06),
        fontsize=9.5,
    )
    fig.suptitle(
        "Decision Boundaries — Standardized Petal Length vs. Petal Width",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = OUTPUT_DIR / "03_decision_boundaries.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# 5c. Metric Comparison Bar Chart
# ---------------------------------------------------------------------------
def plot_metric_comparison(results_df: pd.DataFrame) -> Path:
    metrics = [
        "Test Accuracy",
        "Precision (Macro)",
        "Recall (Macro)",
        "F1-Score (Macro)",
        "5-Fold CV Mean Acc",
    ]
    melted = results_df.melt(
        id_vars="Model", value_vars=metrics, var_name="Metric", value_name="Score"
    )

    fig, ax = plt.subplots(figsize=(10, 4.8))
    bars = sns.barplot(
        data=melted,
        x="Metric",
        y="Score",
        hue="Model",
        palette=["#2563EB", "#059669"],
        ax=ax,
    )
    for container in bars.containers:
        bars.bar_label(container, fmt="%.3f", padding=3, fontsize=9)

    ax.set_ylim(0.75, 1.05)
    ax.set_ylabel("Score", fontweight="bold")
    ax.set_xlabel("")
    ax.set_title(
        "Model Performance Benchmark — Logistic Regression vs. Decision Tree",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(title="Model", frameon=True, loc="lower right")
    plt.xticks(rotation=10)
    plt.tight_layout()
    out_path = OUTPUT_DIR / "04_model_comparison.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    df = load_dataset(DATA_PATH)
    p1 = plot_pairplot(df)
    (
        X_train,
        X_test,
        y_train,
        y_test,
        results_df,
        confusion_matrices,
    ) = train_and_evaluate(df)
    p2 = plot_confusion_matrices(confusion_matrices)
    p3 = plot_decision_boundaries(X_train, X_test, y_train, y_test)
    p4 = plot_metric_comparison(results_df)

    print("Saved outputs:")
    for p in [
        p1,
        p2,
        p3,
        p4,
        OUTPUT_DIR / "model_benchmark.csv",
        OUTPUT_DIR / "model_benchmark.json",
    ]:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
