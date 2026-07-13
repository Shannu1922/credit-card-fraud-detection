"""
End-to-end fraud-detection pipeline used to generate the example charts and the
metrics table in the README.

It mirrors `notebooks/fraud_detection.ipynb` but as a plain script so the whole
thing can be reproduced with a single command:

    python src/run_pipeline.py

Data resolution order:
  1. data/creditcard.csv       <- the REAL Kaggle file, if you downloaded it
  2. data/creditcard_demo.csv  <- synthetic surrogate (auto-generated if absent)

Outputs:
  images/*.png                 <- EDA + evaluation charts
  results/metrics.csv, .md     <- per-model precision/recall/F1/ROC-AUC/PR-AUC
"""
from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")  # headless: write PNGs without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = pathlib.Path(__file__).resolve().parents[1]
IMAGES = ROOT / "images"
RESULTS = ROOT / "results"
DATA = ROOT / "data"
RANDOM_STATE = 42

sns.set_theme(style="whitegrid", context="talk")


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_data() -> tuple[pd.DataFrame, bool]:
    """Load the real dataset if present, else a synthetic surrogate."""
    real = DATA / "creditcard.csv"
    if real.exists():
        print(f"Loading REAL dataset: {real}")
        return pd.read_csv(real), True

    demo = DATA / "creditcard_demo.csv"
    if not demo.exists():
        print("Real dataset not found — generating synthetic surrogate...")
        from make_demo_data import make_demo_dataframe

        make_demo_dataframe().to_csv(demo, index=False)
    print(f"Loading SYNTHETIC surrogate: {demo}")
    return pd.read_csv(demo), False


# --------------------------------------------------------------------------- #
# EDA charts
# --------------------------------------------------------------------------- #
def plot_eda(df: pd.DataFrame) -> None:
    counts = df["Class"].value_counts().sort_index()

    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    bars = ax[0].bar(["Legit (0)", "Fraud (1)"], counts.values,
                     color=["#4C72B0", "#C44E52"])
    ax[0].set_title("Class distribution (count)")
    ax[0].set_ylabel("Transactions")
    for b, v in zip(bars, counts.values):
        ax[0].text(b.get_x() + b.get_width() / 2, v, f"{v:,}",
                   ha="center", va="bottom")
    ax[1].bar(["Legit (0)", "Fraud (1)"],
              counts.values / counts.values.sum() * 100,
              color=["#4C72B0", "#C44E52"])
    ax[1].set_title("Class distribution (%)  — extreme imbalance")
    ax[1].set_ylabel("Share of transactions (%)")
    fig.tight_layout()
    fig.savefig(IMAGES / "class_distribution.png", dpi=120)
    plt.close(fig)

    # Amount distribution by class (log-scaled y).
    fig, ax = plt.subplots(figsize=(12, 5))
    for cls, color, label in [(0, "#4C72B0", "Legit"), (1, "#C44E52", "Fraud")]:
        ax.hist(df.loc[df["Class"] == cls, "Amount"], bins=60, alpha=0.6,
                color=color, label=label, log=True)
    ax.set_title("Transaction amount by class (log count)")
    ax.set_xlabel("Amount")
    ax.set_ylabel("Count (log)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMAGES / "amount_distribution.png", dpi=120)
    plt.close(fig)

    # Correlation heatmap.
    fig, ax = plt.subplots(figsize=(16, 13))
    sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", center=0,
                square=True, cbar_kws={"shrink": 0.6}, ax=ax)
    ax.set_title("Feature correlation matrix")
    fig.tight_layout()
    fig.savefig(IMAGES / "correlation_heatmap.png", dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Modeling
# --------------------------------------------------------------------------- #
def build_models() -> dict:
    """Three models. Class imbalance handled two complementary ways:

    * LogisticRegression / RandomForest use class_weight='balanced'.
    * XGBoost uses scale_pos_weight.
    * PLUS the training set is SMOTE-resampled (see main) — we report the
      SMOTE variants, which is the stronger, more honest setup for recall.
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=None, n_jobs=-1,
            class_weight="balanced", random_state=RANDOM_STATE
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            subsample=0.9, colsample_bytree=0.9, eval_metric="aucpr",
            tree_method="hist", random_state=RANDOM_STATE,
        ),
    }


def evaluate(name, model, X_test, y_test) -> dict:
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    report = classification_report(y_test, pred, output_dict=True,
                                   zero_division=0)
    return {
        "model": name,
        "precision": report["1"]["precision"],
        "recall": report["1"]["recall"],
        "f1": report["1"]["f1-score"],
        "roc_auc": roc_auc_score(y_test, proba),
        "pr_auc": average_precision_score(y_test, proba),
        "_proba": proba,
        "_pred": pred,
    }


def plot_curves(results, y_test) -> None:
    # ROC curves.
    fig, ax = plt.subplots(figsize=(9, 8))
    for r in results:
        fpr, tpr, _ = roc_curve(y_test, r["_proba"])
        ax.plot(fpr, tpr, lw=2, label=f"{r['model']} (AUC={r['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves")
    ax.legend(loc="lower right", fontsize=13)
    fig.tight_layout()
    fig.savefig(IMAGES / "roc_curves.png", dpi=120)
    plt.close(fig)

    # Precision-Recall curves (the metric that matters under heavy imbalance).
    baseline = y_test.mean()
    fig, ax = plt.subplots(figsize=(9, 8))
    for r in results:
        prec, rec, _ = precision_recall_curve(y_test, r["_proba"])
        ax.plot(rec, prec, lw=2, label=f"{r['model']} (PR-AUC={r['pr_auc']:.3f})")
    ax.axhline(baseline, color="k", ls="--", lw=1,
               label=f"Baseline (fraud rate={baseline:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves")
    ax.legend(loc="upper right", fontsize=13)
    fig.tight_layout()
    fig.savefig(IMAGES / "pr_curves.png", dpi=120)
    plt.close(fig)

    # Confusion matrices.
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5))
    for ax, r in zip(np.atleast_1d(axes), results):
        cm = confusion_matrix(y_test, r["_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Legit", "Fraud"], yticklabels=["Legit", "Fraud"])
        ax.set_title(f"{r['model']}\nrecall={r['recall']:.2f}  prec={r['precision']:.2f}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(IMAGES / "confusion_matrices.png", dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    for d in (IMAGES, RESULTS):
        d.mkdir(exist_ok=True)

    df, is_real = load_data()
    print(f"Shape: {df.shape}  |  fraud rate: {df['Class'].mean():.4%}")

    plot_eda(df)

    X = df.drop(columns=["Class"])
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )

    # Scale only Time and Amount (V1..V28 are already PCA-standardized).
    scaler = StandardScaler()
    for col in ("Time", "Amount"):
        X_train[col] = scaler.fit_transform(X_train[[col]])
        X_test[col] = scaler.transform(X_test[[col]])

    # SMOTE on the TRAINING set only (never touch the test set).
    print("Applying SMOTE to the training set...")
    X_res, y_res = SMOTE(random_state=RANDOM_STATE).fit_resample(X_train, y_train)
    print(f"  before: {np.bincount(y_train)}  ->  after: {np.bincount(y_res)}")

    results = []
    for name, model in build_models().items():
        print(f"Training {name}...")
        model.fit(X_res, y_res)
        results.append(evaluate(name, model, X_test, y_test))

    plot_curves(results, y_test)

    # Persist metrics.
    metrics = pd.DataFrame(
        [{k: r[k] for k in ("model", "precision", "recall", "f1", "roc_auc", "pr_auc")}
         for r in results]
    ).sort_values("pr_auc", ascending=False)
    metrics.to_csv(RESULTS / "metrics.csv", index=False)

    tag = "REAL Kaggle data" if is_real else "SYNTHETIC surrogate (demo only)"
    lines = [f"# Results ({tag})", "",
             "| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |",
             "|-------|-----------|--------|----|---------|--------|"]
    for _, row in metrics.iterrows():
        lines.append(
            f"| {row['model']} | {row['precision']:.3f} | {row['recall']:.3f} | "
            f"{row['f1']:.3f} | {row['roc_auc']:.3f} | {row['pr_auc']:.3f} |"
        )
    (RESULTS / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n" + "\n".join(lines))
    print(f"\nCharts -> {IMAGES}\nMetrics -> {RESULTS}")


if __name__ == "__main__":
    main()
