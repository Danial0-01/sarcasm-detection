"""Compute metrics for every predictions file in results/preds/ and plot confusion matrices.

Usage:  python -m src.evaluate
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from src import config


def compute_metrics(y_true, y_pred) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "precision_macro": p, "recall_macro": r,
            "f1_macro": f, "f1_sarcastic": f1_score(y_true, y_pred, pos_label=1)}


def load_preds():
    runs = {}
    for f in sorted(glob.glob(str(config.PREDS_DIR / "*.csv"))):
        runs[os.path.splitext(os.path.basename(f))[0]] = pd.read_csv(f)
    if not runs:
        raise FileNotFoundError("No predictions in results/preds/ - run the baseline / BERT scripts first.")
    return runs


def plot_confusion(df, title, path):
    cm = confusion_matrix(df["y_true"], df["y_pred"])
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm, cmap="Blues")
    names = [config.LABEL_NAMES[0], config.LABEL_NAMES[1]]
    ax.set_xticks([0, 1], names, rotation=20)
    ax.set_yticks([0, 1], names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=9)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    runs = load_preds()
    rows = [{"run": n, **compute_metrics(d["y_true"], d["y_pred"])} for n, d in runs.items()]
    per_run = pd.DataFrame(rows)
    per_run["model"] = per_run["run"].str.replace(r"_seed\d+$", "", regex=True)
    per_run.to_csv(config.RESULTS_DIR / "metrics_per_run.csv", index=False)

    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_sarcastic"]
    agg = per_run.groupby("model")[metrics].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_runs"] = per_run.groupby("model").size()
    agg.to_csv(config.RESULTS_DIR / "metrics_summary.csv")

    print("\nTest-set results (mean over runs; std only meaningful for multi-seed models)\n")
    print(agg.round(4).to_string())

    for model, grp in per_run.groupby("model"):
        first = grp["run"].iloc[0]
        plot_confusion(runs[first], f"{first}", config.RESULTS_DIR / f"confusion_{model}.png")
    print(f"\nSaved metrics and confusion matrices to {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
