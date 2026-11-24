"""Find headlines on which BERT and the best baseline disagree.

BERT prediction = majority vote over seeds; probability = mean over seeds.
Outputs CSVs to results/error_analysis/ and prints the most confident cases.

Usage:  python -m src.error_analysis [--baseline baseline_logreg] [--top 10]
"""
import argparse
import glob
import json

import pandas as pd

from src import config
from src.data import load_splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args()

    name = a.baseline or json.loads((config.RESULTS_DIR / "baseline_summary.json").read_text())["best_by_val"]
    _, _, test = load_splits()
    base = pd.read_csv(config.PREDS_DIR / f"{name}.csv")
    berts = [pd.read_csv(f) for f in sorted(glob.glob(str(config.PREDS_DIR / "bert_seed*.csv")))]
    assert berts, "no BERT predictions found"

    df = test[["headline"]].copy()
    df["label"] = base["y_true"]
    df["baseline_pred"] = base["y_pred"]
    df["baseline_prob"] = base["prob_sarcastic"]
    df["bert_prob"] = sum(b["prob_sarcastic"] for b in berts) / len(berts)
    df["bert_pred"] = (df["bert_prob"] >= 0.5).astype(int)
    df["headline_words"] = df["headline"].str.split().str.len()

    out = config.RESULTS_DIR / "error_analysis"
    out.mkdir(parents=True, exist_ok=True)
    bert_ok, base_ok = df.bert_pred == df.label, df.baseline_pred == df.label
    groups = {
        "bert_right_baseline_wrong": df[bert_ok & ~base_ok],
        "baseline_right_bert_wrong": df[~bert_ok & base_ok],
        "both_wrong": df[~bert_ok & ~base_ok],
    }
    print(f"Baseline: {name} | BERT: majority vote of {len(berts)} seed(s)")
    for g, part in groups.items():
        part.to_csv(out / f"{g}.csv", index=False)
        print(f"{g:28s}: {len(part):5d} ({len(part)/len(df):.1%})")
        conf = (part["bert_prob"] - 0.5).abs() + (part["baseline_prob"] - 0.5).abs()
        for _, r in part.loc[conf.sort_values(ascending=False).index].head(a.top).iterrows():
            print(f"   label={r.label} bert={r.bert_prob:.2f} base={r.baseline_prob:.2f} | {r.headline}")
    print(f"\nMean headline length (words): both right = {df[bert_ok & base_ok].headline_words.mean():.1f}, "
          f"both wrong = {groups['both_wrong'].headline_words.mean():.1f}")


if __name__ == "__main__":
    main()
