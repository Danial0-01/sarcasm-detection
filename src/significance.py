"""Statistical comparison of fine-tuned BERT vs. the best TF-IDF baseline.

Three complementary views (all on the same test set):
  1. McNemar's exact test on paired predictions, per BERT seed.
  2. Paired bootstrap 95% CI for  F1_macro(BERT) - F1_macro(baseline)  (differences are
     averaged over the BERT seeds in every resample). Captures test-set sampling noise.
  3. One-sample t-test of the BERT seed F1 scores against the (deterministic) baseline F1.
     Captures training-seed variance; low power with few seeds, so interpret with care.

Usage:  python -m src.significance [--baseline baseline_logreg] [--n_boot 5000]
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from src import config


def fast_macro_f1(y, p):
    """Macro F1 for binary labels using confusion counts (fast enough for bootstrapping)."""
    tp1 = np.sum((y == 1) & (p == 1)); fp1 = np.sum((y == 0) & (p == 1)); fn1 = np.sum((y == 1) & (p == 0))
    tp0 = np.sum((y == 0) & (p == 0)); fp0 = np.sum((y == 1) & (p == 0)); fn0 = np.sum((y == 0) & (p == 1))
    f = lambda tp, fp, fn: 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)
    return (f(tp1, fp1, fn1) + f(tp0, fp0, fn0)) / 2


def mcnemar_exact(y, p_a, p_b):
    """Exact two-sided McNemar test. a = baseline, b = BERT. Returns (b_only_wrong, a_only_wrong, p)."""
    a_ok, b_ok = p_a == y, p_b == y
    n_a_only = int(np.sum(a_ok & ~b_ok))   # baseline right, BERT wrong
    n_b_only = int(np.sum(~a_ok & b_ok))   # BERT right, baseline wrong
    n = n_a_only + n_b_only
    p = 1.0 if n == 0 else stats.binomtest(min(n_a_only, n_b_only), n, 0.5).pvalue
    return n_a_only, n_b_only, float(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default=None, help="name of baseline preds file (default: best by validation F1)")
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    base_name = a.baseline
    if base_name is None:
        base_name = json.loads((config.RESULTS_DIR / "baseline_summary.json").read_text())["best_by_val"]
    base = pd.read_csv(config.PREDS_DIR / f"{base_name}.csv")
    y = base["y_true"].to_numpy()
    p_base = base["y_pred"].to_numpy()

    bert_files = sorted(glob.glob(str(config.PREDS_DIR / "bert_seed*.csv")))
    if not bert_files:
        raise FileNotFoundError("No BERT predictions found (results/preds/bert_seed*.csv).")
    bert = {os.path.basename(f)[:-4]: pd.read_csv(f) for f in bert_files}
    for n, d in bert.items():
        assert (d["y_true"].to_numpy() == y).all(), f"{n}: test labels differ from baseline's"

    f1_base = fast_macro_f1(y, p_base)
    f1_bert = {n: fast_macro_f1(y, d["y_pred"].to_numpy()) for n, d in bert.items()}
    print(f"Baseline ({base_name}) macro-F1: {f1_base:.4f}")

    # 1. McNemar per seed
    mc_rows = []
    for n, d in bert.items():
        a_only, b_only, p = mcnemar_exact(y, p_base, d["y_pred"].to_numpy())
        mc_rows.append({"run": n, "bert_macro_f1": f1_bert[n], "baseline_only_correct": a_only,
                        "bert_only_correct": b_only, "mcnemar_p": p})
    mc = pd.DataFrame(mc_rows)

    # 2. paired bootstrap of the mean-over-seeds F1 difference
    rng = np.random.default_rng(a.seed)
    n = len(y)
    P = np.stack([d["y_pred"].to_numpy() for d in bert.values()])
    diffs = np.empty(a.n_boot)
    for i in range(a.n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        diffs[i] = np.mean([fast_macro_f1(yb, P[k][idx]) for k in range(len(P))]) - fast_macro_f1(yb, p_base[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    boot_p = float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())))
    mean_diff = float(np.mean(list(f1_bert.values())) - f1_base)

    # 3. t-test over seeds vs. baseline
    vals = np.array(list(f1_bert.values()))
    if len(vals) > 1 and vals.std(ddof=1) > 0:
        t_res = stats.ttest_1samp(vals, f1_base)
        t_stat, t_p = float(t_res.statistic), float(t_res.pvalue)
    else:
        t_stat, t_p = float("nan"), float("nan")

    print("\n[1] McNemar's exact test (per seed)")
    print(mc.round(4).to_string(index=False))
    print(f"\n[2] Paired bootstrap ({a.n_boot} resamples): mean BERT - baseline macro-F1 = {mean_diff:+.4f}, "
          f"95% CI [{lo:+.4f}, {hi:+.4f}], bootstrap p ~ {boot_p:.4f}")
    print(f"[3] One-sample t-test of BERT seed F1s (n={len(vals)}) vs baseline: "
          f"mean={vals.mean():.4f} sd={vals.std(ddof=1) if len(vals) > 1 else float('nan'):.4f} "
          f"t={t_stat:.3f}, p={t_p:.4g}")
    all_sig = bool((mc["mcnemar_p"] < 0.05).all())
    if lo > 0 and all_sig:
        verdict = "BERT significantly better than baseline"
    elif hi < 0 and all_sig:
        verdict = "BERT significantly worse than baseline"
    else:
        verdict = "no conclusive significant difference"
    print(f"\nVerdict (bootstrap CI excludes 0 AND every seed has McNemar p<0.05): {verdict}")

    mc.to_csv(config.RESULTS_DIR / "significance_mcnemar.csv", index=False)
    (config.RESULTS_DIR / "significance_summary.json").write_text(json.dumps({
        "baseline": base_name, "baseline_f1_macro": f1_base, "bert_f1_macro_mean": float(vals.mean()),
        "bert_f1_macro_per_seed": f1_bert, "mean_diff": mean_diff, "bootstrap_ci95": [float(lo), float(hi)],
        "bootstrap_p": boot_p, "ttest_t": t_stat, "ttest_p": t_p, "verdict": verdict}, indent=2))


if __name__ == "__main__":
    main()
