"""TF-IDF + Logistic Regression / Linear SVM baselines.

Hyperparameters are chosen on the validation set only (macro F1). The final model is
trained on the training split and evaluated once on the test split.

Usage:  python -m src.baseline
"""
import itertools
import json
import time

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src import config
from src.data import load_splits

# token pattern that also keeps punctuation marks (?, !, quotes) as tokens
TOKEN_WORDS = r"(?u)\b\w\w+\b"
TOKEN_PUNCT = r"(?u)\b\w+\b|[^\w\s]"

GRID = {
    "ngram_range": [(1, 1), (1, 2), (1, 3)],
    "min_df": [1, 2],
    "keep_punct": [False, True],
    "C": [0.1, 0.3, 1, 3, 10],
}


def build_pipeline(model: str, ngram_range, min_df, keep_punct, C, calibrate=False):
    vec = TfidfVectorizer(
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=True,
        lowercase=True,
        strip_accents="unicode",
        token_pattern=TOKEN_PUNCT if keep_punct else TOKEN_WORDS,
    )
    if model == "logreg":
        clf = LogisticRegression(C=C, max_iter=2000, solver="liblinear")
    elif model == "svm":
        svm = LinearSVC(C=C)
        # LinearSVC has no probabilities -> calibrate (sigmoid) for the final model only
        clf = CalibratedClassifierCV(svm, cv=5, method="sigmoid") if calibrate else svm
    else:
        raise ValueError(model)
    return Pipeline([("tfidf", vec), ("clf", clf)])


def tune(model, train, val):
    """Exhaustive grid search scored on the validation split. Returns (best_params, results_df)."""
    keys = list(GRID)
    rows = []
    for combo in itertools.product(*(GRID[k] for k in keys)):
        params = dict(zip(keys, combo))
        pipe = build_pipeline(model, **params)
        pipe.fit(train["headline"], train["is_sarcastic"])
        f1 = f1_score(val["is_sarcastic"], pipe.predict(val["headline"]), average="macro")
        rows.append((params, f1))
    best_params, _ = max(rows, key=lambda r: r[1])
    res = pd.DataFrame([{**p, "ngram_range": str(p["ngram_range"]), "val_f1_macro": f} for p, f in rows])
    return best_params, res.sort_values("val_f1_macro", ascending=False).reset_index(drop=True)


def main():
    train, val, test = load_splits()
    config.PREDS_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}

    for model in ("logreg", "svm"):
        t0 = time.time()
        best, grid_res = tune(model, train, val)
        grid_res.to_csv(config.RESULTS_DIR / f"baseline_{model}_grid.csv", index=False)

        final = build_pipeline(model, **best, calibrate=True)
        final.fit(train["headline"], train["is_sarcastic"])
        val_f1 = f1_score(val["is_sarcastic"], final.predict(val["headline"]), average="macro")

        prob = final.predict_proba(test["headline"])[:, 1]
        pred = (prob >= 0.5).astype(int)
        pd.DataFrame({"y_true": test["is_sarcastic"], "y_pred": pred, "prob_sarcastic": prob}).to_csv(
            config.PREDS_DIR / f"baseline_{model}.csv", index=False
        )
        joblib.dump(final, config.MODELS_DIR / f"baseline_{model}.joblib")

        test_f1 = f1_score(test["is_sarcastic"], pred, average="macro")
        summary[model] = {"best_params": {**best, "ngram_range": list(best["ngram_range"])},
                          "val_f1_macro": float(val_f1), "test_f1_macro": float(test_f1)}
        print(f"[{model}] best={best} | val F1={val_f1:.4f} | test F1={test_f1:.4f} | {time.time()-t0:.0f}s")

    # the "baseline of record" = better one on the VALIDATION set (never chosen on test)
    best_name = max(("logreg", "svm"), key=lambda m: summary[m]["val_f1_macro"])
    summary["best_by_val"] = f"baseline_{best_name}"
    (config.RESULTS_DIR / "baseline_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Best baseline by validation macro F1: {best_name}")


if __name__ == "__main__":
    main()
