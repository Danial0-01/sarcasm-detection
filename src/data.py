"""Load, clean and split the News Headlines Dataset for Sarcasm Detection.

Usage:  python -m src.data [--path data/Sarcasm_Headlines_Dataset_v2.json]
Creates data/splits/{train,val,test}.csv (stratified 70/10/20).
"""
import argparse
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


def load_raw(path: Path) -> pd.DataFrame:
    """Read the JSON-lines file (v2). Falls back to a regular JSON array."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download Sarcasm_Headlines_Dataset_v2.json from Kaggle "
            "(rmisra/news-headlines-dataset-for-sarcasm-detection) and place it in data/."
        )
    try:
        df = pd.read_json(path, lines=True)
    except ValueError:
        df = pd.read_json(path)
    return df[["headline", "is_sarcastic"]]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise whitespace, drop empty rows, duplicates and label-conflicting headlines."""
    df = df.copy()
    df["headline"] = df["headline"].astype(str).map(lambda s: re.sub(r"\s+", " ", s).strip())
    df = df[df["headline"].str.len() > 0]
    # headlines that appear with both labels are ambiguous -> remove entirely
    nunique = df.groupby("headline")["is_sarcastic"].transform("nunique")
    df = df[nunique == 1]
    df = df.drop_duplicates(subset="headline").reset_index(drop=True)
    df["is_sarcastic"] = df["is_sarcastic"].astype(int)
    return df


def make_splits(df: pd.DataFrame, seed: int = config.SPLIT_SEED):
    """Stratified train / val / test split (70/10/20 by default)."""
    train_val, test = train_test_split(
        df, test_size=config.TEST_SIZE, stratify=df["is_sarcastic"], random_state=seed
    )
    val_frac = config.VAL_SIZE / (1 - config.TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=val_frac, stratify=train_val["is_sarcastic"], random_state=seed
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def save_splits(train, val, test):
    config.SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_csv(config.SPLIT_DIR / f"{name}.csv", index=False)


def load_splits():
    """Return (train, val, test) DataFrames from data/splits/."""
    out = []
    for name in ("train", "val", "test"):
        f = config.SPLIT_DIR / f"{name}.csv"
        if not f.exists():
            raise FileNotFoundError(f"{f} missing - run `python -m src.data` first.")
        out.append(pd.read_csv(f))
    return tuple(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=str(config.RAW_FILE))
    args = ap.parse_args()

    raw = load_raw(args.path)
    df = clean(raw)
    print(f"raw rows: {len(raw):,} | after cleaning: {len(df):,}")
    train, val, test = make_splits(df)
    save_splits(train, val, test)
    for name, part in (("train", train), ("val", val), ("test", test)):
        print(f"{name:5s}: {len(part):6,} rows | sarcastic share = {part['is_sarcastic'].mean():.3f}")
    print(f"headline length (words), mean = {df['headline'].str.split().str.len().mean():.1f}")


if __name__ == "__main__":
    main()
