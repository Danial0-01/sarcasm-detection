"""Classify a single headline.

Usage:
    python -m src.predict "Oh great, another 2-hour train delay on a Monday morning!" --model baseline_logreg
    python -m src.predict "..." --model bert_seed42        # needs --save_model during training
"""
import argparse

from src import config


def predict(headline: str, model: str = "baseline_logreg"):
    """Return (label, confidence_of_predicted_class)."""
    if model.startswith("baseline"):
        import joblib
        pipe = joblib.load(config.MODELS_DIR / f"{model}.joblib")
        p1 = float(pipe.predict_proba([headline])[0, 1])
    else:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        path = config.MODELS_DIR / model
        tok = AutoTokenizer.from_pretrained(path)
        net = AutoModelForSequenceClassification.from_pretrained(path).eval()
        with torch.no_grad():
            logits = net(**tok(headline, return_tensors="pt", truncation=True, max_length=64)).logits
        p1 = float(torch.softmax(logits, dim=-1)[0, 1])
    label = int(p1 >= 0.5)
    return label, (p1 if label == 1 else 1 - p1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("headline")
    ap.add_argument("--model", default="baseline_logreg")
    a = ap.parse_args()
    label, conf = predict(a.headline, a.model)
    print(f"{config.LABEL_NAMES[label]} (Class {label}, Confidence: {conf:.2f})")


if __name__ == "__main__":
    main()
