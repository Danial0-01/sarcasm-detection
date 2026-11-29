"""Classify new headlines with a trained model (no retraining).

Used by the notebook's "Try it" cell and from the command line:
    python -m src.predict "Oh great, another 2-hour train delay!" --model baseline_svm
"""
import argparse
from functools import lru_cache

from src import config

MAX_CHARS = 500
MODELS = ("bert_seed42", "baseline_svm", "baseline_logreg")


@lru_cache(maxsize=4)
def _load(model: str):
    """Load a model once and cache it."""
    if model.startswith("baseline"):
        import joblib
        f = config.MODELS_DIR / f"{model}.joblib"
        if not f.exists():
            raise FileNotFoundError(f"{f} not found. Run the Method 1 section first.")
        return "sk", joblib.load(f)

    local = config.MODELS_DIR / model
    source = str(local) if local.exists() else config.HF_HUB_MODEL
    if source is None:
        raise FileNotFoundError(
            f"BERT weights not found at {local}. Either train seed 42 with "
            "`python -m src.bert_finetune --seeds 42 --save_model` (about 15 min on a GPU), "
            "set HF_HUB_MODEL in src/config.py, or choose a baseline model."
        )
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(source)
    net = AutoModelForSequenceClassification.from_pretrained(source).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return "bert", (tok, net.to(device), device)


def predict(headline: str, model: str = "bert_seed42"):
    """Return (label, confidence of the predicted class)."""
    kind, obj = _load(model)
    if kind == "sk":
        p1 = float(obj.predict_proba([headline])[0, 1])
    else:
        import torch
        tok, net, device = obj
        enc = tok(headline, return_tensors="pt", truncation=True, max_length=64).to(device)
        with torch.no_grad():
            p1 = float(torch.softmax(net(**enc).logits, dim=-1)[0, 1])
    label = int(p1 >= 0.5)
    return label, (p1 if label == 1 else 1 - p1)


def predict_headline(text, model: str = "bert_seed42") -> str:
    """User-facing wrapper: validates the input and returns a readable message."""
    if not isinstance(text, str) or not text.strip():
        return "Please type a headline first: the input is empty."
    text = " ".join(text.split())
    if not any(ch.isalnum() for ch in text):
        return "That input has no words in it. Please enter a headline made of words."
    note = ""
    if len(text) > MAX_CHARS:
        text, note = text[:MAX_CHARS], f"\n(Input was longer than {MAX_CHARS} characters and was shortened.)"
    if len(text.split()) < 3:
        note += "\n(Very short input: the model was trained on full headlines, so treat this with caution.)"
    try:
        label, conf = predict(text, model)
    except (FileNotFoundError, ImportError) as e:
        return f"Model not available: {e}"
    return f"{config.LABEL_NAMES[label]} (Class {label}, Confidence: {conf:.2f})  [model: {model}]{note}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("headline")
    ap.add_argument("--model", default="baseline_svm", choices=MODELS)
    a = ap.parse_args()
    print(predict_headline(a.headline, a.model))


if __name__ == "__main__":
    main()
