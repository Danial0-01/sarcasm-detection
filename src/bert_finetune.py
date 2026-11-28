"""Fine-tune bert-base-uncased for sarcasm detection (Hugging Face Trainer).

Runs one training per seed; the checkpoint with the best validation macro F1 is used
for the single test-set evaluation. Needs a GPU for reasonable speed (Colab T4 is fine).

Usage:
    python -m src.bert_finetune                       # all 5 seeds
    python -m src.bert_finetune --seeds 42 --save_model
"""
import argparse
import gc
import inspect
import math
import shutil

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments, set_seed)

from src import config
from src.data import load_splits


class HeadlineDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.enc = tokenizer(list(texts), truncation=True, max_length=max_len)
        self.labels = [int(x) for x in labels]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"f1_macro": f1_score(labels, preds, average="macro"), "accuracy": accuracy_score(labels, preds)}


def make_args(out_dir, a, seed, n_train):
    """Build TrainingArguments, adapting to the installed transformers version.

    Argument names changed across releases (evaluation_strategy -> eval_strategy,
    warmup_ratio removed in v5), so we inspect the signature instead of guessing.
    """
    accepted = set(inspect.signature(TrainingArguments.__init__).parameters)
    steps_per_epoch = math.ceil(n_train / a.batch_size)
    warmup_steps = int(0.1 * steps_per_epoch * a.epochs)  # 10% linear warmup

    kwargs = dict(
        output_dir=str(out_dir),
        num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=128,
        learning_rate=a.lr,
        weight_decay=0.01,
        warmup_steps=warmup_steps,
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=1,
        logging_steps=100,
        seed=seed,
        data_seed=seed,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )
    kwargs["eval_strategy" if "eval_strategy" in accepted else "evaluation_strategy"] = "epoch"
    dropped = [k for k in kwargs if k not in accepted]
    if dropped:
        print(f"[warn] TrainingArguments does not accept {dropped}; skipping them")
    return TrainingArguments(**{k: v for k, v in kwargs.items() if k in accepted})


def run_seed(seed, a, train, val, test):
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(a.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model_name, num_labels=2, id2label=config.LABEL_NAMES,
        label2id={v: k for k, v in config.LABEL_NAMES.items()},
    )
    ds = {n: HeadlineDataset(d["headline"], d["is_sarcastic"], tok, a.max_len)
          for n, d in (("train", train), ("val", val), ("test", test))}

    ckpt_dir = config.MODELS_DIR / f"_ckpt_seed{seed}"
    trainer = Trainer(model=model, args=make_args(ckpt_dir, a, seed, len(train)), train_dataset=ds["train"],
                      eval_dataset=ds["val"], data_collator=DataCollatorWithPadding(tok),
                      compute_metrics=compute_metrics)
    trainer.train()

    val_f1 = trainer.evaluate(ds["val"])["eval_f1_macro"]
    out = trainer.predict(ds["test"])
    prob = torch.softmax(torch.tensor(out.predictions), dim=-1)[:, 1].numpy()
    pred = (prob >= 0.5).astype(int)
    test_f1 = f1_score(test["is_sarcastic"], pred, average="macro")

    config.PREDS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"y_true": test["is_sarcastic"], "y_pred": pred, "prob_sarcastic": prob}).to_csv(
        config.PREDS_DIR / f"bert_seed{seed}.csv", index=False)
    print(f"[seed {seed}] val macro-F1 = {val_f1:.4f} | test macro-F1 = {test_f1:.4f}")

    if a.save_model:
        save_dir = config.MODELS_DIR / f"bert_seed{seed}"
        trainer.save_model(str(save_dir))
        tok.save_pretrained(str(save_dir))
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default=config.BERT_NAME)
    ap.add_argument("--seeds", type=int, nargs="+", default=config.MODEL_SEEDS)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=64)
    ap.add_argument("--save_model", action="store_true", help="save final weights (~440MB per seed)")
    a = ap.parse_args()

    train, val, test = load_splits()
    print(f"device: {'cuda' if torch.cuda.is_available() else 'CPU (slow!)'} | seeds: {a.seeds}")
    for s in a.seeds:
        run_seed(s, a, train, val, test)


if __name__ == "__main__":
    main()
