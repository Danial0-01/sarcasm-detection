<div align="center">

# 🎭 Sarcasm Detection in News Headlines

### TF-IDF Baselines vs. Fine-Tuned BERT

*Can a bidirectional transformer spot sarcasm better than bag-of-words, when all it has is a single headline?*

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/🤗_Transformers-FFD21E?logoColor=black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Task](https://img.shields.io/badge/Task-Sarcasm_Detection-8A2BE2)
![Colab](https://img.shields.io/badge/Runs_on-Google_Colab-F9AB00?logo=googlecolab&logoColor=white)

[Overview](#-overview) •
[Research Question](#-research-question) •
[Dataset](#-dataset) •
[Methods](#-methods) •
[Quick Start](#-quick-start) •
[Results](#-results) •
[References](#-references)

</div>

---

## 📖 Overview

Traditional sentiment analysis models struggle with **implicit polarity shifts, irony, and sarcasm**, where the surface-level words contradict the intended meaning.

This project studies sarcasm detection in **short, context-poor text**: news headlines. A headline has no conversational history, no emojis, and no user metadata, so a model must rely purely on **linguistic structure, subtle contrast, and bidirectional semantics**.

Better sarcasm detection helps downstream tasks such as content moderation, sentiment scoring, and media analysis.

### 🎯 What it does

| | |
|---|---|
| **Input** | A single news headline (string) |
| **Output** | Binary label (`1` = Sarcastic, `0` = Non-Sarcastic) + confidence score |

```text
Input : "Oh great, another 2-hour train delay on a Monday morning, best start to the week!"
Output: Sarcastic (Class 1, Confidence: 0.94)  [illustrative format]
```

---

## 🔬 Research Question

> **Does fine-tuning a bidirectional pre-trained transformer (`bert-base-uncased`) yield a statistically significant improvement in macro F1-score over TF-IDF n-gram baselines when detecting sarcasm in short, formal news headlines that lack external conversational metadata?**

---

## 📰 Dataset

**[News Headlines Dataset for Sarcasm Detection](https://www.kaggle.com/datasets/rmisra/news-headlines-dataset-for-sarcasm-detection)** (Misra & Arora): ~28,619 labeled headlines from 🧅 *The Onion* (sarcastic) and 📰 *HuffPost* (real news).

| Class | Source | Records | Share |
|:---|:---|---:|---:|
| 😏 Sarcastic | The Onion | 13,635 | ~47.6% |
| 😐 Non-sarcastic | HuffPost | 14,984 | ~52.4% |

**Why headlines?** Earlier work relied on Twitter and hashtag supervision (`#sarcasm`), which brings label noise and ungrammatical text. Professionally written headlines give cleaner labels and fewer spelling artifacts.

> 📥 The file `Sarcasm_Headlines_Dataset_v2.json` lives in `data/` (credit: Misra & Arora; check the Kaggle page for the licence). Preprocessing normalises whitespace and removes empty, duplicate, and label-conflicting headlines, so final counts may be marginally lower than above.

---

## 🧪 Methods

| | 🧮 Baseline | 🤖 Advanced |
|:---|:---|:---|
| **Approach** | Traditional ML | Fine-tuned transformer |
| **Features** | TF-IDF word n-grams (1–3), sublinear tf, optional punctuation tokens | WordPiece tokens, contextual embeddings |
| **Model** | Logistic Regression / Linear SVM (calibrated) | `bert-base-uncased` + classification head |
| **Tuning** | Grid search on **validation** set | lr 2e-5, batch 32, 3 epochs, max length 64; best epoch by validation macro F1 |
| **Seeds** | Deterministic | 5 random seeds |
| **Stack** | scikit-learn | PyTorch + Hugging Face Transformers |

```mermaid
flowchart LR
    A[Raw JSON] --> B[Clean + stratified<br/>70 / 10 / 20 split]
    B --> C[TF-IDF + LogReg / SVM]
    B --> D[BERT fine-tuning<br/>5 seeds]
    C --> E[Test predictions]
    D --> E
    E --> F[Metrics +<br/>confusion matrices]
    E --> G[Significance tests]
    E --> H[Error analysis]
```

---

## 📏 Evaluation Protocol

- ✅ **Same split for every model**: one fixed stratified 70 / 10 / 20 train/val/test split; test set used once for final reporting
- ✅ **Primary metric: macro F1**, plus accuracy, macro precision/recall, F1 of the sarcastic class, and confusion matrices
- ✅ **Multiple seeds** for BERT to capture training variance
- ✅ **Three significance tests** (`src/significance.py`):

| Test | What it captures |
|:---|:---|
| **McNemar's exact test** (per seed) | Whether paired test predictions differ significantly |
| **Paired bootstrap 95% CI** of macro-F1 difference | Test-set sampling noise |
| **One-sample t-test** of BERT seed scores vs. baseline | Training-seed variance |

- 🔍 **Error analysis**: headlines where BERT is right and the baseline wrong, and the reverse

---

## 🗂️ Repository Structure

```text
sarcasm-detection/
├── README.md
├── requirements.txt
├── data/                    # dataset file (splits are generated at run time)
├── src/
│   ├── config.py            # paths, seeds
│   ├── data.py              # load, clean, stratified split
│   ├── baseline.py          # TF-IDF + LogReg / SVM, grid search
│   ├── bert_finetune.py     # BERT fine-tuning (multi-seed)
│   ├── evaluate.py          # metrics + confusion matrices
│   ├── significance.py      # McNemar, bootstrap CI, t-test
│   ├── error_analysis.py    # model disagreement analysis
│   └── predict.py           # single-headline inference
├── notebooks/
│   └── sarcasm_detection.ipynb  # MAIN NOTEBOOK: setup, data, methods, results, Try it
├── scripts/
│   └── run_all.sh           # full pipeline
└── results/                 # metrics, plots, predictions
```

---

## 🚀 Quick Start

### 1. Install

```bash
git clone https://github.com/Danial0-01/sarcasm-detection.git
cd sarcasm-detection
pip install -r requirements.txt
```

### 2. Run the pipeline

```bash
python -m src.data               # clean + split
python -m src.baseline           # TF-IDF baselines (CPU, a few minutes)
python -m src.bert_finetune      # BERT, 5 seeds (GPU recommended)
python -m src.evaluate           # metrics + confusion matrices
python -m src.significance       # statistical tests
python -m src.error_analysis     # where do the models disagree?
```

Or run everything at once: `bash scripts/run_all.sh`

### 3. Classify a headline

```bash
python -m src.predict "Area man thrilled to be stuck in traffic again" --model baseline_logreg
# Sarcastic (Class 1, Confidence: 0.xx)
```

> 💡 To use BERT in `predict.py`, train with `--save_model` and pass `--model bert_seed42`.

### ☁️ No GPU? Use Colab

Open `notebooks/sarcasm_detection.ipynb` in Google Colab, select a **T4 GPU**, and use *Runtime → Run all*. Set `RETRAIN = True` in Section 4 to retrain BERT (about 15 minutes per seed); otherwise saved predictions in `results/` are reused. The *Try it* section classifies any headline without retraining.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Danial0-01/sarcasm-detection/blob/main/notebooks/sarcasm_detection.ipynb)

---

## 📊 Results

Test set: 5,701 headlines (same split for every model). Full outputs are in `results/` (`metrics_summary.csv`, `significance_summary.json`, `error_analysis/`).

| Model | Macro F1 | Accuracy |
|:---|:---:|:---:|
| TF-IDF + Logistic Regression | 0.8724 | 0.8727 |
| TF-IDF + Linear SVM (best baseline, chosen on dev set) | 0.8756 | 0.8760 |
| **BERT** (mean ± std, 5 seeds) | **0.9277 ± 0.0016** | **0.9279 ± 0.0016** |

**Significance:** BERT − SVM macro-F1 difference = **+0.052** (paired-bootstrap 95% CI [0.044, 0.061]); McNemar's exact test p < 10⁻²⁷ for every seed. On this dataset and split, fine-tuned BERT is significantly better than the TF-IDF baselines.

**Note:** the models learn from the *outlet* (The Onion vs. HuffPost), not human sarcasm judgements, and they can misclassify informal or out-of-domain text. See the Limitations section and the report.

---

## ⚠️ Limitations

- **Source bias:** labels reflect the publication (The Onion vs. HuffPost), so models may partly learn *writing style* rather than sarcasm itself
- **Domain:** formal headlines only; findings may not transfer to social-media text
- **Seeds:** baselines are deterministic, so seed variance is measured for BERT only

---

## 📚 References

1. Misra, R., & Arora, P. (2023). *Sarcasm Detection using News Headlines Dataset.* **AI Open**.
2. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* **NAACL**.

---

<div align="center">

⭐ If you find this project useful, consider giving it a star!

</div>
