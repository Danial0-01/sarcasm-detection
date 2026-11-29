"""Central configuration: paths, seeds and label names."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_FILE = DATA_DIR / "Sarcasm_Headlines_Dataset_v2.json"
SPLIT_DIR = DATA_DIR / "splits"
RESULTS_DIR = ROOT / "results"
PREDS_DIR = RESULTS_DIR / "preds"
MODELS_DIR = ROOT / "models"

# One fixed split shared by every model (fair comparison).
SPLIT_SEED = 42
TEST_SIZE = 0.20
VAL_SIZE = 0.10  # fraction of the full data -> 70 / 10 / 20 split

# Seeds used for BERT initialisation / data order (baselines are deterministic).
MODEL_SEEDS = [13, 42, 87, 123, 2024]

LABEL_NAMES = {0: "Non-Sarcastic", 1: "Sarcastic"}
BERT_NAME = "bert-base-uncased"

# Optional: Hugging Face Hub id of an uploaded fine-tuned model (e.g. "your-user/sarcasm-bert").
# If models/bert_seed42 is missing, predict.py loads this instead, so no retraining is needed.
HF_HUB_MODEL = None
