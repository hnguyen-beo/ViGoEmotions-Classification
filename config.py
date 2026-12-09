"""Shared configuration for ViGoEmotions experiments E1, E2 and E3."""
from pathlib import Path

import torch

# Project paths
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed"
LABEL_MAPPING = DATA_DIR / "label_mapping.json"
ARTIFACTS_DIR = ROOT / "artifacts"
SPLITS = ("train", "validation", "test")

# Dataset and model
DATASET = "uitnlp/vigoemotions"
BACKBONE = "uitnlp/visobert"
NUM_LABELS = 28
MAX_LENGTH = 128
DROPOUT = 0.2

# Shared training configuration
CONFIG = {
    "seed": 42,
    "batch_size": 16,
    "epochs": 30,
    "lr": 1e-5,
    "weight_decay": 0.01,
    "patience": 2,
    "monitor_threshold": 0.5,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}
