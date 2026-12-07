"""Shared multi-label metrics and validation threshold selection."""
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, hamming_loss, precision_recall_fscore_support,
    precision_score, recall_score,
)


def compute_metrics(y_true, probabilities, threshold=0.5):
    """Calculate metrics from probabilities, not logits."""
    y_pred = (np.asarray(probabilities) >= threshold).astype(int)
    return {
        'macro_f1': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'micro_f1': float(f1_score(y_true, y_pred, average='micro', zero_division=0)),
        'macro_precision': float(precision_score(y_true, y_pred, average='macro', zero_division=0)),
        'macro_recall': float(recall_score(y_true, y_pred, average='macro', zero_division=0)),
        'subset_accuracy': float(accuracy_score(y_true, y_pred)),
        'hamming_loss': float(hamming_loss(y_true, y_pred)),
    }


def compute_per_label_metrics(y_true, probabilities, mapping, threshold=0.5):
    """Report precision, recall, F1 and support in mapping order."""
    y_pred = (np.asarray(probabilities) >= threshold).astype(int)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0,
    )
    return [
        {'label': name, 'precision': float(precision[i]), 'recall': float(recall[i]),
         'f1': float(f1[i]), 'support': int(support[i])}
        for name, i in sorted(mapping.items(), key=lambda pair: pair[1])
    ]


def select_threshold(y_true, probabilities, candidates=None):
    """Select a global threshold on validation only."""
    if candidates is None:
        candidates = np.linspace(0.1, 0.9, 17)
    return float(max(candidates, key=lambda t: (
        compute_metrics(y_true, probabilities, t)['macro_f1'], -abs(t - 0.5),
    )))
