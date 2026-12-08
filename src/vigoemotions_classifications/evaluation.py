"""Shared multi-label metrics and validation threshold selection."""
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, hamming_loss, precision_recall_fscore_support,
    precision_score, recall_score,
)

from .preprocessing import validate_mapping

DEFAULT_THRESHOLD_CANDIDATES = tuple(float(t) for t in np.linspace(0.1, 0.9, 17))


def _validate_arrays(y_true, probabilities):
    """Check the shared (samples, labels) contract before calculating metrics."""
    y_true, probabilities = np.asarray(y_true), np.asarray(probabilities)
    if (y_true.ndim != 2 or probabilities.shape != y_true.shape
            or not all(y_true.shape)):
        raise ValueError('Targets and probabilities must have the same nonempty 2D shape')
    if y_true.dtype.kind not in 'biuf' or not np.isin(y_true, (0, 1)).all():
        raise ValueError('Targets must contain only binary multi-hot values')
    if (probabilities.dtype.kind not in 'biuf'
            or not np.isfinite(probabilities).all()
            or ((probabilities < 0) | (probabilities > 1)).any()):
        raise ValueError('Probabilities must be finite numbers between zero and one')
    return y_true, probabilities


def _predict(probabilities, threshold):
    """Accept a global threshold or one threshold per label."""
    threshold = np.asarray(threshold)
    if (threshold.shape not in ((), (probabilities.shape[1],))
            or threshold.dtype.kind not in 'biuf'
            or not np.isfinite(threshold).all()
            or ((threshold < 0) | (threshold > 1)).any()):
        raise ValueError('Threshold must be in [0, 1], scalar or one value per label')
    return (probabilities >= threshold).astype(int)


def compute_metrics(y_true, probabilities, threshold=0.5):
    """Calculate metrics from probabilities, not logits."""
    y_true, probabilities = _validate_arrays(y_true, probabilities)
    y_pred = _predict(probabilities, threshold)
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
    y_true, probabilities = _validate_arrays(y_true, probabilities)
    validate_mapping(mapping, num_labels=y_true.shape[1])
    y_pred = _predict(probabilities, threshold)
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
    y_true, probabilities = _validate_arrays(y_true, probabilities)
    if candidates is None:
        candidates = DEFAULT_THRESHOLD_CANDIDATES
    candidates = np.asarray(candidates)
    if (candidates.ndim != 1 or not candidates.size or candidates.dtype.kind not in 'biuf'
            or not np.isfinite(candidates).all()
            or ((candidates < 0) | (candidates > 1)).any()):
        raise ValueError('Candidates must be a nonempty 1D list of thresholds in [0, 1]')
    return float(max(candidates, key=lambda t: (
        compute_metrics(y_true, probabilities, t)['macro_f1'], -abs(t - 0.5),
    )))
