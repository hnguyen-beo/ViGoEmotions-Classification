"""Reusable training loop for models returning (batch, labels) logits."""
import json
import random
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .evaluation import (
    DEFAULT_THRESHOLD_CANDIDATES, compute_metrics, compute_per_label_metrics,
    select_threshold,
)
from .preprocessing import validate_mapping


def set_seed(seed=42):
    """Seed Python, NumPy and PyTorch before model initialization."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('seed must be an integer in [0, 2**32)')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_epoch(model, loader, device, optimizer=None, max_batches=None,
              criterion=None, input_keys=('input_ids', 'attention_mask')):
    """Train or evaluate one epoch and return loss, targets, scores and IDs."""
    training = optimizer is not None
    model.train(training)
    criterion = criterion if criterion is not None else nn.BCEWithLogitsLoss()
    if isinstance(criterion, nn.Module):
        criterion = criterion.to(device)
    total, count = 0.0, 0
    targets, probabilities, ids = [], [], []
    batches = loader if max_batches is None else islice(loader, max_batches)
    with torch.set_grad_enabled(training):
        for batch in batches:
            labels = batch['labels'].to(device)
            inputs = {key: batch[key].to(device) for key in input_keys}
            if training:
                optimizer.zero_grad()
            logits = model(**inputs)
            if logits.shape != labels.shape:
                raise ValueError(f'Logits {logits.shape} != labels {labels.shape}')
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite loss')
            if training:
                loss.backward()
                optimizer.step()
            total += loss.item() * len(labels)
            count += len(labels)
            targets.extend(labels.detach().cpu().numpy())
            probabilities.extend(logits.detach().sigmoid().cpu().numpy())
            ids.extend(batch['id'])
    if not count:
        raise ValueError('Empty loader')
    return total / count, np.asarray(targets), np.asarray(probabilities), ids


def smoke_test(model, loader, device, lr=2e-5, **kwargs):
    """Train two batches on a disposable model; rebuild model and loaders afterwards."""
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss, *_ = run_epoch(model, loader, device, optimizer, max_batches=2, **kwargs)
    return loss


def save_json(path, data):
    """Save readable UTF-8 JSON."""
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def fit(model, train_loader, val_loader, config, output_dir, *, mapping=None,
        criterion=None, input_keys=('input_ids', 'attention_mask')):
    """Select the best checkpoint and tune a global threshold on validation.

    Use a new or empty output directory for each run. Call set_seed before model
    initialization as well: reseeding here only controls the training phase.
    Returns metrics plus best_epoch, threshold, val_loss, checkpoint_path and
    output_dir; existing metric keys remain available at the top level.
    """
    out = Path(output_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f'Output directory must be new or empty: {out}')
    patience = config.get('patience', 3)
    if (type(config['epochs']) is not int or config['epochs'] < 1
            or type(patience) is not int or patience < 1):
        raise ValueError('epochs and patience must be positive integers')
    threshold = config.get('monitor_threshold', 0.5)
    if (not np.isscalar(threshold) or not isinstance(threshold, (int, float))
            or not np.isfinite(threshold) or not 0 <= threshold <= 1):
        raise ValueError('monitor_threshold must be a finite number in [0, 1]')
    if mapping is not None:
        validate_mapping(mapping)
    seed = config.get('seed', 42)
    set_seed(seed)
    for loader in (train_loader, val_loader):
        generator = getattr(loader, 'generator', None)
        if generator is not None:
            generator.manual_seed(seed)
    device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config['lr'], weight_decay=config.get('weight_decay', 0.01),
    )
    options = {'criterion': criterion, 'input_keys': input_keys}
    history, best, stale = [], -1.0, 0
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / 'config.json', {**config, 'device': str(device),
              'seed': seed, 'patience': patience, 'optimizer': 'AdamW',
              'weight_decay': optimizer.defaults['weight_decay'],
              'monitor_threshold': threshold, 'input_keys': list(input_keys),
              'loss': type(criterion).__name__ if criterion is not None else 'BCEWithLogitsLoss',
              'label_mapping': mapping})
    for epoch in range(1, config['epochs'] + 1):
        train_loss, *_ = run_epoch(model, train_loader, device, optimizer, **options)
        val_loss, y, p, _ = run_epoch(model, val_loader, device, **options)
        if mapping is not None:
            validate_mapping(mapping, num_labels=y.shape[1])
        metrics = compute_metrics(y, p, threshold)
        row = {'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss, **metrics}
        history.append(row)
        print(f"Epoch {epoch}: train={train_loss:.4f} val={val_loss:.4f} macro_f1={metrics['macro_f1']:.4f}")
        save_json(out / 'history.json', history)
        if metrics['macro_f1'] > best:
            best, stale, best_epoch = metrics['macro_f1'], 0, epoch
            best_scores = p.copy()
            torch.save(model.state_dict(), out / 'best_model.pt')
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(torch.load(out / 'best_model.pt', map_location=device, weights_only=True))
    val_loss, y, p, ids = run_epoch(model, val_loader, device, **options)
    np.testing.assert_allclose(p, best_scores, rtol=1e-4, atol=1e-5)
    chosen = select_threshold(y, p)
    metrics = compute_metrics(y, p, chosen)
    result = {'best_epoch': best_epoch, 'threshold': chosen, 'val_loss': val_loss, **metrics}
    save_json(out / 'validation_metrics.json', result)
    save_json(out / 'thresholds.json', {
        'threshold': chosen, 'strategy': 'global', 'selected_on': 'validation',
        'metric': 'macro_f1', 'candidates': list(DEFAULT_THRESHOLD_CANDIDATES),
        'tie_break': 'closest_to_0.5',
    })
    if mapping is not None:
        save_json(out / 'per_label_metrics.json', compute_per_label_metrics(y, p, mapping, chosen))
    with (out / 'validation_predictions.jsonl').open('w', encoding='utf-8') as file:
        for sample_id, target, prob in zip(ids, y, p):
            row = {'id': sample_id, 'split': 'validation', 'labels': target.astype(int).tolist(),
                   'probabilities': prob.tolist(), 'predictions': (prob >= chosen).astype(int).tolist()}
            file.write(json.dumps(row) + '\n')
    return {**result, 'checkpoint_path': str((out / 'best_model.pt').resolve()),
            'output_dir': str(out.resolve())}
