"""Paper training schedule and fixed-threshold evaluation, isolated from old E1."""
import importlib.metadata
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from transformers import get_scheduler

from ..evaluation import compute_metrics, compute_per_label_metrics
from .preprocessing import ROOT, sha256_file, verify_data, write_json


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_pos_weight(labels):
    """Use only train labels: (N - n_i) / n_i, with the author's float64 dtype."""
    labels = torch.as_tensor(labels, dtype=torch.float64)
    if labels.ndim != 2 or not len(labels) or not torch.isin(labels, torch.tensor([0., 1.])).all():
        raise ValueError('Expected nonempty binary training labels')
    counts = labels.sum(dim=0)
    if (counts == 0).any():
        raise ValueError('A training label has no positives; pos_weight would be infinite')
    return (len(labels) - counts) / counts


def paper_metrics(targets, probabilities, threshold=0.5):
    metrics = compute_metrics(targets, probabilities, threshold)
    predictions = (probabilities >= threshold).astype(int)
    metrics['weighted_f1'] = float(f1_score(targets, predictions, average='weighted', zero_division=0))
    metrics['average_label_accuracy'] = float((predictions == targets).mean())
    return metrics


def run_epoch(model, loader, criterion, device, *, optimizer=None, scheduler=None,
              max_grad_norm=1.0, max_batches=None):
    training = optimizer is not None
    if training and scheduler is None:
        raise ValueError('Training requires the paper learning-rate scheduler')
    model.train(training)
    losses, targets, probabilities, ids = [], [], [], []
    with torch.set_grad_enabled(training):
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            labels = batch['labels'].to(device)
            if training:
                optimizer.zero_grad()
            logits = model(input_ids=batch['input_ids'].to(device),
                           attention_mask=batch['attention_mask'].to(device))
            if logits.shape != labels.shape:
                raise ValueError('Model logits and multi-hot labels have different shapes')
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite loss')
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
                optimizer.step()
                scheduler.step()
            losses.append(loss.item())
            targets.append(labels.detach().cpu().numpy())
            probabilities.append(logits.detach().sigmoid().cpu().numpy())
            ids.extend(batch['id'])
    if not losses:
        raise ValueError('Empty loader')
    # The reference notebook averages losses per batch, including the last batch.
    return float(np.mean(losses)), np.vstack(targets), np.vstack(probabilities), ids


def save_evaluation(out, split, loss, targets, probabilities, ids, mapping, best_epoch):
    """The threshold is fixed at 0.5 for validation and test; no test tuning."""
    metrics = {'split': split, 'best_epoch': best_epoch, 'threshold': 0.5,
               'loss': loss, **paper_metrics(targets, probabilities)}
    if split == 'validation':
        metrics['val_loss'] = loss
    write_json(out / f'{split}_metrics.json', metrics)
    write_json(out / f'per_label_{split}_metrics.json',
               compute_per_label_metrics(targets, probabilities, mapping, threshold=0.5))
    with (out / f'{split}_predictions.jsonl').open('x', encoding='utf-8') as file:
        for sample_id, target, prob in zip(ids, targets, probabilities):
            row = {'id': sample_id, 'split': split, 'labels': target.astype(int).tolist(),
                   'probabilities': prob.tolist(), 'predictions': (prob >= .5).astype(int).tolist()}
            file.write(json.dumps(row, ensure_ascii=False) + '\n')
    return metrics


def record_environment(out):
    packages = sorted(f'{dist.metadata["Name"]}=={dist.version}' for dist in importlib.metadata.distributions())
    (out / 'environment.txt').write_text('\n'.join(packages) + '\n', encoding='utf-8')
    for arguments, filename in [(['rev-parse', 'HEAD'], 'git_commit.txt'),
                                (['status', '--short'], 'git_status.txt')]:
        result = subprocess.run(['git', *arguments], cwd=ROOT, text=True, capture_output=True)
        (out / filename).write_text(result.stdout if result.returncode == 0 else 'Git metadata unavailable\n', encoding='utf-8')
    files = list((ROOT / 'src' / 'vigoemotions_classifications' / 'paper_s1').glob('*.py'))
    files += list((ROOT / 'scripts').glob('*paper_s1.py'))
    files += [ROOT / 'src/vigoemotions_classifications/evaluation.py',
              ROOT / 'src/vigoemotions_classifications/preprocessing.py',
              ROOT / 'configs/e1_paper_s1.json', ROOT / 'requirements-paper-s1.txt']
    write_json(out / 'code_sha256.json', {str(p.relative_to(ROOT)): sha256_file(p) for p in files})


def fit(model, train_loader, val_loader, config, output_dir, mapping, *, data_manifest=None):
    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Choose a new/empty run directory: {out}')
    if config['threshold'] != 0.5 or config['epochs'] < 1 or config['warmup_epochs'] != 1:
        raise ValueError('Paper protocol: threshold=0.5, one warmup epoch, positive epoch count')
    device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
    model.to(device)
    pos_weight = make_pos_weight(train_loader.dataset.labels).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    scheduler = get_scheduler('linear', optimizer=optimizer,
                              num_warmup_steps=len(train_loader),
                              num_training_steps=len(train_loader) * config['epochs'])
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'config.json', {**config, 'device': str(device),
               'loss': 'BCEWithLogitsLoss(pos_weight=(N-n_i)/n_i)',
               'selection': 'validation_macro_f1', 'early_stopping': False,
               'tokenizer_use_fast': False, 'pooling': 'pooler_output',
               'labels_dtype': 'float64', 'optimizer': 'AdamW', 'scheduler': 'linear'})
    write_json(out / 'pos_weight.json', {'computed_on': 'train', 'values': pos_weight.cpu().tolist()})
    write_json(out / 'label_mapping.json', mapping)
    write_json(out / 'thresholds.json', {'threshold': .5, 'strategy': 'fixed_author_protocol', 'tuned': False})
    if data_manifest is not None:
        write_json(out / 'data_manifest.json', data_manifest)
    record_environment(out)
    best, best_epoch, history = -1., None, []
    start = time.monotonic()
    for epoch in range(1, config['epochs'] + 1):
        starting_lr = optimizer.param_groups[0]['lr']
        train_loss, train_y, train_p, _ = run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer,
            scheduler=scheduler, max_grad_norm=config['max_grad_norm'],
        )
        val_loss, val_y, val_p, _ = run_epoch(model, val_loader, criterion, device)
        metrics = paper_metrics(val_y, val_p)
        row = {'epoch': epoch, 'lr_start': starting_lr, 'lr_end': optimizer.param_groups[0]['lr'],
               'train_loss': train_loss, 'train_macro_f1': paper_metrics(train_y, train_p)['macro_f1'],
               'val_loss': val_loss, **metrics}
        history.append(row)
        write_json(out / 'history.json', history)
        print(f"Epoch {epoch}/{config['epochs']}: train={train_loss:.4f} val={val_loss:.4f} "
              f"macro_f1={metrics['macro_f1']:.4f} weighted_f1={metrics['weighted_f1']:.4f}", flush=True)
        if metrics['macro_f1'] > best:
            best, best_epoch = metrics['macro_f1'], epoch
            torch.save(model.state_dict(), out / 'best_model.pt')
    model.load_state_dict(torch.load(out / 'best_model.pt', map_location=device, weights_only=True))
    loss, targets, probabilities, ids = run_epoch(model, val_loader, criterion, device)
    metrics = save_evaluation(out, 'validation', loss, targets, probabilities, ids, mapping, best_epoch)
    write_json(out / 'runtime.json', {'seconds': time.monotonic() - start, 'device': str(device),
               'torch': torch.__version__, 'cuda_available': torch.cuda.is_available(),
               'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None})
    return metrics


def evaluate_saved(run_dir, data_dir, *, device='cpu', output_dir=None, local_files_only=False):
    """Evaluate test with the selected checkpoint and saved protocol, without retraining."""
    from .dataset import build_loaders
    from .model import PaperScenario1Model

    run = Path(run_dir)
    config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    manifest = verify_data(data_dir)
    original = json.loads((run / 'data_manifest.json').read_text(encoding='utf-8'))
    if manifest != original:
        raise ValueError('Evaluation data differs from the training data manifest')
    mapping = json.loads((run / 'label_mapping.json').read_text(encoding='utf-8'))
    current_mapping = json.loads((Path(data_dir) / 'label_mapping.json').read_text(encoding='utf-8'))
    if mapping != current_mapping or config['threshold'] != .5:
        raise ValueError('Evaluation mapping/protocol differs from the selected run')
    out = Path(output_dir) if output_dir else run / 'test_evaluation'
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Choose a new/empty test output directory: {out}')
    loaders = build_loaders(data_dir, config, splits=('test',), local_files_only=local_files_only)
    model = PaperScenario1Model(config, local_files_only=local_files_only).to(device)
    model.load_state_dict(torch.load(run / 'best_model.pt', map_location=device, weights_only=True))
    weights = json.loads((run / 'pos_weight.json').read_text(encoding='utf-8'))['values']
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weights, dtype=torch.float64, device=device))
    selected = json.loads((run / 'validation_metrics.json').read_text(encoding='utf-8'))
    loss, y, p, ids = run_epoch(model, loaders['test'], criterion, device)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'checkpoint.json', {'path': str((run / 'best_model.pt').resolve()),
               'sha256': sha256_file(run / 'best_model.pt'), 'threshold': .5,
               'selected_on': 'validation', 'test_data_sha256': manifest['files_sha256']['test.jsonl']})
    return save_evaluation(out, 'test', loss, y, p, ids, mapping, selected['best_epoch'])
