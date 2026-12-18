"""Paper training schedule and fixed-threshold evaluation, isolated from old E1."""
import importlib.metadata
import json
import math
import os
import platform
import random
import shutil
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


def expected_reproducibility_settings():
    return {'deterministic_algorithms': True, 'deterministic_warn_only': False,
            'cudnn_deterministic': True, 'cudnn_benchmark': False,
            'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG', ':4096:8')}


def reproducibility_settings():
    """Record effective settings, rather than inferring them from a seed."""
    return {'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'deterministic_warn_only': torch.is_deterministic_algorithms_warn_only_enabled(),
            'cudnn_deterministic': torch.backends.cudnn.deterministic,
            'cudnn_benchmark': torch.backends.cudnn.benchmark,
            'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG')}


def set_seed(seed):
    workspace = os.environ.get('CUBLAS_WORKSPACE_CONFIG')
    if workspace is None:
        if torch.cuda.is_initialized():
            raise RuntimeError('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA initialization; '
                               'restart the process/kernel and run again.')
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    elif workspace not in (':4096:8', ':16:8'):
        raise ValueError('CUBLAS_WORKSPACE_CONFIG must be :4096:8 or :16:8 for deterministic training')
    torch.use_deterministic_algorithms(True, warn_only=False)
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
            if not torch.isfinite(logits).all():
                raise ValueError('Non-finite logits')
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
              ROOT / 'requirements-paper-s1.txt']
    files += list((ROOT / 'configs').glob('*paper_s1.json'))
    files += [ROOT / name for name in ('pyproject.toml', 'uv.lock', '.python-version')]
    write_json(out / 'code_sha256.json', {str(p.relative_to(ROOT)): sha256_file(p)
                                         for p in files if p.is_file()})
    write_json(out / 'environment.json', {'python': platform.python_version(),
               'platform': platform.platform(), 'torch': torch.__version__,
               'cuda_runtime': torch.version.cuda,
               'reproducibility': reproducibility_settings()})
    for name in ('pyproject.toml', 'uv.lock', '.python-version'):
        if (ROOT / name).is_file():
            shutil.copyfile(ROOT / name, out / name)


def _semantic_inputs(model, config, mapping):
    """Check the frozen buffer and all sources before creating a run directory."""
    from .label_embeddings import load_label_embeddings, tensor_sha256

    if model.label_mapping != mapping:
        raise ValueError('Semantic model mapping differs from training mapping')
    for key in ('backbone', 'model_revision', 'num_labels', 'max_length',
                'head_dropout', 'hidden_dropout_prob', 'attention_probs_dropout_prob'):
        if config[key] != model.model_config[key]:
            raise ValueError(f'Semantic model and training config differ: {key}')
    for key in ('projection_dim', 'initial_scale'):
        value = config.get(key)
        if value is not None and value != model.model_config[key]:
            raise ValueError(f'Semantic model and training config differ: {key}')
    paths = {'embeddings_path': model.embedding_artifact_path,
             'descriptions_path': model.embedding_descriptions_path,
             'sources_path': model.embedding_sources_path}
    if any(path is None for path in paths.values()):
        raise ValueError('Semantic training requires embedding, description CSV and source paths')
    artifact = load_label_embeddings(paths['embeddings_path'], mapping=mapping, config=config,
                                     descriptions_path=paths['descriptions_path'])
    metadata = artifact['metadata']
    if (metadata != model.embedding_metadata
            or sha256_file(paths['embeddings_path']) != model.embedding_artifact_sha256
            or sha256_file(paths['sources_path']) != metadata['sources_sha256']
            or config.get('descriptions_version', metadata['descriptions_version'])
            != metadata['descriptions_version']):
        raise ValueError('Semantic input provenance differs from model initialization')
    if (model.head.label_embeddings.requires_grad or model.head.label_embeddings.grad is not None
            or tensor_sha256(model.head.label_embeddings) != metadata['embeddings_sha256']):
        raise ValueError('Frozen label embedding buffer differs from its source')
    saved_paths = {'embeddings_path': 'label_embeddings.pt',
                   'descriptions_path': 'label_descriptions.csv',
                   'sources_path': 'label_description_sources.md'}
    provenance = {'artifact_sha256': model.embedding_artifact_sha256,
                  'metadata': metadata, 'source_paths': {k: str(p) for k, p in paths.items()},
                  'run_paths': saved_paths, 'encoder_loading_info': model.encoder_loading_info}
    return {**config, 'model_type': model.model_type,
            'projection_dim': model.head.projection_dim,
            'initial_scale': model.model_config['initial_scale'],
            'descriptions_version': metadata['descriptions_version'], **saved_paths}, paths, provenance


def _check_correlation_buffers(correlation, alpha, metadata, expected_alpha):
    """Check exact frozen state both in a live model and before loading a checkpoint."""
    from .label_embeddings import tensor_sha256

    if (type(expected_alpha) not in (int, float) or not math.isfinite(expected_alpha)
            or not 0 <= expected_alpha <= 1):
        raise ValueError('correlation_alpha must be a finite number in [0, 1]')
    size = metadata['num_labels']
    if (not isinstance(correlation, torch.Tensor) or correlation.dtype != torch.float32
            or correlation.shape != (size, size) or correlation.requires_grad
            or correlation.grad is not None
            or tensor_sha256(correlation) != metadata['normalized_sha256']):
        raise ValueError('Frozen label correlation buffer differs from the training provenance')
    if (not isinstance(alpha, torch.Tensor) or alpha.dtype != torch.float32
            or alpha.shape != () or alpha.requires_grad or alpha.grad is not None
            or not torch.equal(alpha.detach().cpu(), torch.tensor(expected_alpha, dtype=torch.float32))):
        raise ValueError('Frozen correlation alpha buffer differs from the training provenance')


def _correlation_inputs(model, config, mapping, train_loader, data_manifest):
    """Pin correlation to the actual training files before creating the run."""
    from .correlation import load_label_correlation
    from .correlation_graph import build_correlation_graph, correlation_options

    for key in ('experiment', 'correlation_version', 'correlation_alpha'):
        if config.get(key) != model.model_config.get(key):
            raise ValueError(f'Correlation model and training config differ: {key}')
    if config.get('experiment') != 'E3_paper_s1':
        raise ValueError('Correlation training requires experiment=E3_paper_s1')
    options = correlation_options(config)
    if options != correlation_options(model.model_config):
        raise ValueError('Correlation graph/head config differs from model initialization')
    train_path = getattr(train_loader.dataset, 'source_path', None)
    if train_path is None or data_manifest is None:
        raise ValueError('E3 training requires the training source path and data manifest')
    data_dir = train_path.parent
    if verify_data(data_dir) != data_manifest:
        raise ValueError('Correlation training data differs from the supplied manifest')
    paths = {'correlation_path': model.correlation_artifact_path,
             'correlation_sources_path': model.correlation_sources_path}
    if any(path is None for path in paths.values()):
        raise ValueError('E3 training requires correlation artifact and source paths')
    artifact = load_label_correlation(
        paths['correlation_path'], mapping=mapping, config=config, train_path=train_path,
        mapping_path=data_dir / 'label_mapping.json', manifest_path=data_dir / 'manifest.json',
        sources_path=paths['correlation_sources_path'],
        artifact_sha256=model.correlation_artifact_sha256)
    metadata = artifact['metadata']
    if metadata != model.correlation_metadata:
        raise ValueError('Correlation input provenance differs from model initialization')
    labels = train_loader.dataset.labels
    if (len(labels) != metadata['num_samples']
            or labels.sum(dim=0).tolist() != artifact['support']):
        raise ValueError('Training loader labels differ from the correlation source')
    _check_correlation_buffers(model.head.label_correlation, model.head.correlation_alpha,
                               metadata, config['correlation_alpha'])
    _, graph_metadata = build_correlation_graph(artifact, options)
    if graph_metadata != model.correlation_graph_metadata:
        raise ValueError('Correlation graph differs from model initialization')
    _check_graph_buffer(getattr(model.head, 'correlation_graph', model.head.label_correlation),
                        graph_metadata)
    saved_paths = {'correlation_path': 'label_correlation.pt',
                   'correlation_sources_path': 'correlation_sources.md'}
    provenance = {'artifact_sha256': model.correlation_artifact_sha256, 'metadata': metadata,
                  'graph': graph_metadata,
                  'alpha': config['correlation_alpha'],
                  'alpha_float32': model.head.correlation_alpha.item(),
                  'source_paths': {key: str(path) for key, path in paths.items()},
                  'run_paths': saved_paths,
                  'specification_sha256': sha256_file(ROOT / 'docs/e3_paper_s1/README.md')}
    return {**config, **options, **saved_paths}, paths, provenance


def _check_graph_buffer(graph, metadata):
    from .label_embeddings import tensor_sha256

    if (not isinstance(graph, torch.Tensor) or graph.dtype != torch.float32
            or list(graph.shape) != metadata['shape'] or graph.requires_grad
            or graph.grad is not None or tensor_sha256(graph) != metadata['graph_sha256']):
        raise ValueError('Frozen correlation graph buffer differs from the training provenance')


def _check_frozen_state(model, provenance, correlation_provenance=None):
    from .label_embeddings import tensor_sha256

    embeddings = model.head.label_embeddings
    if (embeddings.dtype != torch.float32 or embeddings.requires_grad or embeddings.grad is not None
            or tensor_sha256(embeddings) != provenance['metadata']['embeddings_sha256']):
        raise ValueError('Checkpoint changed the frozen label embeddings')
    if correlation_provenance is not None:
        _check_correlation_buffers(model.head.label_correlation, model.head.correlation_alpha,
                                   correlation_provenance['metadata'], correlation_provenance['alpha'])
        if 'graph' in correlation_provenance:
            _check_graph_buffer(getattr(model.head, 'correlation_graph', model.head.label_correlation),
                                correlation_provenance['graph'])


def fit(model, train_loader, val_loader, config, output_dir, mapping, *, data_manifest=None):
    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Choose a new/empty run directory: {out}')
    if config['threshold'] != 0.5 or config['epochs'] < 1 or config['warmup_epochs'] != 1:
        raise ValueError('Paper protocol: threshold=0.5, one warmup epoch, positive epoch count')
    model_type = getattr(model, 'model_type', 'linear')
    if config.get('model_type', model_type) != model_type:
        raise ValueError('Configured model_type differs from the training model')
    saved_config = {**config, 'model_type': model_type}
    semantic_paths = provenance = None
    correlation_paths = correlation_provenance = None
    if model_type in ('label_semantic', 'correlation_semantic'):
        saved_config, semantic_paths, provenance = _semantic_inputs(model, config, mapping)
    if model_type == 'correlation_semantic':
        saved_config, correlation_paths, correlation_provenance = _correlation_inputs(
            model, saved_config, mapping, train_loader, data_manifest)
    source_config = None
    if config.get('source_config_path'):
        source_config = Path(config['source_config_path'])
        if sha256_file(source_config) != config['source_config_sha256']:
            raise ValueError('Source config changed after loading')
    device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
    model.to(device)
    pos_weight = make_pos_weight(train_loader.dataset.labels).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    scheduler = get_scheduler('linear', optimizer=optimizer,
                              num_warmup_steps=len(train_loader),
                              num_training_steps=len(train_loader) * config['epochs'])
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'config.json', {**saved_config, 'device': str(device),
               'loss': 'BCEWithLogitsLoss(pos_weight=(N-n_i)/n_i)',
               'selection': 'validation_macro_f1', 'early_stopping': False,
               'tokenizer_use_fast': False, 'pooling': 'pooler_output',
               'labels_dtype': 'float64', 'optimizer': 'AdamW', 'scheduler': 'linear'})
    write_json(out / 'pos_weight.json', {'computed_on': 'train', 'values': pos_weight.cpu().tolist()})
    write_json(out / 'label_mapping.json', mapping)
    write_json(out / 'thresholds.json', {'threshold': .5, 'strategy': 'fixed_author_protocol', 'tuned': False})
    if data_manifest is not None:
        write_json(out / 'data_manifest.json', data_manifest)
    if semantic_paths is not None:
        for key, source in semantic_paths.items():
            shutil.copyfile(source, out / saved_config[key])
        write_json(out / 'embedding_provenance.json', provenance)
    if correlation_paths is not None:
        for key, source in correlation_paths.items():
            shutil.copyfile(source, out / saved_config[key])
        write_json(out / 'correlation_provenance.json', correlation_provenance)
    if source_config is not None:
        shutil.copyfile(source_config, out / 'source_config.json')
    record_environment(out)
    write_json(out / 'model_summary.json', {'model_type': model_type,
               'parameters': sum(p.numel() for p in model.parameters()),
               'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
               'buffers': sum(b.numel() for b in model.buffers())})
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
            if provenance is not None:
                _check_frozen_state(model, provenance, correlation_provenance)
            torch.save(model.state_dict(), out / 'best_model.pt')
    model.load_state_dict(torch.load(out / 'best_model.pt', map_location=device, weights_only=True))
    if provenance is not None:
        _check_frozen_state(model, provenance, correlation_provenance)
    loss, targets, probabilities, ids = run_epoch(model, val_loader, criterion, device)
    metrics = save_evaluation(out, 'validation', loss, targets, probabilities, ids, mapping, best_epoch)
    write_json(out / 'runtime.json', {'seconds': time.monotonic() - start, 'device': str(device),
               'torch': torch.__version__, 'cuda_available': torch.cuda.is_available(),
               'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None})
    return metrics


def evaluate_saved(run_dir, data_dir, *, device='cpu', output_dir=None, local_files_only=False):
    """Evaluate test with the selected checkpoint and saved protocol, without retraining."""
    from .dataset import build_loaders
    from .model import build_model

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
    model_type = config.get('model_type', 'linear')
    semantic = model_type in ('label_semantic', 'correlation_semantic')
    provenance = correlation_provenance = None
    if semantic:
        provenance = json.loads((run / 'embedding_provenance.json').read_text(encoding='utf-8'))
        if (sha256_file(run / config['embeddings_path']) != provenance['artifact_sha256']
                or {key: config[key] for key in provenance['run_paths']} != provenance['run_paths']):
            raise ValueError('Saved embedding artifact/provenance differs from the training run')
    if model_type == 'correlation_semantic':
        from .correlation import load_label_correlation
        from .correlation_graph import build_correlation_graph, correlation_options
        correlation_provenance = json.loads((run / 'correlation_provenance.json').read_text(encoding='utf-8'))
        if (config.get('experiment') != 'E3_paper_s1'
                or {key: config[key] for key in correlation_provenance['run_paths']}
                != correlation_provenance['run_paths']
                or config['correlation_alpha'] != correlation_provenance['alpha']):
            raise ValueError('Saved correlation config/provenance differs from the training run')
        artifact = load_label_correlation(
            run / config['correlation_path'], mapping=mapping, config=config,
            mapping_path=Path(data_dir) / 'label_mapping.json',
            manifest_path=Path(data_dir) / 'manifest.json',
            sources_path=run / config['correlation_sources_path'],
            artifact_sha256=correlation_provenance['artifact_sha256'])
        if (artifact['metadata'] != correlation_provenance['metadata']
                or torch.tensor(config['correlation_alpha'], dtype=torch.float32).item()
                != correlation_provenance['alpha_float32']):
            raise ValueError('Saved correlation artifact/provenance differs from the training run')
        if 'graph' in correlation_provenance:
            _, graph_metadata = build_correlation_graph(artifact, config)
            if graph_metadata != correlation_provenance['graph']:
                raise ValueError('Saved correlation graph/head differs from the training provenance')
        elif correlation_options(config) != correlation_options({}):
            raise ValueError('Legacy correlation runs require the original graph and head')
    model = build_model(config, mapping=mapping, base_dir=run,
                        local_files_only=local_files_only).to(device)
    state = torch.load(run / 'best_model.pt', map_location='cpu', weights_only=True)
    if semantic:
        from .label_embeddings import tensor_sha256
        embeddings = state.get('head.label_embeddings')
        if (model.embedding_metadata != provenance['metadata']
                or not isinstance(embeddings, torch.Tensor) or embeddings.dtype != torch.float32
                or tensor_sha256(embeddings) != provenance['metadata']['embeddings_sha256']):
            raise ValueError('Checkpoint label embeddings differ from the training provenance')
    if correlation_provenance is not None:
        if model.correlation_metadata != correlation_provenance['metadata']:
            raise ValueError('Model correlation differs from the training provenance')
        _check_correlation_buffers(state.get('head.label_correlation'), state.get('head.correlation_alpha'),
                                   correlation_provenance['metadata'], config['correlation_alpha'])
        if 'graph' in correlation_provenance:
            graph = (state.get('head.correlation_graph') if hasattr(model.head, 'correlation_graph')
                     else state.get('head.label_correlation'))
            _check_graph_buffer(graph, correlation_provenance['graph'])
    model.load_state_dict(state)
    del state
    if provenance is not None:
        _check_frozen_state(model, provenance, correlation_provenance)
    loaders = build_loaders(data_dir, config, splits=('test',), local_files_only=local_files_only)
    weights = json.loads((run / 'pos_weight.json').read_text(encoding='utf-8'))['values']
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weights, dtype=torch.float64, device=device))
    selected = json.loads((run / 'validation_metrics.json').read_text(encoding='utf-8'))
    loss, y, p, ids = run_epoch(model, loaders['test'], criterion, device)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'checkpoint.json', {'path': str((run / 'best_model.pt').resolve()),
               'sha256': sha256_file(run / 'best_model.pt'), 'threshold': .5,
               'selected_on': 'validation', 'test_data_sha256': manifest['files_sha256']['test.jsonl'],
               'model_type': config.get('model_type', 'linear'),
               **({'embedding_artifact_sha256': provenance['artifact_sha256'],
                   'embeddings_sha256': provenance['metadata']['embeddings_sha256']}
                  if provenance is not None else {}),
               **({'correlation_artifact_sha256': correlation_provenance['artifact_sha256'],
                   'normalized_sha256': correlation_provenance['metadata']['normalized_sha256'],
                   'correlation_alpha': config['correlation_alpha'],
                   **({'graph': correlation_provenance['graph']} if 'graph' in correlation_provenance else {})}
                  if correlation_provenance is not None else {})})
    return save_evaluation(out, 'test', loss, y, p, ids, mapping, selected['best_epoch'])
