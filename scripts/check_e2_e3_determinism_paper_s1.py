"""Compare E2 and E3 alpha=0 through a few real training steps; never evaluate test."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src')]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import torch
from torch import nn
from transformers import get_scheduler

from vigoemotions_classifications.paper_s1.correlation import load_label_correlation
from vigoemotions_classifications.paper_s1.dataset import build_loaders
from vigoemotions_classifications.paper_s1.label_embeddings import tensor_sha256
from vigoemotions_classifications.paper_s1.model import build_model
from vigoemotions_classifications.paper_s1.preprocessing import verify_data
from vigoemotions_classifications.paper_s1.trainer import (
    make_pos_weight, reproducibility_settings, set_seed,
)


def _parameter_hash(model, *, gradients=False):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        value = parameter.grad if gradients else parameter
        digest.update(name.encode())
        digest.update(('none' if value is None else tensor_sha256(value)).encode())
    return digest.hexdigest()


def training_trace(config, data_dir, mapping, *, steps, local_files_only=False):
    """Run each model separately so the check fits the same GPU as normal training."""
    set_seed(config['seed'])
    loader = build_loaders(data_dir, config, splits=('train',),
                           local_files_only=local_files_only)['train']
    if not 1 <= steps <= len(loader):
        raise ValueError(f'steps must be between 1 and {len(loader)}')
    model = build_model(config, mapping=mapping, local_files_only=local_files_only)
    device = torch.device(config['device'])
    model.to(device).train()
    trace = {'initial_parameters': _parameter_hash(model),
             'label_embeddings': tensor_sha256(model.head.label_embeddings),
             'initial_cpu_rng': tensor_sha256(torch.get_rng_state()), 'steps': []}
    if device.type == 'cuda':
        trace['initial_cuda_rng'] = tensor_sha256(torch.cuda.get_rng_state(device))
    criterion = nn.BCEWithLogitsLoss(pos_weight=make_pos_weight(loader.dataset.labels).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'],
                                  weight_decay=config['weight_decay'])
    scheduler = get_scheduler('linear', optimizer=optimizer, num_warmup_steps=len(loader),
                              num_training_steps=len(loader) * config['epochs'])
    batches = iter(loader)
    for step in range(steps):
        batch = next(batches)
        optimizer.zero_grad()
        logits = model(input_ids=batch['input_ids'].to(device),
                       attention_mask=batch['attention_mask'].to(device))
        loss = criterion(logits, batch['labels'].to(device))
        if not torch.isfinite(loss) or not torch.isfinite(logits).all():
            raise ValueError('Non-finite logits/loss during parity check')
        loss.backward()
        row = {'step': step + 1, 'ids': list(batch['id']), 'loss': loss.item(),
               'logits': tensor_sha256(logits), 'gradients': _parameter_hash(model, gradients=True)}
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=config['max_grad_norm'])
        optimizer.step()
        scheduler.step()
        row['parameters_after_step'] = _parameter_hash(model)
        trace['steps'].append(row)
        print(f'{config["model_type"]}: step {step + 1}/{steps}, loss={loss.item():.12f}', flush=True)
    del batches, loader, model, optimizer, scheduler, logits, loss
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--e2-config', type=Path, default=ROOT / 'configs/e2_paper_s1.json')
    parser.add_argument('--e3-config', type=Path, default=ROOT / 'configs/e3_v2_paper_s1.json')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/processed_paper_s1')
    parser.add_argument('--embeddings-path', type=Path)
    parser.add_argument('--correlation-path', type=Path)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--steps', type=int, default=4)
    parser.add_argument('--output-path', type=Path)
    parser.add_argument('--local-files-only', action='store_true')
    args = parser.parse_args()
    if args.steps < 1 or args.num_workers < 0 or not 0 <= args.seed < 2**32:
        parser.error('steps must be positive, num-workers nonnegative and seed in [0, 2**32)')
    if args.output_path is not None and args.output_path.exists():
        raise FileExistsError(args.output_path)
    e2, e3 = [json.loads(path.read_text()) for path in (args.e2_config, args.e3_config)]
    if e2['model_type'] != 'label_semantic' or e3['model_type'] != 'correlation_semantic':
        parser.error('Expected E2 label_semantic and E3 correlation_semantic configs')
    # Allow identity and source-location differences; all shared protocol settings must agree.
    for key in e2:
        if key not in ('experiment', 'model_type', 'seed', 'num_workers', 'device', 'embeddings_path'):
            if e2[key] != e3.get(key):
                raise ValueError(f'E2/E3 training configs differ: {key}')
    for config in (e2, e3):
        config.update(seed=args.seed, num_workers=args.num_workers, device=args.device)
        if args.embeddings_path is not None:
            config['embeddings_path'] = str(args.embeddings_path.resolve())
    if e2['embeddings_path'] != e3['embeddings_path']:
        raise ValueError('Use the same embeddings_path for both models')
    e3.update(correlation_alpha=0., correlation_head='embedding_residual',
              correlation_graph='signed', correlation_top_k=None)
    if args.correlation_path is not None:
        e3['correlation_path'] = str(args.correlation_path.resolve())
    manifest = verify_data(args.data_dir)
    if e2['reference_revision'] != manifest['reference_revision']:
        raise ValueError('Config and data reference revisions differ')
    mapping = json.loads((args.data_dir / 'label_mapping.json').read_text())
    load_label_correlation(ROOT / e3['correlation_path'], mapping=mapping, config=e3,
                           train_path=args.data_dir / 'train.jsonl',
                           mapping_path=args.data_dir / 'label_mapping.json',
                           manifest_path=args.data_dir / 'manifest.json',
                           sources_path=ROOT / e3['correlation_sources_path'])
    traces = [training_trace(config, args.data_dir, mapping, steps=args.steps,
                              local_files_only=args.local_files_only) for config in (e2, e3)]
    mismatches = [key for key in traces[0] if key != 'steps' and traces[0][key] != traces[1][key]]
    for a, b in zip(traces[0]['steps'], traces[1]['steps']):
        mismatches.extend(f'step_{a["step"]}.{key}' for key in a if a[key] != b[key])
    report = {'passed': not mismatches, 'mismatches': mismatches, 'seed': args.seed,
              'device': args.device, 'torch': str(torch.__version__),
              'cuda_runtime': torch.version.cuda,
              'gpu': torch.cuda.get_device_name(args.device) if torch.device(args.device).type == 'cuda' else None,
              'reproducibility': reproducibility_settings(), 'e2': traces[0], 'e3_alpha_zero': traces[1]}
    if args.output_path is not None:
        args.output_path.parent.mkdir(parents=True, exist_ok=True)
        with args.output_path.open('x') as file:
            json.dump(report, file, ensure_ascii=False, indent=2)
            file.write('\n')
    if mismatches:
        raise RuntimeError(f'E2/E3 alpha=0 parity failed: {mismatches}')
    print(f'PASS: E2 and E3 alpha=0 match exactly for initialization and {args.steps} training steps.')


if __name__ == '__main__':
    main()
