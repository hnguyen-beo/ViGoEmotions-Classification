"""Shared Scenario 1 training for E1/E2/E3; test evaluation is a separate step."""
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src')]

# Set before importing torch or checking CUDA availability in the CLI.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import torch
from torch import nn
from transformers import get_scheduler

from vigoemotions_classifications.paper_s1.dataset import build_loaders
from vigoemotions_classifications.paper_s1.model import build_model
from vigoemotions_classifications.paper_s1.preprocessing import sha256_file, verify_data
from vigoemotions_classifications.paper_s1.trainer import fit, make_pos_weight, run_epoch, set_seed


def main(*, semantic=False, correlation=False):
    experiment = 'E3_paper_s1' if correlation else ('E2_paper_s1' if semantic else 'E1_paper_s1')
    semantic = semantic or correlation
    parser = argparse.ArgumentParser(
        description=f'Train {experiment} with the shared Scenario 1 protocol; evaluate test separately.')
    config_name = 'e3_v2_paper_s1' if correlation else experiment.lower()
    parser.add_argument('--config', type=Path, default=ROOT / f'configs/{config_name}.json')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/processed_paper_s1')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--num-workers', type=int)
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--smoke-test', action='store_true', help='One real forward/backward batch; no artifacts or test data.')
    if semantic:
        parser.add_argument('--embeddings-path', type=Path)
        parser.add_argument('--descriptions-path', type=Path)
        parser.add_argument('--sources-path', type=Path)
    if correlation:
        from vigoemotions_classifications.paper_s1.correlation_graph import GRAPH_OPTIONS, HEAD_OPTIONS
        parser.add_argument('--correlation-path', type=Path)
        parser.add_argument('--correlation-sources-path', type=Path)
        parser.add_argument('--alpha', '--correlation-alpha', dest='correlation_alpha', type=float)
        parser.add_argument('--correlation-head', choices=HEAD_OPTIONS)
        parser.add_argument('--correlation-graph', choices=GRAPH_OPTIONS)
        parser.add_argument('--correlation-top-k', type=int)
        parser.add_argument('--correlation-graph-seed', type=int)
        parser.add_argument('--correlation-gate-init', type=float)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    expected_type = 'correlation_semantic' if correlation else ('label_semantic' if semantic else 'linear')
    if config.get('model_type', 'linear') != expected_type or config['experiment'] != experiment:
        parser.error(f'This entry point requires {experiment} with model_type={expected_type}')
    config['source_config_path'] = str(args.config.resolve())
    config['source_config_sha256'] = sha256_file(args.config)
    if semantic:
        path_keys = ['embeddings_path', 'descriptions_path', 'sources_path']
        if correlation:
            path_keys += ['correlation_path', 'correlation_sources_path']
        for key in path_keys:
            if getattr(args, key) is not None:
                config[key] = str(getattr(args, key).resolve())
    if correlation and args.correlation_alpha is not None:
        config['correlation_alpha'] = args.correlation_alpha
    if correlation:
        from vigoemotions_classifications.paper_s1.correlation_graph import correlation_options
        for key in ('correlation_head', 'correlation_graph', 'correlation_top_k',
                    'correlation_graph_seed', 'correlation_gate_init'):
            if getattr(args, key) is not None:
                config[key] = getattr(args, key)
        if args.correlation_graph is not None and 'topk' not in args.correlation_graph:
            config['correlation_top_k'] = None
        config.update(correlation_options(config))
    for key in ('seed', 'num_workers'):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    config['device'] = args.device
    if config['num_workers'] < 0 or not 0 <= config['seed'] < 2**32:
        parser.error('num-workers must be nonnegative; seed must be in [0, 2**32)')
    manifest = verify_data(args.data_dir)
    if config['reference_revision'] != manifest['reference_revision']:
        raise ValueError('Config and data reference revisions differ')
    mapping = json.loads((args.data_dir / 'label_mapping.json').read_text(encoding='utf-8'))
    if correlation:
        from vigoemotions_classifications.paper_s1.correlation import load_label_correlation
        load_label_correlation(
            ROOT / config['correlation_path'], mapping=mapping, config=config,
            train_path=args.data_dir / 'train.jsonl', mapping_path=args.data_dir / 'label_mapping.json',
            manifest_path=args.data_dir / 'manifest.json',
            sources_path=ROOT / config['correlation_sources_path'])
        alpha = config.get('correlation_alpha')
        if type(alpha) not in (int, float) or not 0 <= alpha <= 1:
            parser.error('alpha must be a finite number in [0, 1]')
    run_name = f'seed_{config["seed"]}'
    if correlation:
        run_name = f'alpha_{alpha:g}_{run_name}'
    if semantic:
        run_name += '_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    out = args.output_dir or ROOT / 'artifacts/experiments' / experiment / run_name
    if not args.smoke_test and out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Choose a new/empty output directory: {out}')
    if args.smoke_test:
        # Disposable model/loaders; full training always starts in another process.
        config = {**config, 'batch_size': 2, 'num_workers': 0}
    set_seed(config['seed'])
    loaders = build_loaders(args.data_dir, config,
                            splits=('train',) if args.smoke_test else ('train', 'validation'),
                            local_files_only=args.local_files_only)
    model = build_model(config, mapping=mapping, local_files_only=args.local_files_only)
    if args.smoke_test:
        model.to(args.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=make_pos_weight(loaders['train'].dataset.labels).to(args.device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
        scheduler = get_scheduler('linear', optimizer=optimizer, num_warmup_steps=len(loaders['train']),
                                  num_training_steps=len(loaders['train']) * config['epochs'])
        loss, *_ = run_epoch(model, loaders['train'], criterion, args.device,
                             optimizer=optimizer, scheduler=scheduler, max_batches=1)
        print(f'{experiment} smoke test passed, loss={loss:.6f}')
        return
    result = fit(model, loaders['train'], loaders['validation'], config, out, mapping, data_manifest=manifest)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f'Run saved: {out.resolve()}')


if __name__ == '__main__':
    main()
