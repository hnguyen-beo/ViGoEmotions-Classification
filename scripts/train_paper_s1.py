"""Train the independent E1_paper_s1 baseline; test evaluation is a separate step."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src')]

import torch
from torch import nn
from transformers import get_scheduler

from vigoemotions_classifications.paper_s1.dataset import build_loaders
from vigoemotions_classifications.paper_s1.model import PaperScenario1Model
from vigoemotions_classifications.paper_s1.preprocessing import verify_data
from vigoemotions_classifications.paper_s1.trainer import fit, make_pos_weight, run_epoch, set_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/e1_paper_s1.json')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/processed_paper_s1')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--num-workers', type=int)
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--smoke-test', action='store_true', help='One real forward/backward batch; no artifacts or test data.')
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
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
    out = args.output_dir or ROOT / 'artifacts/experiments/E1_paper_s1' / f'seed_{config["seed"]}'
    if not args.smoke_test and out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Choose a new/empty output directory: {out}')
    if args.smoke_test:
        # Disposable model/loaders; full training always starts in another process.
        config = {**config, 'batch_size': 2, 'num_workers': 0}
    set_seed(config['seed'])
    loaders = build_loaders(args.data_dir, config,
                            splits=('train',) if args.smoke_test else ('train', 'validation'),
                            local_files_only=args.local_files_only)
    model = PaperScenario1Model(config, local_files_only=args.local_files_only)
    if args.smoke_test:
        model.to(args.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=make_pos_weight(loaders['train'].dataset.labels).to(args.device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
        scheduler = get_scheduler('linear', optimizer=optimizer, num_warmup_steps=len(loaders['train']),
                                  num_training_steps=len(loaders['train']) * config['epochs'])
        loss, *_ = run_epoch(model, loaders['train'], criterion, args.device,
                             optimizer=optimizer, scheduler=scheduler, max_batches=1)
        print(f'Paper Scenario 1 smoke test passed, loss={loss:.6f}')
        return
    result = fit(model, loaders['train'], loaders['validation'], config, out, mapping, data_manifest=manifest)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f'Run saved: {out.resolve()}')


if __name__ == '__main__':
    main()
