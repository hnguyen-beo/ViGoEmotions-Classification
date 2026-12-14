"""Evaluate a selected Scenario 1 checkpoint on test with fixed threshold 0.5."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src')]

import torch
from vigoemotions_classifications.paper_s1.trainer import evaluate_saved


def main(*, semantic=False, correlation=False):
    experiment = 'E3_paper_s1' if correlation else ('E2_paper_s1' if semantic else 'E1_paper_s1')
    parser = argparse.ArgumentParser(description=(
        f'Evaluate the selected {experiment} checkpoint with fixed threshold 0.5.'))
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/processed_paper_s1')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--local-files-only', action='store_true')
    args = parser.parse_args()
    if semantic or correlation:
        config = json.loads((args.run_dir / 'config.json').read_text(encoding='utf-8'))
        expected_type = 'correlation_semantic' if correlation else 'label_semantic'
        if config.get('model_type') != expected_type or config.get('experiment') != experiment:
            parser.error(f'This entry point requires a saved {experiment} semantic run')
    result = evaluate_saved(args.run_dir, args.data_dir, device=args.device,
                             output_dir=args.output_dir, local_files_only=args.local_files_only)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
