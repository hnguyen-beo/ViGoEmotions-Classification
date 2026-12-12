"""Evaluate the selected E1_paper_s1 checkpoint on test with fixed threshold 0.5."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src')]

import torch
from vigoemotions_classifications.paper_s1.trainer import evaluate_saved


def main(*, semantic=False):
    parser = argparse.ArgumentParser(description=(
        'Evaluate the selected E2_paper_s1 checkpoint with saved E and fixed threshold 0.5.'
        if semantic else __doc__))
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/processed_paper_s1')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--local-files-only', action='store_true')
    args = parser.parse_args()
    if semantic:
        config = json.loads((args.run_dir / 'config.json').read_text(encoding='utf-8'))
        if config.get('model_type') != 'label_semantic' or config.get('experiment') != 'E2_paper_s1':
            parser.error('This entry point requires a saved E2_paper_s1 semantic run')
    result = evaluate_saved(args.run_dir, args.data_dir, device=args.device,
                             output_dir=args.output_dir, local_files_only=args.local_files_only)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
