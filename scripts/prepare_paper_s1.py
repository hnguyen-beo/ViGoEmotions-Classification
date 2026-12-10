"""Prepare all original ViGoEmotions rows with the author's Scenario 1 rules."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src')]

from vigoemotions_classifications.paper_s1.preprocessing import DEFAULT_ASSETS, prepare_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'data/processed_paper_s1')
    parser.add_argument('--source-dir', type=Path, help='Optional offline directory with original train.csv/val.csv/test.csv.')
    parser.add_argument('--assets-dir', type=Path, default=DEFAULT_ASSETS)
    args = parser.parse_args()
    prepare_data(args.output_dir, source_dir=args.source_dir, assets_dir=args.assets_dir)
    print(f'Scenario 1 data: {args.output_dir.resolve()}')


if __name__ == '__main__':
    main()
