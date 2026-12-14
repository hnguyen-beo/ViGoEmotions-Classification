"""Kaggle E3 orchestration; prepare inputs, train alpha runs, or evaluate the selected run."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src')]

from vigoemotions_classifications.paper_s1.sweep import E3Sweep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'train', 'evaluate'))
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/e3_paper_s1.json')
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--embeddings-path', type=Path, required=True)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--correlation-path', type=Path)
    parser.add_argument('--alphas', type=float, nargs='+', default=[0., .1, .3, .5])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--device', default='cuda')
    arguments = vars(parser.parse_args())
    action = arguments.pop('action')
    arguments['config_path'] = arguments.pop('config')
    sweep = E3Sweep(**arguments)
    getattr(sweep, action)()


if __name__ == '__main__':
    main()
