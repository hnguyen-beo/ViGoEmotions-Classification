"""Run E3 v2 graph/head ablations with paired seeds; test stays a separate action."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src')]

from vigoemotions_classifications.paper_s1.sweep import E3AblationSweep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'train', 'evaluate'))
    parser.add_argument('--config', dest='config_path', type=Path, default=ROOT / 'configs/e3_v2_paper_s1.json')
    for name in ('data-dir', 'embeddings-path', 'workspace', 'output-dir'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--correlation-path', type=Path)
    parser.add_argument('--baseline-source', type=Path,
                        help='Previous sweep output or exported baseline run; reuse without retraining')
    parser.add_argument('--stage', choices=('graph', 'head'), default='graph')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42])
    parser.add_argument('--head-graph', choices=('signed', 'positive', 'positive_topk'), default='positive_topk')
    parser.add_argument('--top-k', type=int, default=3)
    parser.add_argument('--residual-alpha', type=float, default=.1)
    parser.add_argument('--gated-alpha', type=float, default=1.)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--device', default='cuda')
    arguments = vars(parser.parse_args())
    action = arguments.pop('action')
    sweep = E3AblationSweep(**arguments)
    getattr(sweep, action)()


if __name__ == '__main__':
    main()
