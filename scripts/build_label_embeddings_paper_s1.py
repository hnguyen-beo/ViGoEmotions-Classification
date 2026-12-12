"""Build frozen E2 label embeddings and verify the saved artifact against its mapping."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src')]

import torch

from vigoemotions_classifications.paper_s1.label_embeddings import (
    DEFAULT_CONFIG, DEFAULT_DESCRIPTIONS, DEFAULT_MAPPING, DEFAULT_OUTPUT, DEFAULT_SOURCES,
    build_label_embeddings, load_label_descriptions, load_label_embeddings,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG,
                        help='Shared encoder settings; defaults to the agreed E1 protocol.')
    parser.add_argument('--mapping-path', type=Path, default=DEFAULT_MAPPING)
    parser.add_argument('--descriptions-path', type=Path, default=DEFAULT_DESCRIPTIONS)
    parser.add_argument('--sources-path', type=Path, default=DEFAULT_SOURCES)
    parser.add_argument('--output-path', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--descriptions-version', default='descriptions_v1')
    parser.add_argument('--seed', type=int, default=42, help='Embedding initialization seed, not training seed.')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--num-threads', type=int, default=4)
    parser.add_argument('--local-files-only', action='store_true')
    args = parser.parse_args()
    if args.num_threads < 1:
        parser.error('num-threads must be positive')
    torch.set_num_threads(args.num_threads)
    build_label_embeddings(
        mapping_path=args.mapping_path, descriptions_path=args.descriptions_path,
        output_path=args.output_path, config_path=args.config, sources_path=args.sources_path,
        descriptions_version=args.descriptions_version, seed=args.seed,
        batch_size=args.batch_size, device=args.device, local_files_only=args.local_files_only,
    )
    config = json.loads(args.config.read_text(encoding='utf-8'))
    mapping, _ = load_label_descriptions(args.mapping_path, args.descriptions_path)
    artifact = load_label_embeddings(args.output_path, mapping=mapping, config=config,
                                     descriptions_path=args.descriptions_path)
    meta = artifact['metadata']
    print(json.dumps({'path': str(args.output_path.resolve()),
                      'shape': list(artifact['embeddings'].shape), 'dtype': meta['dtype'],
                      'mapping_matches': True, 'saved_artifact_verified': True,
                      'embeddings_sha256': meta['embeddings_sha256'],
                      'token_lengths_min_max': [min(meta['token_lengths']), max(meta['token_lengths'])],
                      'loading_info': meta['loading_info'],
                      'runtime_seconds': meta['runtime_seconds']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
