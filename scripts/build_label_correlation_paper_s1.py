"""Build train-only E3 correlation, labeled CSVs, a heatmap and pair diagnostics."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src')]

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
import torch

from vigoemotions_classifications.paper_s1.correlation import (
    DEFAULT_MANIFEST, DEFAULT_MAPPING, DEFAULT_OUTPUT, DEFAULT_SOURCES, DEFAULT_TRAIN,
    build_correlation_artifact, load_label_correlation, save_label_correlation,
)

EXPECTED_TRAIN_ROWS = 16531
EXPECTED_LABEL_NAMES = (
    'amusement', 'excitement', 'joy', 'love', 'desire', 'optimism', 'caring',
    'pride', 'admiration', 'gratitude', 'relief', 'approval', 'realization',
    'surprise', 'curiosity', 'confusion', 'fear', 'nervousness', 'remorse',
    'embarrassment', 'disappointment', 'sadness', 'grief', 'disgust', 'anger',
    'annoyance', 'disapproval', 'neutral',
)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def output_paths(path):
    path = Path(path)
    return {'artifact': path, 'pearson_csv': path.with_suffix('.csv'),
            'normalized_csv': path.with_suffix('.normalized.csv'),
            'heatmap': path.with_suffix('.png'),
            'pairs_csv': path.with_suffix('.pairs.csv'),
            'summary': path.with_suffix('.summary.json')}


def write_matrix_csv(path, matrix, names):
    """Use label-ID order on both axes and roundtrip-safe numeric precision."""
    values = matrix.numpy()
    with Path(path).open('x', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['label_name', *names])
        for name, row in zip(names, values):
            writer.writerow([name, *(format(float(value), '.17g') for value in row)])
    with Path(path).open(encoding='utf-8', newline='') as file:
        rows = list(csv.reader(file))
    if rows[0] != ['label_name', *names] or [row[0] for row in rows[1:]] != names:
        raise ValueError('CSV label order differs from the correlation artifact')
    restored = np.array([[float(value) for value in row[1:]] for row in rows[1:]])
    if not np.array_equal(restored, values):
        raise ValueError('CSV values differ from the correlation artifact')


def pair_diagnostics(artifact, train_path):
    """Count co-occurrences from the same verified training labels, once per pair."""
    content = Path(train_path).read_bytes()
    if hashlib.sha256(content).hexdigest() != artifact['metadata']['train_sha256']:
        raise ValueError('Train source changed before pair diagnostics')
    labels = np.array([json.loads(line)['labels'] for line in content.decode('utf-8').splitlines()
                       if line.strip()], dtype=np.int64)
    if (labels.shape != (artifact['metadata']['num_samples'], len(artifact['label_names']))
            or labels.sum(axis=0).tolist() != artifact['support']):
        raise ValueError('Diagnostic labels differ from the correlation source')
    cooccurrences = labels.T @ labels
    names = artifact['label_names']
    pearson, normalized = artifact['pearson'], artifact['normalized']
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            pairs.append({
                'label_id_i': i, 'label_i': names[i], 'label_id_j': j, 'label_j': names[j],
                'pearson': float(pearson[i, j]), 'support_i': artifact['support'][i],
                'support_j': artifact['support'][j], 'cooccurrence': int(cooccurrences[i, j]),
                'normalized_i_to_j': float(normalized[i, j]),
                'normalized_j_to_i': float(normalized[j, i]),
            })
    # Stable ID-based tie breaking; never rank using normalized weights as Pearson.
    return sorted(pairs, key=lambda pair: (-pair['pearson'], pair['label_id_i'], pair['label_id_j']))


def write_pairs_csv(path, pairs):
    with Path(path).open('x', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)


def write_heatmap(path, artifact):
    """Plot raw Pearson, with the diagonal masked and a symmetric scale about zero."""
    matrix = artifact['pearson'].numpy()
    names = artifact['label_names']
    mask = np.eye(len(names), dtype=bool)
    values = np.ma.array(matrix, mask=mask)
    limit = max(float(np.abs(matrix[~mask]).max()), 1e-6)
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#eeeeee')
    figure, axis = plt.subplots(figsize=(14, 12), layout='constrained')
    try:
        chart = axis.imshow(values, cmap=cmap, vmin=-limit, vmax=limit, interpolation='nearest')
        axis.set_xticks(range(len(names)), names, rotation=55, ha='right', fontsize=9)
        axis.set_yticks(range(len(names)), names, fontsize=9)
        axis.set_xlabel('Label ID order')
        axis.set_ylabel('Label ID order')
        axis.set_title(f'E3: train-only label Pearson correlation (N={artifact["metadata"]["num_samples"]:,})\n'
                       'Diagonal masked; colors use the off-diagonal range', fontsize=13)
        bar = figure.colorbar(chart, ax=axis, shrink=.8, pad=.02)
        bar.set_label('Pearson r (raw, before row normalization)')
        figure.savefig(path, dpi=180)
    finally:
        plt.close(figure)


def build_outputs(args):
    """Validate, stage and verify all outputs before publishing without overwrite."""
    paths = output_paths(args.output_path.resolve())
    for path in paths.values():
        if path.exists() or path.is_symlink():
            raise FileExistsError(f'Choose a new correlation output path; already exists: {path}')
    artifact = build_correlation_artifact(
        args.train_path, args.mapping_path, manifest_path=args.manifest_path,
        sources_path=args.sources_path, code_paths=(Path(__file__),))
    if artifact['metadata']['num_samples'] != EXPECTED_TRAIN_ROWS:
        raise ValueError(f'This experiment requires {EXPECTED_TRAIN_ROWS} original training rows')
    if tuple(artifact['label_names']) != EXPECTED_LABEL_NAMES:
        raise ValueError('This experiment requires the agreed 28 labels in Scenario 1 ID order')
    mapping = artifact['label_mapping']
    pairs = pair_diagnostics(artifact, args.train_path)
    positive = [pair for pair in pairs if pair['pearson'] > 0]
    negative = sorted((pair for pair in pairs if pair['pearson'] < 0),
                      key=lambda pair: (pair['pearson'], pair['label_id_i'], pair['label_id_j']))
    paths['artifact'].parent.mkdir(parents=True, exist_ok=True)
    published = []
    with tempfile.TemporaryDirectory(prefix=f'.{paths["artifact"].stem}_',
                                     dir=paths['artifact'].parent) as temporary:
        staged = {key: Path(temporary) / path.name for key, path in paths.items()}
        save_label_correlation(artifact, staged['artifact'], mapping=mapping)
        artifact_hash = file_sha256(staged['artifact'])
        restored = load_label_correlation(
            staged['artifact'], mapping=mapping, train_path=args.train_path,
            mapping_path=args.mapping_path, manifest_path=args.manifest_path,
            sources_path=args.sources_path, artifact_sha256=artifact_hash)
        if (restored['metadata'] != artifact['metadata']
                or any(not torch.equal(restored[key], artifact[key])
                       for key in ('pearson', 'normalized'))):
            raise ValueError('Saved artifact differs from its in-memory source')
        write_matrix_csv(staged['pearson_csv'], restored['pearson'], restored['label_names'])
        write_matrix_csv(staged['normalized_csv'], restored['normalized'], restored['label_names'])
        write_pairs_csv(staged['pairs_csv'], pairs)
        write_heatmap(staged['heatmap'], restored)
        summary = {
            'artifact_path': str(paths['artifact']), 'artifact_sha256': artifact_hash,
            'shape': list(restored['pearson'].shape), 'computed_on': 'train',
            'saved_artifact_verified': True, 'csv_roundtrip_verified': True,
            'metadata': restored['metadata'], 'label_names': restored['label_names'],
            'support': restored['support'],
            'source_paths': {name: str(getattr(args, name).resolve())
                             for name in ('train_path', 'mapping_path', 'manifest_path', 'sources_path')},
            'matplotlib_version': matplotlib.__version__,
            'pair_counts': {'total': len(pairs), 'positive': len(positive),
                            'negative': len(negative), 'zero': len(pairs) - len(positive) - len(negative)},
            'top_positive_pairs': positive[:args.top_k], 'top_negative_pairs': negative[:args.top_k],
            'max_normalized_row_l1_error': float((restored['normalized'].abs().sum(1) - 1).abs().max()),
            'outputs': {key: {'path': str(paths[key]), 'sha256': file_sha256(path)}
                        for key, path in staged.items() if key != 'summary'},
        }
        staged['summary'].write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
                                     encoding='utf-8')
        try:
            for key, target in paths.items():
                # Staging shares the destination filesystem. Hard links publish
                # complete files and fail atomically if another output exists.
                os.link(staged[key], target)
                published.append(target)
        except BaseException:
            for target in published:
                target.unlink(missing_ok=True)
            raise
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-path', type=Path, default=DEFAULT_TRAIN)
    parser.add_argument('--mapping-path', type=Path, default=DEFAULT_MAPPING)
    parser.add_argument('--manifest-path', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--sources-path', type=Path, default=DEFAULT_SOURCES)
    parser.add_argument('--output-path', type=Path, default=DEFAULT_OUTPUT,
                        help='New .pt path; CSVs, PNG, pair table and summary share its stem.')
    parser.add_argument('--top-k', type=int, default=10)
    parser.add_argument('--num-threads', type=int, default=4)
    args = parser.parse_args(argv)
    if args.output_path.suffix != '.pt':
        parser.error('output-path must end in .pt')
    if args.top_k < 1 or args.num_threads < 1:
        parser.error('top-k and num-threads must be positive')
    torch.set_num_threads(args.num_threads)
    summary = build_outputs(args)
    print(json.dumps({key: summary[key] for key in (
        'artifact_path', 'artifact_sha256', 'shape', 'computed_on',
        'saved_artifact_verified', 'csv_roundtrip_verified', 'pair_counts',
        'top_positive_pairs', 'top_negative_pairs')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
