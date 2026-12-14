"""Train-only Pearson and signed row-L1 label correlation for E3 Scenario 1.

No encoder, tokenizer or evaluation split is loaded. Math helpers accept small
fixtures as well as the 28-label dataset. Artifacts use CPU tensors and plain
metadata, with source checksums and weights_only=True restoration.
"""
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from ..preprocessing import validate_mapping

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TRAIN = ROOT / 'data/processed_paper_s1/train.jsonl'
DEFAULT_MAPPING = ROOT / 'data/processed_paper_s1/label_mapping.json'
DEFAULT_MANIFEST = ROOT / 'data/processed_paper_s1/manifest.json'
DEFAULT_SOURCES = ROOT / 'docs/e3_paper_s1/sources.md'
DEFAULT_OUTPUT = ROOT / 'artifacts/label_correlations/E3_paper_s1/pearson_train_v1.pt'
REFERENCE_REVISION = '09b082d829920d08ab3c24535fbc730a5f377a14'
CORRELATION_VERSION = 'pearson_train_v1'
RTOL64, ATOL64 = 1e-10, 1e-12
RTOL32, ATOL32 = 1e-5, 1e-6


def _sha256(content):
    return hashlib.sha256(content).hexdigest()


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_sha256(tensor):
    # Same byte convention as label_embeddings.tensor_sha256; retain dtype.
    return _sha256(tensor.detach().cpu().contiguous().numpy().tobytes())


def _float64_array(value, name):
    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided or value.is_complex():
            raise ValueError(f'{name} must be a dense real array')
        value = value.detach().to(device='cpu', dtype=torch.float64).numpy()
    try:
        array = np.asarray(value)
        if array.dtype.kind not in 'biuf':
            raise ValueError(f'{name} must contain real numeric values')
        array = array.astype(np.float64, copy=False)
    except (TypeError, OverflowError) as error:
        raise ValueError(f'{name} must be a rectangular real numeric array') from error
    if not np.isfinite(array).all():
        raise ValueError(f'{name} must be finite')
    return array


def _binary_labels(labels):
    labels = _float64_array(labels, 'Training labels')
    if labels.ndim != 2 or labels.shape[0] < 2 or labels.shape[1] < 1:
        raise ValueError('Expected training labels with shape (N >= 2, L >= 1)')
    if not ((labels == 0) | (labels == 1)).all():
        raise ValueError('Training labels must be binary multi-hot values')
    return labels


def compute_pearson(labels):
    """Return finite CPU float64 Pearson (L, L) between binary label columns.

    Constant labels have zero rows/columns, including their diagonal. Other
    diagonals are one. No epsilon, smoothing or positive-only filtering is used.
    Input labels are never modified; detached torch tensors are also accepted.
    """
    labels = _binary_labels(labels)
    centered = labels - labels.mean(axis=0)
    squares = (centered * centered).sum(axis=0)
    denominator = np.sqrt(squares[:, None] * squares[None, :])
    pearson = np.zeros_like(denominator)
    with np.errstate(divide='raise', invalid='raise', over='raise'):
        try:
            np.divide(centered.T @ centered, denominator, out=pearson,
                      where=denominator > 0)
        except FloatingPointError as error:
            raise ValueError('Non-finite Pearson calculation for nonconstant labels') from error
    if not np.isfinite(pearson).all():
        raise ValueError('Non-finite Pearson calculation')
    np.clip(pearson, -1.0, 1.0, out=pearson)
    np.fill_diagonal(pearson, (squares > 0).astype(np.float64))
    return torch.from_numpy(pearson)


def normalize_signed_rows(matrix):
    """Zero the diagonal, normalize by absolute row sums, return CPU float32.

    Accept a finite symmetric Pearson matrix. Its input remains unchanged.
    Signs are preserved, zero rows remain zero, and no self-loop is added.
    The resulting matrix need not be symmetric.
    """
    matrix = _float64_array(matrix, 'Pearson matrix')
    if matrix.ndim != 2 or not matrix.shape[0] or matrix.shape[0] != matrix.shape[1]:
        raise ValueError('Expected a nonempty square Pearson matrix')
    if (np.abs(matrix) > 1).any():
        raise ValueError('Pearson coefficients must be in [-1, 1]')
    if not np.allclose(matrix, matrix.T, rtol=RTOL64, atol=ATOL64):
        raise ValueError('Pearson matrix must be symmetric')
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0.0)
    row_sums = np.abs(off_diagonal).sum(axis=1, keepdims=True)
    normalized = np.zeros_like(off_diagonal)
    np.divide(off_diagonal, row_sums, out=normalized, where=row_sums > 0)
    return torch.from_numpy(normalized.astype(np.float32))


def _read_manifest(content):
    manifest = json.loads(content)
    if (not isinstance(manifest, dict) or type(manifest.get('scenario')) is not int
            or manifest['scenario'] != 1
            or manifest.get('reference_revision') != REFERENCE_REVISION
            or manifest.get('normalization') != 'author_cell_15'
            or manifest.get('segmentation') != 'pyvi.ViTokenizer.tokenize'
            or manifest.get('deduplication') is not False):
        raise ValueError('Expected the pinned Scenario 1 manifest without deduplication')
    hashes = manifest.get('files_sha256')
    if not isinstance(hashes, dict):
        raise ValueError('Manifest is missing processed file hashes')
    for name in ('train.jsonl', 'label_mapping.json'):
        _check_hash(hashes.get(name), f'manifest {name}')
    splits = manifest.get('splits')
    train = splits.get('train') if isinstance(splits, dict) else None
    count = train.get('rows') if isinstance(train, dict) else None
    if type(count) is not int or count < 2:
        raise ValueError('Manifest must record at least two training rows')
    return manifest


def _read_train(content, num_labels):
    labels, ids = [], set()
    for number, line in enumerate(content.decode('utf-8').splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or row.get('split') != 'train':
            raise ValueError(f'Expected a train record at line {number}')
        sample_id = row.get('id')
        if not isinstance(sample_id, str) or not sample_id.strip() or sample_id in ids:
            raise ValueError(f'Invalid or duplicate training ID at line {number}')
        vector = row.get('labels')
        if not isinstance(vector, list) or len(vector) != num_labels:
            raise ValueError(f'Invalid training label dimensions at line {number}')
        ids.add(sample_id)
        labels.append(vector)
    return _binary_labels(labels)


def _check_hash(value, name):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{64}', value):
        raise ValueError(f'Missing or invalid SHA256: {name}')


def _source_checks(metadata, mapping, *, train_path=None, mapping_path=None,
                   manifest_path=None, sources_path=None):
    for field, path in (('train', train_path), ('mapping', mapping_path),
                        ('manifest', manifest_path), ('sources', sources_path)):
        if path is not None and _file_sha256(path) != metadata[f'{field}_sha256']:
            raise ValueError(f'Correlation {field} source hash mismatch')
    if mapping_path is not None:
        current = json.loads(Path(mapping_path).read_bytes())
        validate_mapping(current, len(mapping))
        if current != mapping:
            raise ValueError('Correlation source mapping/order mismatch')
    if manifest_path is not None:
        manifest = _read_manifest(Path(manifest_path).read_bytes())
        if (manifest['files_sha256']['train.jsonl'] != metadata['train_sha256']
                or manifest['files_sha256']['label_mapping.json'] != metadata['mapping_sha256']
                or manifest['splits']['train']['rows'] != metadata['num_samples']):
            raise ValueError('Correlation sources differ from the training manifest')


def build_correlation_artifact(train_path=DEFAULT_TRAIN, mapping_path=DEFAULT_MAPPING, *,
                               manifest_path=DEFAULT_MANIFEST, sources_path=DEFAULT_SOURCES,
                               code_paths=()):
    """Build an in-memory artifact from verified train JSONL and its mapping.

    Only train/mapping/manifest/sources are read, never validation/test files.
    Their hashes and train count must agree with the Scenario 1 manifest.
    Small fixture manifests are supported; the experiment CLI can additionally
    enforce the official 16,531 rows and 28 labels. Nothing is saved implicitly.
    Pass the CLI's __file__ in code_paths to record its checksum when available.
    """
    train_content = Path(train_path).read_bytes()
    mapping_content = Path(mapping_path).read_bytes()
    manifest_content = Path(manifest_path).read_bytes()
    sources_content = Path(sources_path).read_bytes()
    mapping = json.loads(mapping_content)
    validate_mapping(mapping)
    mapping = dict(sorted(mapping.items(), key=lambda item: item[1]))
    manifest = _read_manifest(manifest_content)
    source_hashes = {'train_sha256': _sha256(train_content),
                     'mapping_sha256': _sha256(mapping_content),
                     'manifest_sha256': _sha256(manifest_content),
                     'sources_sha256': _sha256(sources_content)}
    if (source_hashes['train_sha256'] != manifest['files_sha256']['train.jsonl']
            or source_hashes['mapping_sha256'] != manifest['files_sha256']['label_mapping.json']):
        raise ValueError('Train or mapping checksum differs from the Scenario 1 manifest')
    labels = _read_train(train_content, len(mapping))
    if len(labels) != manifest['splits']['train']['rows']:
        raise ValueError('Training row count differs from the Scenario 1 manifest')
    pearson = compute_pearson(labels)
    normalized = normalize_signed_rows(pearson)
    support = labels.sum(axis=0).astype(np.int64).tolist()
    code_hashes = {}
    for path in (Path(__file__), *(Path(p) for p in code_paths)):
        path = path.resolve()
        key = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        code_hashes[key] = _file_sha256(path)
    artifact = {
        'pearson': pearson, 'normalized': normalized,
        'label_mapping': mapping, 'label_names': list(mapping), 'support': support,
        'metadata': {
            'format_version': 1, 'experiment': 'E3_paper_s1',
            'correlation_version': CORRELATION_VERSION, 'computed_on': 'train',
            'method': 'pearson_centered_float64',
            'normalization': 'signed_row_l1_zero_diagonal',
            'constant_policy': 'zero_rows_and_columns',
            'num_samples': len(labels), 'num_labels': len(mapping),
            'constant_label_ids': [i for i, count in enumerate(support) if count in (0, len(labels))],
            'zero_row_ids': torch.where(normalized.abs().sum(dim=1) == 0)[0].tolist(),
            'reference_revision': manifest['reference_revision'],
            'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'numpy_version': str(np.__version__), 'torch_version': str(torch.__version__),
            **source_hashes, 'pearson_sha256': _tensor_sha256(pearson),
            'normalized_sha256': _tensor_sha256(normalized), 'code_sha256': code_hashes,
        },
    }
    return validate_correlation_artifact(artifact, mapping=mapping)


def validate_correlation_artifact(artifact, *, mapping, config=None, train_path=None,
                                  mapping_path=None, manifest_path=None, sources_path=None):
    """Validate tensor identity, math, mapping, protocol, and optional source files.

    config may specify num_labels, reference_revision and correlation_version.
    At training time supply source paths; at evaluation time a saved manifest
    and provenance can be used without reading the original training file.
    Returns the original artifact and never fixes invalid data in place.
    """
    validate_mapping(mapping)
    size = len(mapping)
    required = {'pearson', 'normalized', 'label_mapping', 'label_names', 'support', 'metadata'}
    if not isinstance(artifact, dict) or not required.issubset(artifact):
        raise ValueError('Not an E3 Scenario 1 correlation artifact')
    validate_mapping(artifact['label_mapping'], size)
    names = [name for name, _ in sorted(mapping.items(), key=lambda item: item[1])]
    if artifact['label_mapping'] != mapping or artifact['label_names'] != names:
        raise ValueError('Correlation label mapping/order differs from the experiment')
    metadata = artifact['metadata']
    if not isinstance(metadata, dict):
        raise ValueError('Missing correlation metadata')
    expected = {'format_version': 1, 'experiment': 'E3_paper_s1',
                'correlation_version': CORRELATION_VERSION, 'computed_on': 'train',
                'method': 'pearson_centered_float64',
                'normalization': 'signed_row_l1_zero_diagonal',
                'constant_policy': 'zero_rows_and_columns',
                'reference_revision': REFERENCE_REVISION, 'num_labels': size}
    if any(type(metadata.get(key)) is not type(value) or metadata[key] != value
           for key, value in expected.items()):
        raise ValueError('Correlation metadata/protocol differs from the experiment')
    if config is not None:
        if not isinstance(config, dict):
            raise ValueError('Expected an experiment configuration dictionary')
        for key in ('num_labels', 'reference_revision', 'correlation_version'):
            if key in config and (type(config[key]) is not type(expected[key])
                                  or config[key] != expected[key]):
                raise ValueError(f'Correlation config mismatch: {key}')
    count = metadata.get('num_samples')
    support = artifact['support']
    if type(count) is not int or count < 2:
        raise ValueError('Invalid correlation training sample count')
    if (not isinstance(support, list) or len(support) != size
            or any(type(n) is not int or not 0 <= n <= count for n in support)):
        raise ValueError('Invalid per-label training support')
    for field in ('train', 'mapping', 'manifest', 'sources', 'pearson', 'normalized'):
        _check_hash(metadata.get(f'{field}_sha256'), field)
    codes = metadata.get('code_sha256')
    module_name = str(Path(__file__).resolve().relative_to(ROOT))
    if not isinstance(codes, dict) or module_name not in codes:
        raise ValueError('Missing correlation module code provenance')
    for name, value in codes.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError('Invalid code provenance path')
        _check_hash(value, name)
    for key in ('numpy_version', 'torch_version'):
        if not isinstance(metadata.get(key), str) or not metadata[key].strip():
            raise ValueError(f'Missing {key}')
    try:
        timestamp = datetime.fromisoformat(metadata['created_at_utc'])
        if timestamp.utcoffset() is None or timestamp.utcoffset().total_seconds() != 0:
            raise ValueError('Timestamp must be UTC')
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError('Invalid correlation UTC creation time') from error
    for key, dtype in (('pearson', torch.float64), ('normalized', torch.float32)):
        tensor = artifact[key]
        if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
                or tensor.dtype != dtype or tensor.device.type != 'cpu'
                or tensor.requires_grad or tensor.shape != (size, size)):
            raise ValueError(f'Expected frozen CPU {dtype} {key} with shape ({size}, {size})')
        if not torch.isfinite(tensor).all():
            raise ValueError(f'Non-finite correlation {key}')
        if _tensor_sha256(tensor) != metadata[f'{key}_sha256']:
            raise ValueError(f'Correlation {key} tensor hash mismatch')
    pearson, normalized = artifact['pearson'], artifact['normalized']
    constants = [i for i, n in enumerate(support) if n in (0, count)]
    for field, expected_ids in (
            ('constant_label_ids', constants),
            ('zero_row_ids', torch.where(normalized.abs().sum(dim=1) == 0)[0].tolist())):
        ids = metadata.get(field)
        if (not isinstance(ids, list) or any(type(i) is not int for i in ids)
                or ids != expected_ids):
            raise ValueError(f'Correlation {field} mismatch')
    diagonal = torch.ones(size, dtype=torch.float64)
    diagonal[constants] = 0
    if not torch.equal(pearson.diag(), diagonal):
        raise ValueError('Pearson diagonal differs from constant-label policy')
    if constants and (torch.count_nonzero(pearson[constants]).item()
                      or torch.count_nonzero(pearson[:, constants]).item()):
        raise ValueError('Constant labels must have zero Pearson rows and columns')
    expected_normalized = normalize_signed_rows(pearson)
    if (not torch.equal(normalized.diag(), torch.zeros(size, dtype=torch.float32))
            or not torch.equal(normalized.sign(), expected_normalized.sign())
            or not torch.allclose(normalized, expected_normalized, rtol=RTOL32, atol=ATOL32)):
        raise ValueError('Normalized correlation differs from signed row-L1 Pearson')
    row_sums = normalized.abs().sum(dim=1)
    if not torch.allclose(row_sums[row_sums > 0], torch.ones_like(row_sums[row_sums > 0]),
                          rtol=RTOL32, atol=ATOL32):
        raise ValueError('Nonzero normalized rows must have absolute sum one')
    _source_checks(metadata, mapping, train_path=train_path, mapping_path=mapping_path,
                   manifest_path=manifest_path, sources_path=sources_path)
    return artifact


def save_label_correlation(artifact, path=DEFAULT_OUTPUT, *, mapping, config=None):
    """Validate and save without overwriting; return the artifact path.

    Does not create the official artifact unless explicitly called. An existing
    file is never truncated, and incomplete files from failed saves are removed.
    """
    validate_correlation_artifact(artifact, mapping=mapping, config=config)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    file = path.open('xb')
    try:
        with file:
            torch.save(artifact, file)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path


def load_label_correlation(path, *, mapping, config=None, train_path=None,
                           mapping_path=None, manifest_path=None, sources_path=None,
                           artifact_sha256=None):
    """Restore on CPU with weights_only=True and verify identities and sources.

    artifact_sha256 optionally pins the whole .pt file to a training run's
    provenance; embedded tensor hashes are checked regardless of this argument.
    Source path checks are opt-in so a copied run remains portable.
    """
    if artifact_sha256 is not None:
        _check_hash(artifact_sha256, 'artifact')
        if _file_sha256(path) != artifact_sha256:
            raise ValueError('Correlation artifact file hash mismatch')
    artifact = torch.load(path, map_location='cpu', weights_only=True)
    return validate_correlation_artifact(
        artifact, mapping=mapping, config=config, train_path=train_path,
        mapping_path=mapping_path, manifest_path=manifest_path, sources_path=sources_path)
