"""Build and validate fixed, pooler-based label embeddings for E2 Scenario 1.

Only the description CSV and label mapping are read, never dataset examples.
Artifacts contain CPU tensors and plain metadata, loadable with weights_only=True.
"""
import csv
import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import torch
from pyvi.ViTokenizer import tokenize
from transformers import AutoConfig, AutoModel, AutoTokenizer

from ..preprocessing import load_mapping, validate_mapping
from .preprocessing import DEFAULT_ASSETS, ROOT, Scenario1Normalizer, sha256_file
from .trainer import set_seed

DEFAULT_CONFIG = ROOT / 'configs/e1_paper_s1.json'
DEFAULT_MAPPING = ROOT / 'data/processed_paper_s1/label_mapping.json'
DEFAULT_DESCRIPTIONS = ROOT / 'data/label_descriptions.csv'
DEFAULT_SOURCES = ROOT / 'docs/e2_paper_s1/label_description_sources.md'
DEFAULT_OUTPUT = ROOT / 'artifacts/label_embeddings/E2_paper_s1/descriptions_v1.pt'


def texts_sha256(texts):
    """Hash UTF-8 text in label-ID order, separated and terminated by LF."""
    return hashlib.sha256(('\n'.join(texts) + '\n').encode('utf-8')).hexdigest()


def tensor_sha256(tensor):
    """Hash contiguous CPU float32 tensor bytes in row-major order."""
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _unique_texts(texts, field, count):
    if (not isinstance(texts, list) or len(texts) != count
            or any(not isinstance(t, str) or not t.strip() or t != t.strip() for t in texts)):
        raise ValueError(f'{field} must contain {count} nonblank, trimmed strings')
    if len(set(texts)) != count:
        raise ValueError(f'Duplicate {field}')


def load_label_descriptions(mapping_path, descriptions_path):
    """Require exact CSV coverage and row order, retaining the original wording."""
    mapping = dict(sorted(load_mapping(mapping_path).items(), key=lambda item: item[1]))
    with Path(descriptions_path).open(encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ['label_id', 'label_name', 'description_vi']:
            raise ValueError('Expected CSV columns: label_id,label_name,description_vi')
        rows = list(reader)
    if len(rows) != len(mapping):
        raise ValueError('Description count differs from label mapping')
    descriptions = []
    for index, (name, row) in enumerate(zip(mapping, rows)):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f'Malformed CSV row for label ID {index}')
        if row['label_id'] != str(index) or row['label_name'] != name:
            raise ValueError(f'Description row {index} does not match mapping/order')
        text = row['description_vi']
        if unicodedata.normalize('NFC', text) != text or any(c in text for c in '\r\n\t'):
            raise ValueError(f'Description {index} must be single-line NFC text')
        descriptions.append(text)
    _unique_texts(descriptions, 'descriptions_vi', len(mapping))
    return mapping, descriptions


def _check_config(config):
    if not isinstance(config, dict):
        raise ValueError('Expected an experiment configuration dictionary')
    if (not isinstance(config.get('backbone'), str) or not config['backbone'].strip()
            or not isinstance(config.get('model_revision'), str)
            or not re.fullmatch(r'[0-9a-f]{40}', config['model_revision'])):
        raise ValueError('Backbone and a pinned 40-character model revision are required')
    if type(config.get('num_labels')) is not int or config['num_labels'] < 1:
        raise ValueError('num_labels must be a positive integer')
    if type(config.get('max_length')) is not int or config['max_length'] < 2:
        raise ValueError('max_length must be an integer of at least two')
    for key in ('hidden_dropout_prob', 'attention_probs_dropout_prob'):
        if type(config.get(key)) not in (float, int) or not 0 <= config[key] < 1:
            raise ValueError(f'Invalid {key}')


def validate_embedding_artifact(artifact, *, mapping, config):
    """Reject a mismatched row identity, protocol, malformed tensor or stale hash."""
    _check_config(config)
    validate_mapping(mapping, config['num_labels'])
    required = {'embeddings', 'label_mapping', 'label_names', 'descriptions_vi',
                'normalized_texts', 'model_texts', 'metadata'}
    if not isinstance(artifact, dict) or not required.issubset(artifact):
        raise ValueError('Not an E2 Scenario 1 embedding artifact')
    saved_mapping = artifact['label_mapping']
    validate_mapping(saved_mapping, config['num_labels'])
    names = [name for name, _ in sorted(mapping.items(), key=lambda item: item[1])]
    if saved_mapping != mapping or artifact['label_names'] != names:
        raise ValueError('Embedding label mapping/order differs from the experiment')
    metadata = artifact['metadata']
    if not isinstance(metadata, dict):
        raise ValueError('Missing embedding metadata')
    expected = {'format_version': 1, 'experiment': 'E2_paper_s1',
                'backbone': config['backbone'], 'model_revision': config['model_revision'],
                'tokenizer_revision': config['model_revision'], 'tokenizer_use_fast': False,
                'pooling': 'pooler_output', 'num_labels': len(mapping),
                'max_length': config['max_length'], 'padding': 'max_length',
                'normalization': 'author_cell_15', 'segmentation': 'pyvi.ViTokenizer.tokenize',
                'dtype': 'float32', 'frozen': True, 'truncated_label_ids': []}
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError('Embedding metadata/protocol differs from the experiment')
    if metadata.get('resolved_revision') not in (None, config['model_revision']):
        raise ValueError('Resolved embedding revision differs from the experiment')
    for field in ('config_sha256', 'mapping_sha256', 'descriptions_sha256', 'sources_sha256'):
        if not isinstance(metadata.get(field), str) or not re.fullmatch(r'[0-9a-f]{64}', metadata[field]):
            raise ValueError(f'Missing source hash: {field}')
    if (type(metadata.get('seed')) is not int or not 0 <= metadata['seed'] < 2**32
            or not isinstance(metadata.get('descriptions_version'), str)
            or not metadata['descriptions_version'].strip()):
        raise ValueError('Missing embedding seed or description version')
    hidden_size = metadata.get('hidden_size')
    if type(hidden_size) is not int or hidden_size < 1:
        raise ValueError('Invalid embedding hidden_size')
    embeddings = artifact['embeddings']
    if (not isinstance(embeddings, torch.Tensor) or embeddings.dtype != torch.float32
            or embeddings.device.type != 'cpu' or embeddings.requires_grad
            or embeddings.shape != (len(mapping), hidden_size)):
        raise ValueError('Expected frozen CPU float32 embeddings with shape (L, hidden_size)')
    if not torch.isfinite(embeddings).all() or (embeddings.norm(dim=1) == 0).any():
        raise ValueError('Embedding vectors must be finite and nonzero')
    if torch.unique(embeddings, dim=0).shape[0] != len(mapping):
        raise ValueError('Different labels have identical embedding vectors')
    if tensor_sha256(embeddings) != metadata.get('embeddings_sha256'):
        raise ValueError('Embedding tensor hash mismatch')
    for field in ('descriptions_vi', 'normalized_texts', 'model_texts'):
        _unique_texts(artifact[field], field, len(mapping))
        if texts_sha256(artifact[field]) != metadata.get(f'{field}_sha256'):
            raise ValueError(f'{field} hash mismatch')
    lengths = metadata.get('token_lengths')
    if (not isinstance(lengths, list) or len(lengths) != len(mapping)
            or any(type(n) is not int or not 2 <= n <= config['max_length'] for n in lengths)):
        raise ValueError('Invalid per-label token lengths')
    return artifact


def load_label_embeddings(path, *, mapping, config, descriptions_path=None):
    """Load on CPU, checking identities against the caller's experiment settings."""
    artifact = torch.load(path, map_location='cpu', weights_only=True)
    validate_embedding_artifact(artifact, mapping=mapping, config=config)
    if descriptions_path is not None:
        path = Path(descriptions_path)
        if sha256_file(path) != artifact['metadata'].get('descriptions_sha256'):
            raise ValueError('Description CSV differs from the embedding source')
        with path.open(encoding='utf-8-sig', newline='') as file:
            rows = list(csv.DictReader(file))
        expected_rows = [dict(label_id=str(i), label_name=name, description_vi=text)
                         for i, (name, text) in enumerate(zip(
                             artifact['label_names'], artifact['descriptions_vi']))]
        if rows != expected_rows:
            raise ValueError('Description CSV rows differ from the embedding artifact')
    return artifact


def _provenance(paths):
    result = {'code_sha256': {str(p.relative_to(ROOT)): sha256_file(p) for p in paths}}
    for arguments, field in [(['rev-parse', 'HEAD'], 'git_commit'),
                             (['status', '--short'], 'git_status')]:
        process = subprocess.run(['git', *arguments], cwd=ROOT, capture_output=True, text=True)
        result[field] = process.stdout.strip() if process.returncode == 0 else 'unavailable'
    packages = ('torch', 'transformers', 'huggingface-hub', 'numpy', 'emoji', 'pyvi',
                'sentencepiece', 'scikit-learn', 'sklearn-crfsuite', 'python-crfsuite')
    result['packages'] = {name: importlib.metadata.version(name) for name in packages}
    return result


def build_label_embeddings(mapping_path=DEFAULT_MAPPING, descriptions_path=DEFAULT_DESCRIPTIONS,
                           output_path=DEFAULT_OUTPUT, *, config_path=DEFAULT_CONFIG,
                           sources_path=DEFAULT_SOURCES, descriptions_version='descriptions_v1',
                           assets_dir=DEFAULT_ASSETS, seed=42, batch_size=4, device='cpu',
                           local_files_only=False):
    """Encode only descriptions with a separate seeded, frozen pretrained model.

    Existing artifacts are never overwritten. An overlength description is an
    error, not an invitation to silently truncate a label's meaning.
    """
    output = Path(output_path)
    if output.exists():
        raise FileExistsError(f'Choose a new embedding artifact path: {output}')
    for value, name in ((batch_size, 'batch_size'), (seed, 'seed')):
        if type(value) is not int or value < (1 if name == 'batch_size' else 0):
            raise ValueError(f'Invalid {name}')
    if seed >= 2**32 or not isinstance(descriptions_version, str) or not descriptions_version.strip():
        raise ValueError('Invalid seed or descriptions_version')
    started = time.monotonic()
    config_path, mapping_path = Path(config_path), Path(mapping_path)
    descriptions_path, sources_path = Path(descriptions_path), Path(sources_path)
    config = json.loads(config_path.read_text(encoding='utf-8'))
    _check_config(config)
    mapping, descriptions = load_label_descriptions(mapping_path, descriptions_path)
    validate_mapping(mapping, config['num_labels'])
    # Snapshot provenance before loading the model or creating output files.
    input_hashes = {'config_sha256': sha256_file(config_path),
                    'mapping_sha256': sha256_file(mapping_path),
                    'descriptions_sha256': sha256_file(descriptions_path),
                    'sources_sha256': sha256_file(sources_path)}
    normalizer = Scenario1Normalizer(assets_dir)
    normalized = [normalizer(text) for text in descriptions]
    model_texts = [tokenize(text) for text in normalized]
    for field, texts in (('normalized_texts', normalized), ('model_texts', model_texts)):
        _unique_texts(texts, field, len(mapping))
    revision = config['model_revision']
    tokenizer = AutoTokenizer.from_pretrained(config['backbone'], revision=revision,
                                             use_fast=False, local_files_only=local_files_only)
    if tokenizer.is_fast:
        raise ValueError('E2 Scenario 1 requires the slow tokenizer (use_fast=False)')
    lengths = [len(ids) for ids in tokenizer(model_texts, add_special_tokens=True,
                                            truncation=False)['input_ids']]
    if len(lengths) != len(mapping) or any(length < 2 for length in lengths):
        raise ValueError('Tokenizer returned invalid description lengths')
    too_long = [i for i, length in enumerate(lengths) if length > config['max_length']]
    if too_long:
        raise ValueError(f'Descriptions would be truncated; shorten these label IDs: {too_long}')
    set_seed(seed)  # Before construction: pretrained checkpoints may omit pooler weights.
    encoder_config = AutoConfig.from_pretrained(
        config['backbone'], revision=revision, local_files_only=local_files_only,
        hidden_dropout_prob=config['hidden_dropout_prob'],
        attention_probs_dropout_prob=config['attention_probs_dropout_prob'],
    )
    model, loading_info = AutoModel.from_pretrained(
        config['backbone'], revision=revision, config=encoder_config,
        local_files_only=local_files_only, output_loading_info=True,
    )
    resolved = getattr(model.config, '_commit_hash', None)
    if resolved is not None and resolved != revision:
        raise ValueError('Resolved encoder revision differs from the pinned revision')
    device = torch.device(device)
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    batches = []
    with torch.no_grad():
        for start in range(0, len(model_texts), batch_size):
            encoded = tokenizer(
                model_texts[start:start + batch_size], add_special_tokens=True,
                max_length=config['max_length'], padding='max_length', truncation=True,
                return_attention_mask=True, return_token_type_ids=False, return_tensors='pt',
            )
            if (encoded['input_ids'].shape != (len(model_texts[start:start + batch_size]),
                                              config['max_length'])
                    or encoded['attention_mask'].sum(dim=1).tolist() != lengths[start:start + batch_size]):
                raise ValueError('Tokenizer padding/mask differs from the checked token lengths')
            result = model(input_ids=encoded['input_ids'].to(device),
                           attention_mask=encoded['attention_mask'].to(device), return_dict=True)
            if result.pooler_output is None:
                raise ValueError('E2 requires pooler_output, not raw first-token or mean pooling')
            batches.append(result.pooler_output.detach().to(device='cpu', dtype=torch.float32))
    embeddings = torch.cat(batches).contiguous()
    code_paths = [Path(__file__), ROOT / 'scripts/build_label_embeddings_paper_s1.py',
                  ROOT / 'src/vigoemotions_classifications/paper_s1/preprocessing.py',
                  ROOT / 'src/vigoemotions_classifications/paper_s1/trainer.py',
                  ROOT / 'src/vigoemotions_classifications/preprocessing.py',
                  ROOT / 'pyproject.toml', ROOT / 'uv.lock', ROOT / 'requirements-paper-s1.txt']
    metadata = {
        'format_version': 1, 'experiment': 'E2_paper_s1',
        'descriptions_version': descriptions_version, **input_hashes,
        'backbone': config['backbone'], 'model_revision': revision,
        'resolved_revision': resolved, 'tokenizer_revision': revision,
        'tokenizer_class': type(tokenizer).__name__, 'tokenizer_use_fast': False,
        'pooling': 'pooler_output', 'seed': seed, 'batch_size': batch_size,
        'max_length': config['max_length'], 'padding': 'max_length', 'truncation': True,
        'token_lengths': lengths, 'truncated_label_ids': [],
        'normalization': 'author_cell_15', 'segmentation': 'pyvi.ViTokenizer.tokenize',
        'assets_sha256': {name: sha256_file(Path(assets_dir) / name) for name in
                          ('patterns.json', 'teencode4.txt', 'label_dict.json', 'sources.json')},
        'num_labels': len(mapping), 'hidden_size': model.config.hidden_size,
        'dtype': 'float32', 'device': str(device), 'frozen': True,
        'embeddings_sha256': tensor_sha256(embeddings),
        'descriptions_vi_sha256': texts_sha256(descriptions),
        'normalized_texts_sha256': texts_sha256(normalized),
        'model_texts_sha256': texts_sha256(model_texts),
        'loading_info': json.loads(json.dumps(loading_info)),
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'runtime_seconds': time.monotonic() - started,
        'torch_num_threads': torch.get_num_threads(),
        'python': platform.python_version(), 'platform': platform.platform(),
        **_provenance(code_paths),
    }
    artifact = {'embeddings': embeddings, 'label_mapping': mapping,
                'label_names': list(mapping), 'descriptions_vi': descriptions,
                'normalized_texts': normalized, 'model_texts': model_texts,
                'metadata': metadata}
    validate_embedding_artifact(artifact, mapping=mapping, config=config)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as file:
        try:
            torch.save(artifact, file)
        except BaseException:
            output.unlink(missing_ok=True)
            raise
    return artifact
