"""Scenario 1 rules and raw CSV preparation from the pinned author repository.

The transformation order, sequential dictionary substitutions and character-wise
emoji handling follow cell 15 of model/ViSoBERT.ipynb at REFERENCE_REVISION.
PyVi segmentation (cell 31) is cached once as model_text, before subword encoding.
"""
import ast
import csv
import hashlib
import io
import json
import re
import sys
import time
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

import emoji
from pyvi.ViTokenizer import tokenize

from ..preprocessing import multi_hot, validate_mapping

REFERENCE_REVISION = '09b082d829920d08ab3c24535fbc730a5f377a14'
RAW_BASE = f'https://raw.githubusercontent.com/ricardo-tran/ViGoEmotions/{REFERENCE_REVISION}'
SPLIT_FILES = {'train': 'train.csv', 'validation': 'val.csv', 'test': 'test.csv'}
EXPECTED_COUNTS = {'train': 16531, 'validation': 2066, 'test': 2067}
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ASSETS = ROOT / 'docs' / 'paper_s1'


def sha256_file(path):
    """Hash large files without reading the whole file into memory."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def download_source(url):
    """Retry interrupted GitHub reads without leaving partially written data."""
    for attempt in range(4):
        try:
            with urlopen(url, timeout=30) as response:
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(attempt + 1)


def verify_assets(assets_dir=DEFAULT_ASSETS):
    assets = Path(assets_dir)
    manifest = json.loads((assets / 'sources.json').read_text(encoding='utf-8'))
    if manifest['revision'] != REFERENCE_REVISION:
        raise ValueError('Dictionary revision differs from the reference notebook')
    for name, info in manifest['files'].items():
        if sha256_file(assets / name) != info['sha256']:
            raise ValueError(f'Dictionary changed: {name}')
    return manifest


def load_label_mapping(assets_dir=DEFAULT_ASSETS):
    raw = json.loads((Path(assets_dir) / 'label_dict.json').read_text(encoding='utf-8'))
    mapping = {name: int(index) for index, name in raw.items()}
    validate_mapping(mapping, num_labels=28)
    return dict(sorted(mapping.items(), key=lambda item: item[1]))


class Scenario1Normalizer:
    """Preserve the author's rules exactly, including dictionary insertion order."""

    def __init__(self, assets_dir=DEFAULT_ASSETS):
        assets = Path(assets_dir)
        verify_assets(assets)
        patterns = json.loads((assets / 'patterns.json').read_text(encoding='utf-8'))
        self.patterns = [(re.compile(pattern), replacement) for pattern, replacement in patterns.items()]
        teen = {}
        for line in (assets / 'teencode4.txt').read_text(encoding='utf-8').split('\n'):
            if line.strip():
                parts = line.split('\t')
                if len(parts) >= 2:
                    teen[parts[0]] = parts[1]
        self.teencode = [(re.compile(r'\b{}\b'.format(re.escape(word))), normal)
                         for word, normal in teen.items()]

    def __call__(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Expected nonempty raw text')
        text = text.lower()
        for pattern, replacement in self.patterns:
            text = pattern.sub(replacement, text)
        result, previous = [], None
        for char in text:
            if char.isalpha() and previous == char:
                continue
            previous = char
            result.append(char)
        text = ''.join(result)
        result, previous = [], None
        for char in text:
            if char in emoji.EMOJI_DATA:
                if char == previous:
                    continue
                previous = char
            else:
                previous = None
            result.append(char)
        text = ''.join(result)
        for pattern, replacement in self.teencode:
            text = pattern.sub(replacement, text)
        text = re.sub(r'(?<![.,!?;:])\n', '. ', text)
        text = re.sub(r'\n([.,!?;:])?', r' \1', text)
        text = re.sub(r'([.,!?;:])', r' \1 ', text)
        return re.sub(r'\s+', ' ', text).strip()


def prepare_data(output_dir, *, source_dir=None, assets_dir=DEFAULT_ASSETS):
    """Keep all official rows, IDs and split assignments; never deduplicate.

    source_dir, when supplied, must contain the original train.csv/val.csv/test.csv,
    not the old processed E1 JSONL files. Existing output is never overwritten.
    """
    out = Path(output_dir)
    if out.exists() and any(p.name != '.gitignore' for p in out.iterdir()):
        raise FileExistsError(f'Choose a new/empty data directory: {out}')
    sources = verify_assets(assets_dir)
    mapping = load_label_mapping(assets_dir)
    normalizer = Scenario1Normalizer(assets_dir)
    prepared, raw_hashes, stats = {}, {}, {}
    for split, filename in SPLIT_FILES.items():
        if source_dir is None:
            content = download_source(f'{RAW_BASE}/corpus/{filename}')
        else:
            content = (Path(source_dir) / filename).read_bytes()
        raw_hashes[filename] = hashlib.sha256(content).hexdigest()
        if raw_hashes[filename] != sources['corpus'][filename]['sha256']:
            raise ValueError(f'{filename} differs from the pinned original CSV (SHA256 mismatch)')
        raw_rows = list(csv.DictReader(io.StringIO(content.decode('utf-8-sig'))))
        if len(raw_rows) != EXPECTED_COUNTS[split]:
            raise ValueError(f'{filename}: expected {EXPECTED_COUNTS[split]} original rows, got {len(raw_rows)}')
        rows, ids, raw_texts, cleaned_texts = [], set(), set(), set()
        repeats = 0
        for row in raw_rows:
            sample_id = row['id']
            if not sample_id or sample_id in ids:
                raise ValueError(f'Invalid/duplicate ID in {split}: {sample_id}')
            labels = ast.literal_eval(row['labels'])
            vector = multi_hot(labels, mapping)
            repeats += int(len(labels) != len(set(labels)))
            text = normalizer(row['text'])
            model_text = tokenize(text)
            rows.append({'id': sample_id, 'split': split, 'text': text,
                         'model_text': model_text, 'labels': vector})
            ids.add(sample_id)
            raw_texts.add(row['text'])
            cleaned_texts.add(text)
        prepared[split] = rows
        stats[split] = {'rows': len(rows), 'unique_raw_texts': len(raw_texts),
                        'unique_normalized_texts': len(cleaned_texts),
                        'repeated_label_rows': repeats, 'removed_rows': 0}
        print(f'{split}: prepared {len(rows):,} original rows', flush=True)
    # Only write after all three sources have validated successfully.
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in prepared.items():
        with (out / f'{split}.jsonl').open('x', encoding='utf-8') as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + '\n')
    write_json(out / 'label_mapping.json', mapping)
    manifest = {
        'scenario': 1, 'reference_revision': REFERENCE_REVISION,
        'raw_source': str(Path(source_dir).resolve()) if source_dir else f'{RAW_BASE}/corpus',
        'raw_csv_sha256': raw_hashes, 'rules': sources,
        'normalization': 'author_cell_15', 'segmentation': 'pyvi.ViTokenizer.tokenize',
        'emoji_version': version('emoji'), 'pyvi_version': version('pyvi'),
        'preparation_environment': {'python': sys.version,
                                    **{name: version(name) for name in
                                       ('emoji', 'pyvi', 'python-crfsuite', 'sklearn-crfsuite', 'scikit-learn')}},
        'preparation_code_sha256': sha256_file(__file__),
        'deduplication': False, 'splits': stats,
        'files_sha256': {name: sha256_file(out / name)
                         for name in ['train.jsonl', 'validation.jsonl', 'test.jsonl', 'label_mapping.json']},
    }
    write_json(out / 'manifest.json', manifest)
    return manifest


def verify_data(data_dir):
    """Reject stale/mixed processed data before loading any model."""
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['scenario'] != 1 or manifest['reference_revision'] != REFERENCE_REVISION:
        raise ValueError('Data is not the pinned Scenario 1 preparation')
    for name, expected in manifest['files_sha256'].items():
        if sha256_file(data_dir / name) != expected:
            raise ValueError(f'Processed data changed: {name}')
    return manifest
