"""Prepare ViGoEmotions without changing its official split assignments."""
import ast
import json
import unicodedata
from pathlib import Path

SPLITS = ('test', 'validation', 'train')


def validate_mapping(mapping, num_labels=None):
    """Require nonblank names and consecutive integer IDs, excluding booleans."""
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError('Label mapping must be a nonempty dictionary')
    if any(not isinstance(name, str) or not name.strip() or type(index) is not int
           for name, index in mapping.items()):
        raise ValueError('Label mapping requires nonblank names and integer IDs')
    if sorted(mapping.values()) != list(range(len(mapping))):
        raise ValueError('Label IDs must be unique and consecutive from zero')
    if num_labels is not None and len(mapping) != num_labels:
        raise ValueError(f'Mapping has {len(mapping)} labels; expected {num_labels}')


def load_mapping(path):
    """Read the agreed label-to-index mapping."""
    mapping = json.loads(Path(path).read_text(encoding='utf-8'))
    validate_mapping(mapping)
    return mapping


def clean_text(text):
    """Normalize Unicode and retain social-media features."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Missing or blank text')
    return unicodedata.normalize('NFC', text).strip()


def multi_hot(labels, mapping):
    """Encode raw label IDs or names; repeated labels are idempotent."""
    validate_mapping(mapping)
    if isinstance(labels, str):
        labels = ast.literal_eval(labels)
    if not isinstance(labels, (list, tuple)) or not labels:
        raise ValueError('Expected a nonempty list of labels')
    vector = [0] * len(mapping)
    for label in labels:
        index = mapping[label] if isinstance(label, str) and label in mapping else label
        if type(index) is not int or not 0 <= index < len(vector):
            raise ValueError(f'Invalid label: {label}')
        vector[index] = 1
    return vector


def preprocess_splits(splits, mapping, output_dir, *, text_col='text',
                      label_col='labels', id_col='id', decode_labels=None):
    """Keep test before validation before train for identical duplicates."""
    output = Path(output_dir)
    seen, report, results = {}, {}, {}
    for split in SPLITS:
        records = []
        stats = {'input': len(splits[split]), 'duplicates': 0,
                 'repeated_label_rows': 0, 'removed_ids': []}
        for row in splits[split]:
            text = clean_text(row[text_col])
            labels = row[label_col]
            if decode_labels is not None:
                labels = decode_labels(labels)
            if isinstance(labels, str):
                labels = ast.literal_eval(labels)
            vector = multi_hot(labels, mapping)
            stats['repeated_label_rows'] += int(len(labels) != len(set(labels)))
            if text in seen:
                if seen[text] != vector:
                    raise ValueError(f'Conflicting labels: {split}/{row[id_col]}')
                stats['duplicates'] += 1
                stats['removed_ids'].append(str(row[id_col]))
                continue
            seen[text] = vector
            records.append({'id': str(row[id_col]), 'split': split,
                            'text': text, 'labels': vector})
        stats['output'] = len(records)
        report[split], results[split] = stats, records

    output.mkdir(parents=True, exist_ok=True)
    for split, rows in results.items():
        with (output / f'{split}.jsonl').open('w', encoding='utf-8') as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + '\n')
    (output / 'preprocessing_report.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8')
    return report
