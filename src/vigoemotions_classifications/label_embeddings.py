"""Encode Vietnamese label descriptions with the pretrained ViSoBERT encoder.

Run from the repository root::

    python -m vigoemotions_classifications.label_embeddings --revision MODEL_SHA

The saved artifact contains CPU embeddings and metadata, and can be read with
``torch.load(path, map_location='cpu', weights_only=True)``. E2/E3 should register
``artifact['embeddings']`` as a buffer so it stays fixed during training.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import torch
import transformers
from transformers import AutoModel, AutoTokenizer

from .preprocessing import load_mapping


def load_label_descriptions(mapping_path, descriptions_path):
    """Validate CSV coverage and return mapping/descriptions in label-ID order."""
    mapping = load_mapping(mapping_path)
    if any(not isinstance(name, str) or not name.strip() or type(i) is not int
           for name, i in mapping.items()):
        raise ValueError('Mapping must contain nonempty label names and integer IDs')
    mapping = dict(sorted(mapping.items(), key=lambda pair: pair[1]))
    descriptions = {}
    with Path(descriptions_path).open(encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ['label_id', 'label_name', 'description_vi']:
            raise ValueError('Expected CSV columns: label_id,label_name,description_vi')
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f'Malformed CSV row ending at line {reader.line_num}')
            try:
                label_id = int(row['label_id'])
            except ValueError as error:
                raise ValueError(f'Invalid label ID at line {reader.line_num}') from error
            name = row['label_name'].strip()
            description = row['description_vi'].strip()
            if mapping.get(name) != label_id:
                raise ValueError(f'Label does not match mapping: {name!r}/{label_id}')
            if label_id in descriptions:
                raise ValueError(f'Duplicate label ID: {label_id}')
            if not description:
                raise ValueError(f'Empty description for label: {name}')
            descriptions[label_id] = description
    if len(descriptions) != len(mapping):
        missing = [name for name, i in mapping.items() if i not in descriptions]
        raise ValueError(f'Missing label descriptions: {missing}')
    return mapping, [descriptions[i] for i in range(len(mapping))]


def build_label_embeddings(mapping_path='data/processed/label_mapping.json',
                           descriptions_path='data/label_descriptions.csv',
                           output_path='artifacts/label_embeddings.pt', *,
                           backbone='uitnlp/visobert', revision=None,
                           max_length=128, batch_size=16, device=None):
    """Save and return fixed CLS embeddings plus their provenance.

    Use the same backbone revision as E1. If omitted, the revision resolved by
    Transformers is recorded and reused for the tokenizer. Paths are relative
    to the current working directory, so Kaggle callers can supply absolute paths.
    This step uses only label descriptions; no dataset or E1 checkpoint is needed.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    if type(max_length) is not int or max_length < 2:
        raise ValueError('max_length must be an integer of at least 2')
    mapping, descriptions = load_label_descriptions(mapping_path, descriptions_path)
    device = torch.device(device if device is not None else (
        'cuda' if torch.cuda.is_available() else 'cpu'))

    model = AutoModel.from_pretrained(backbone, revision=revision)
    resolved_revision = getattr(model.config, '_commit_hash', None)
    tokenizer = AutoTokenizer.from_pretrained(
        backbone, revision=resolved_revision or revision,
    )
    if max_length > tokenizer.model_max_length:
        raise ValueError(f'max_length exceeds tokenizer limit: {tokenizer.model_max_length}')
    model.to(device)
    model.eval()
    model.requires_grad_(False)

    batches = []
    truncated_ids = []
    with torch.no_grad():
        for start in range(0, len(descriptions), batch_size):
            texts = descriptions[start:start + batch_size]
            lengths = tokenizer(texts, truncation=False)['input_ids']
            truncated_ids.extend(start + i for i, ids in enumerate(lengths)
                                 if len(ids) > max_length)
            encoded = tokenizer(texts, padding=True, truncation=True,
                                max_length=max_length, return_tensors='pt')
            # Match E1's forward inputs and first-token (CLS) pooling.
            inputs = {key: encoded[key].to(device)
                      for key in ('input_ids', 'attention_mask')}
            hidden = model(**inputs, return_dict=True).last_hidden_state
            batches.append(hidden[:, 0, :].detach().to(device='cpu', dtype=torch.float32))
    embeddings = torch.cat(batches, dim=0).contiguous()
    if embeddings.shape != (len(mapping), model.config.hidden_size):
        raise ValueError(f'Unexpected embedding shape: {tuple(embeddings.shape)}')
    if not torch.isfinite(embeddings).all():
        raise ValueError('Label embeddings contain non-finite values')
    if (embeddings.norm(dim=1) == 0).any():
        raise ValueError('Label embeddings contain zero vectors')

    artifact = {
        'embeddings': embeddings,
        'label_mapping': mapping,
        'label_names': list(mapping),
        'descriptions_vi': descriptions,
        'metadata': {
            'format_version': 1,
            'backbone': str(backbone),
            'requested_revision': revision,
            'resolved_revision': resolved_revision,
            'tokenizer': str(backbone),
            'tokenizer_revision': resolved_revision or revision,
            'tokenizer_class': type(tokenizer).__name__,
            'pooling': 'cls',
            'max_length': max_length,
            'batch_size': batch_size,
            'padding': 'longest',
            'truncation': True,
            'truncated_label_ids': truncated_ids,
            'num_labels': len(mapping),
            'hidden_size': model.config.hidden_size,
            'dtype': 'float32',
            'device': str(device),
            'frozen': True,
            'mapping_sha256': hashlib.sha256(Path(mapping_path).read_bytes()).hexdigest(),
            'descriptions_sha256': hashlib.sha256(Path(descriptions_path).read_bytes()).hexdigest(),
            'torch_version': str(torch.__version__),
            'transformers_version': str(transformers.__version__),
        },
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, output)
    return artifact


def main():
    """Build the artifact locally or in a Kaggle notebook environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mapping-path', default='data/processed/label_mapping.json')
    parser.add_argument('--descriptions-path', default='data/label_descriptions.csv')
    parser.add_argument('--output-path', default='artifacts/label_embeddings.pt')
    parser.add_argument('--backbone', default='uitnlp/visobert')
    parser.add_argument('--revision', help='Backbone commit SHA, preferably the one recorded in EDA')
    parser.add_argument('--max-length', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--device', help='For example: cpu or cuda; defaults to automatic selection')
    args = parser.parse_args()
    artifact = build_label_embeddings(**vars(args))
    print(f"Saved label embeddings {tuple(artifact['embeddings'].shape)} to {args.output_path}")
    print(f"Backbone revision: {artifact['metadata']['resolved_revision'] or args.revision}")
    if artifact['metadata']['truncated_label_ids']:
        print(f"Truncated label IDs: {artifact['metadata']['truncated_label_ids']}")


if __name__ == '__main__':
    main()
