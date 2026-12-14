"""The author's slow tokenizer and 200-token, fixed-padding inputs."""
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer


class PaperScenario1Dataset(Dataset):
    def __init__(self, path, tokenizer, max_length=200, num_labels=28):
        self.source_path = Path(path).resolve()
        self.rows = [json.loads(line) for line in self.source_path.read_text(encoding='utf-8').splitlines() if line.strip()]
        if not self.rows:
            raise ValueError(f'Empty dataset: {path}')
        self.tokenizer, self.max_length = tokenizer, max_length
        for row in self.rows:
            if not isinstance(row.get('model_text'), str):
                raise ValueError('Missing PyVi model_text; run prepare_paper_s1.py')
            if len(row['labels']) != num_labels or any(x not in (0, 1) for x in row['labels']):
                raise ValueError('Invalid multi-hot labels')
        # dtype=float in the author's notebook resolves to float64.
        self.labels = torch.tensor([r['labels'] for r in self.rows], dtype=torch.float64)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        encoded = self.tokenizer.encode_plus(
            row['model_text'], truncation=True, add_special_tokens=True,
            max_length=self.max_length, padding='max_length',
            return_attention_mask=True, return_token_type_ids=False, return_tensors='pt',
        )
        return {'input_ids': encoded['input_ids'].flatten(),
                'attention_mask': encoded['attention_mask'].flatten(),
                'labels': self.labels[index], 'id': row['id']}


def build_loaders(data_dir, config, splits=('train', 'validation'), *, local_files_only=False):
    tokenizer = AutoTokenizer.from_pretrained(
        config['backbone'], revision=config['model_revision'], use_fast=False,
        local_files_only=local_files_only,
    )
    if tokenizer.is_fast:
        raise ValueError('The paper baseline requires a slow tokenizer. Install requirements-paper-s1.txt '
                         'in a separate Python 3.11/3.12 environment (Transformers 4.52.4); '
                         'newer Transformers can ignore use_fast=False.')
    loaders = {}
    for split in splits:
        dataset = PaperScenario1Dataset(Path(data_dir) / f'{split}.jsonl', tokenizer,
                                       config['max_length'], config['num_labels'])
        loaders[split] = DataLoader(
            dataset, batch_size=config['batch_size'], shuffle=split == 'train',
            num_workers=config['num_workers'],
            generator=torch.Generator().manual_seed(config['seed']),
        )
    return loaders
