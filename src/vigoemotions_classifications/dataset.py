"""Shared dataset and tokenizer for all experiments."""
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer


class EmotionDataset(Dataset):
    """Read processed JSONL and tokenize each text."""

    def __init__(self, path, tokenizer, max_length, num_labels):
        with Path(path).open(encoding='utf-8') as file:
            self.rows = [json.loads(line) for line in file if line.strip()]
        self.tokenizer = tokenizer
        self.max_length = max_length
        for row in self.rows:
            labels = row['labels']
            if len(labels) != num_labels or any(x not in (0, 1) for x in labels):
                raise ValueError('Invalid multi-hot vector')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        encoded = self.tokenizer(
            row['text'], max_length=self.max_length,
            padding='max_length', truncation=True, return_tensors='pt',
        )
        return {
            'input_ids': encoded['input_ids'].squeeze(0),
            'attention_mask': encoded['attention_mask'].squeeze(0),
            'labels': torch.tensor(row['labels'], dtype=torch.float32),
            'id': row['id'], 'split': row['split'],
        }


def build_loaders(data_dir, backbone, num_labels, max_length, batch_size,
                  seed=42, splits=('train', 'validation'), revision=None):
    """Create reproducible loaders; shuffle only training samples."""
    tokenizer = AutoTokenizer.from_pretrained(backbone, revision=revision)
    loaders = {}
    for split in splits:
        dataset = EmotionDataset(
            Path(data_dir) / f'{split}.jsonl', tokenizer, max_length, num_labels,
        )
        loaders[split] = DataLoader(
            dataset, batch_size=batch_size, shuffle=split == 'train',
            generator=torch.Generator().manual_seed(seed), num_workers=0,
        )
    return loaders
